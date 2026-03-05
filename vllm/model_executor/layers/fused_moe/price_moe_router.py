# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""
PriceMoE Router: Congestion-aware routing with shadow price.

This module implements the PriceMoE routing strategy as described in:
    Model/PriceMoE_Final_Model_v2.1.md

Core formula:
    s̃_{c,e}(t) = s_{c,e} - α · q_e(t)

Where:
    - s_{c,e}: Original gating logits
    - q_e(t): Virtual queue length (expert load)
    - α: Congestion penalty coefficient

Design principles (v2 — performance-native):
    1. When α=0, the routing path is identical to baseline (zero overhead).
    2. When α>0, we follow the same fused_topk_bias pattern used by
       DeepSeek-V2/V3 in vLLM — softmax first, bias on scores, gather
       original weights.  This reuses the native vLLM routing kernels
       instead of replacing them.
    3. Queue update (EMA) is a lightweight post-routing step that only
       runs when α>0.

Enable via environment variables:
    VLLM_PRICE_MOE_ENABLED=1
    VLLM_PRICE_MOE_ALPHA=0.1
    VLLM_PRICE_MOE_EMA_DECAY=0.9
    VLLM_PRICE_MOE_USE_ORIGINAL_WEIGHTS=1
    VLLM_PRICE_MOE_UPDATE_INTERVAL=1   # update EMA every N steps (1=every step)
"""

from __future__ import annotations

import os
from typing import Optional

import torch

from vllm.logger import init_logger

logger = init_logger(__name__)


# ---------------------------------------------------------------------------
# Environment helpers
# ---------------------------------------------------------------------------

def _get_env_float(name: str, default: float) -> float:
    val = os.environ.get(name)
    if val is None:
        return default
    try:
        return float(val)
    except ValueError:
        logger.warning("Invalid value for %s: %s, using default %s",
                        name, val, default)
        return default


def _get_env_bool(name: str, default: bool) -> bool:
    val = os.environ.get(name)
    if val is None:
        return default
    return val.lower() in ("1", "true", "yes", "on")


def is_price_moe_enabled() -> bool:
    """Check if PriceMoE routing is enabled."""
    return _get_env_bool("VLLM_PRICE_MOE_ENABLED", False)


def get_variable_k() -> Optional[int]:
    """Get variable top-k override (for E1.2 experiments)."""
    val = os.environ.get("VLLM_MOE_VARIABLE_K")
    if val is None:
        return None
    try:
        return int(val)
    except ValueError:
        return None


# ---------------------------------------------------------------------------
# PriceMoE Router  (v2 — performance-native)
# ---------------------------------------------------------------------------

class PriceMoERouter:
    """
    PriceMoE Router: Congestion-aware expert routing via shadow price.

    Instead of replacing the full routing path (which bypasses the fused
    CUDA ``topk_softmax`` kernel), this v2 implementation provides two
    thin hooks that integrate *around* the native routing:

    * ``get_expert_load_bias()`` — returns the ``(E,)`` bias tensor that
      should be *subtracted* from softmax scores before top-k selection.
      When ``α = 0`` it returns ``None`` so the caller can skip straight to
      the baseline ``fused_topk`` path (zero overhead).

    * ``update_queue(topk_ids)`` — updates the EMA expert-load from the
      routing decisions.  Only called when ``α > 0``.

    The bias is passed directly to ``fused_topk(…, bias=…)`` which feeds it
    into the CUDA ``topk_softmax`` kernel (zero extra Python-side kernels).
    """

    def __init__(
        self,
        global_num_experts: int,
        top_k: int,
        alpha: Optional[float] = None,
        ema_decay: Optional[float] = None,
        use_original_weights: Optional[bool] = None,
        renormalize: bool = True,
        layer_name: Optional[str] = None,
        update_interval: Optional[int] = None,
    ):
        self.global_num_experts = global_num_experts
        self.top_k = top_k
        self.renormalize = renormalize
        self.layer_name = layer_name

        # Parameters (from env or explicit)
        self.alpha: float = (
            alpha if alpha is not None
            else _get_env_float("VLLM_PRICE_MOE_ALPHA", 0.1)
        )
        self.ema_decay: float = (
            ema_decay if ema_decay is not None
            else _get_env_float("VLLM_PRICE_MOE_EMA_DECAY", 0.9)
        )
        self.use_original_weights: bool = (
            use_original_weights if use_original_weights is not None
            else _get_env_bool("VLLM_PRICE_MOE_USE_ORIGINAL_WEIGHTS", True)
        )
        self.update_interval: int = (
            update_interval if update_interval is not None
            else int(os.environ.get("VLLM_PRICE_MOE_UPDATE_INTERVAL", "1"))
        )

        # Expert-load state — lazily initialised on first forward to pick up
        # the correct CUDA device.
        self._expert_load: Optional[torch.Tensor] = None

        # Lightweight counters (Python ints — negligible overhead).
        self._total_tokens_routed: int = 0
        self._num_forwards: int = 0

        logger.info(
            "PriceMoERouter(v2) init: layer=%s  E=%d  k=%d  "
            "α=%.4f  ρ=%.4f  orig_weights=%s  update_interval=%d",
            layer_name, global_num_experts, top_k,
            self.alpha, 1.0 - self.ema_decay, self.use_original_weights,
            self.update_interval,
        )

    # ---- thin hooks used by _select_experts ---------------------------------

    def get_expert_load_bias(
        self, device: torch.device
    ) -> Optional[torch.Tensor]:
        """Return ``−α · q_e`` as a ``(E,)`` float32 tensor, or ``None``.

        Returning ``None`` when α=0 lets the caller skip straight to
        ``fused_topk`` (zero overhead).
        """
        if self.alpha == 0.0:
            return None

        # Lazy init
        if self._expert_load is None or self._expert_load.device != device:
            self._expert_load = torch.zeros(
                self.global_num_experts,
                dtype=torch.float32,
                device=device,
            )
            # On first forward the load is all-zeros, so bias is all-zeros.
            # We still return the tensor so the fused_topk bias path is
            # exercised (helps catch bugs), but the values have no effect.

        # Return pre-scaled bias:  bias_e = −α · q_e
        # The caller will *add* this to the softmax scores.
        return self._expert_load.mul(-self.alpha)

    @torch.no_grad()
    def update_queue(self, topk_ids: torch.Tensor) -> None:
        """Update the EMA expert load from routing decisions.

        Only meaningful when ``α > 0``.  The caller should skip this when
        ``get_expert_load_bias`` returned ``None``.

        When ``update_interval > 1``, the EMA update is only performed
        every N-th call to reduce kernel launch overhead.  The bias
        returned by ``get_expert_load_bias`` stays stale between updates,
        which is acceptable because EMA is inherently a smoothed estimate.
        """
        # Always bump the forward counter (used for interval gating and
        # monitoring).  This is a Python int — zero GPU overhead.
        self._num_forwards += 1

        if self.alpha == 0.0 or self._expert_load is None:
            return

        # Skip this step if not on the update cadence.
        if self.update_interval > 1 and self._num_forwards % self.update_interval != 0:
            return

        E = self.global_num_experts
        # scatter_add_ works directly with int32 indices (avoids the int64
        # conversion that torch.bincount forces).  We accumulate into a
        # fresh float32 buffer and EMA-blend.
        counts = torch.zeros(E, dtype=torch.float32,
                             device=topk_ids.device)
        ones = torch.ones(topk_ids.numel(), dtype=torch.float32,
                          device=topk_ids.device)
        counts.scatter_add_(0, topk_ids.reshape(-1).long(), ones)

        # In-place EMA: q ← ρ·q + (1−ρ)·counts
        self._expert_load.mul_(self.ema_decay).add_(
            counts, alpha=(1.0 - self.ema_decay)
        )

        self._total_tokens_routed += int(topk_ids.shape[0])

    # ---- monitoring / experiment helpers ------------------------------------

    def get_expert_load(self) -> Optional[torch.Tensor]:
        return self._expert_load

    def reset(self) -> None:
        if self._expert_load is not None:
            self._expert_load.zero_()
        self._total_tokens_routed = 0
        self._num_forwards = 0

    def get_load_imbalance(self) -> dict:
        if self._expert_load is None:
            return {}
        load = self._expert_load.detach().cpu().numpy()
        mean_load = float(load.mean())
        max_load = float(load.max())
        if mean_load < 1e-9:
            return {"max_to_mean": 0.0, "cv": 0.0}
        return {
            "max_to_mean": max_load / mean_load,
            "cv": float(load.std() / mean_load),
            "max_expert": int(load.argmax()),
            "min_expert": int(load.argmin()),
        }

    def get_stats(self) -> dict:
        stats = {
            "layer_name": self.layer_name,
            "alpha": self.alpha,
            "ema_decay": self.ema_decay,
            "total_tokens_routed": self._total_tokens_routed,
            "num_forwards": self._num_forwards,
        }
        stats.update(self.get_load_imbalance())
        return stats


# ---------------------------------------------------------------------------
# Variable-K Router  (E1.2 — unchanged)
# ---------------------------------------------------------------------------

class VariableKRouter:
    """Override the default top-k value for quality-sparsity experiments."""

    def __init__(
        self,
        global_num_experts: int,
        default_top_k: int,
        override_top_k: Optional[int] = None,
        renormalize: bool = True,
        layer_name: Optional[str] = None,
    ):
        self.global_num_experts = global_num_experts
        self.default_top_k = default_top_k
        self.renormalize = renormalize
        self.layer_name = layer_name

        env_k = get_variable_k()
        if override_top_k is not None:
            self.top_k = override_top_k
        elif env_k is not None:
            self.top_k = env_k
        else:
            self.top_k = default_top_k

        self.top_k = max(1, min(self.top_k, global_num_experts))

        if self.top_k != default_top_k:
            logger.info(
                "VariableKRouter: layer=%s  k=%d (default=%d)",
                layer_name, self.top_k, default_top_k,
            )

    # -- thin-hook API (no-ops for VariableKRouter) --

    def get_expert_load_bias(
        self, device: torch.device
    ) -> Optional[torch.Tensor]:
        """VariableKRouter does not apply load bias."""
        return None

    def update_queue(self, topk_ids: torch.Tensor) -> None:
        """No queue to update."""
        pass


# ---------------------------------------------------------------------------
# Global router registry
# ---------------------------------------------------------------------------

_router_cache: dict[str, PriceMoERouter | VariableKRouter] = {}


def get_or_create_router(
    layer_name: str,
    global_num_experts: int,
    top_k: int,
    renormalize: bool = True,
) -> Optional[PriceMoERouter | VariableKRouter]:
    """Get or create a router instance for the given layer.

    Returns ``None`` if no custom routing is enabled.
    """
    if layer_name in _router_cache:
        return _router_cache[layer_name]

    if is_price_moe_enabled():
        router = PriceMoERouter(
            global_num_experts=global_num_experts,
            top_k=top_k,
            renormalize=renormalize,
            layer_name=layer_name,
        )
        _router_cache[layer_name] = router
        return router

    variable_k = get_variable_k()
    if variable_k is not None and variable_k != top_k:
        router = VariableKRouter(
            global_num_experts=global_num_experts,
            default_top_k=top_k,
            override_top_k=variable_k,
            renormalize=renormalize,
            layer_name=layer_name,
        )
        _router_cache[layer_name] = router
        return router

    return None


def clear_router_cache() -> None:
    global _router_cache
    _router_cache.clear()


def get_all_router_stats() -> list[dict]:
    return [
        router.get_stats()
        for router in _router_cache.values()
        if hasattr(router, "get_stats")
    ]


def reset_all_routers() -> None:
    for router in _router_cache.values():
        if hasattr(router, "reset"):
            router.reset()
