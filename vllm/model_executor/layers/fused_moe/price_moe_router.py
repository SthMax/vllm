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

Enable via environment variables:
    VLLM_PRICE_MOE_ENABLED=1
    VLLM_PRICE_MOE_ALPHA=0.1
    VLLM_PRICE_MOE_EMA_DECAY=0.9
    VLLM_PRICE_MOE_USE_ORIGINAL_WEIGHTS=1
"""

from __future__ import annotations

import os
from typing import Optional

import torch

from vllm.logger import init_logger

logger = init_logger(__name__)


def _get_env_float(name: str, default: float) -> float:
    """Get float from environment variable."""
    val = os.environ.get(name)
    if val is None:
        return default
    try:
        return float(val)
    except ValueError:
        logger.warning(f"Invalid value for {name}: {val}, using default {default}")
        return default


def _get_env_bool(name: str, default: bool) -> bool:
    """Get bool from environment variable."""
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


class PriceMoERouter:
    """
    PriceMoE Router: Congestion-aware routing with shadow price.
    
    This router modifies the gating logits by subtracting a congestion penalty
    based on the expert load (virtual queue length).
    
    The routing formula is:
        s̃_{c,e}(t) = s_{c,e} - α · q_e(t)
    
    Where q_e(t) is updated using exponential moving average (EMA):
        q_e(t+1) = (1-ρ) · q_e(t) + ρ · count_e(t)
    
    Args:
        global_num_experts: Total number of experts
        top_k: Number of top experts to select
        alpha: Congestion penalty coefficient (default from env)
        ema_decay: EMA decay rate (default from env)
        use_original_weights: Whether to use original logits for weight normalization
        renormalize: Whether to renormalize weights after selection
        layer_name: Optional layer name for logging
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
    ):
        self.global_num_experts = global_num_experts
        self.top_k = top_k
        self.renormalize = renormalize
        self.layer_name = layer_name
        
        # Get parameters from environment or use provided values
        self.alpha = alpha if alpha is not None else _get_env_float(
            "VLLM_PRICE_MOE_ALPHA", 0.1
        )
        self.ema_decay = ema_decay if ema_decay is not None else _get_env_float(
            "VLLM_PRICE_MOE_EMA_DECAY", 0.9
        )
        self.use_original_weights = (
            use_original_weights if use_original_weights is not None 
            else _get_env_bool("VLLM_PRICE_MOE_USE_ORIGINAL_WEIGHTS", True)
        )
        
        # Expert load state (virtual queue)
        # Lazily initialized on first forward to get correct device
        self._expert_load: Optional[torch.Tensor] = None
        self._initialized = False
        
        # Statistics for monitoring
        self._total_tokens_routed = 0
        self._num_forwards = 0
        
        logger.info(
            f"PriceMoERouter initialized: layer={layer_name}, "
            f"E={global_num_experts}, k={top_k}, "
            f"α={self.alpha}, ρ={1-self.ema_decay}, "
            f"use_original_weights={self.use_original_weights}"
        )
    
    def _ensure_initialized(self, device: torch.device) -> None:
        """Ensure expert load tensor is initialized on correct device."""
        if self._expert_load is None or self._expert_load.device != device:
            self._expert_load = torch.zeros(
                self.global_num_experts,
                dtype=torch.float32,
                device=device,
            )
            self._initialized = True
    
    def get_expert_load(self) -> Optional[torch.Tensor]:
        """Get current expert load tensor (for monitoring)."""
        return self._expert_load
    
    def reset(self) -> None:
        """Reset expert load statistics."""
        if self._expert_load is not None:
            self._expert_load.zero_()
        self._total_tokens_routed = 0
        self._num_forwards = 0
    
    def select_experts(
        self,
        hidden_states: torch.Tensor,
        router_logits: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Select top-k experts using PriceMoE routing.
        
        Args:
            hidden_states: Input token embeddings, shape (T, D)
            router_logits: Gating scores, shape (T, E)
        
        Returns:
            Tuple of:
                - topk_weights: Expert weights, shape (T, k)
                - topk_ids: Expert indices, shape (T, k)
        """
        T, E = router_logits.shape
        device = router_logits.device
        
        # Ensure expert load is initialized
        self._ensure_initialized(device)
        
        # Step 1: Compute congestion penalty
        # penalty shape: (1, E) for broadcasting
        congestion_penalty = self.alpha * self._expert_load.unsqueeze(0)
        
        # Step 2: Compute adjusted logits
        adjusted_logits = router_logits - congestion_penalty
        
        # Step 3: Select top-k experts based on adjusted logits
        topk_weights, topk_ids = torch.topk(
            adjusted_logits,
            k=self.top_k,
            dim=-1,
        )
        
        # Step 4: Compute weights
        # IMPORTANT: topk_weights MUST be float32 for Marlin kernel compatibility
        if self.use_original_weights:
            # Use original logits for weight normalization (recommended for quality)
            original_scores = torch.gather(router_logits, dim=1, index=topk_ids)
            if self.renormalize:
                topk_weights = torch.softmax(original_scores.float(), dim=-1)
            else:
                topk_weights = original_scores.float()
        else:
            # Use adjusted logits for weights (more aggressive load balancing)
            if self.renormalize:
                topk_weights = torch.softmax(topk_weights.float(), dim=-1)
            else:
                topk_weights = topk_weights.float()
        
        # Step 5: Update expert load (EMA)
        # This must be done on GPU without CPU synchronization
        with torch.no_grad():
            # Count how many tokens selected each expert
            counts = torch.bincount(
                topk_ids.flatten().to(torch.int64),
                minlength=E,
            ).float()
            
            # EMA update
            self._expert_load = (
                self.ema_decay * self._expert_load +
                (1.0 - self.ema_decay) * counts
            )
        
        # Update statistics
        self._total_tokens_routed += T
        self._num_forwards += 1
        
        return topk_weights, topk_ids.to(torch.int32)
    
    def get_load_imbalance(self) -> dict:
        """Compute load imbalance metrics."""
        if self._expert_load is None:
            return {}
        
        load = self._expert_load.cpu().numpy()
        mean_load = load.mean()
        max_load = load.max()
        
        if mean_load < 1e-9:
            return {"max_to_mean": 0.0, "cv": 0.0}
        
        return {
            "max_to_mean": float(max_load / mean_load),
            "cv": float(load.std() / mean_load),
            "max_expert": int(load.argmax()),
            "min_expert": int(load.argmin()),
        }
    
    def get_stats(self) -> dict:
        """Get routing statistics for monitoring."""
        stats = {
            "layer_name": self.layer_name,
            "alpha": self.alpha,
            "ema_decay": self.ema_decay,
            "total_tokens_routed": self._total_tokens_routed,
            "num_forwards": self._num_forwards,
        }
        stats.update(self.get_load_imbalance())
        return stats


class VariableKRouter:
    """
    Variable Top-K Router for E1.2 experiments.
    
    This router allows overriding the default top-k value to study
    the quality-sparsity trade-off.
    
    Args:
        global_num_experts: Total number of experts
        default_top_k: Default top-k value from model config
        override_top_k: Override top-k value (from env or config)
        renormalize: Whether to renormalize weights after selection
        layer_name: Optional layer name for logging
    """
    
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
        
        # Get override from environment or use provided value
        env_k = get_variable_k()
        if override_top_k is not None:
            self.top_k = override_top_k
        elif env_k is not None:
            self.top_k = env_k
        else:
            self.top_k = default_top_k
        
        # Validate top_k
        if self.top_k < 1 or self.top_k > global_num_experts:
            logger.warning(
                f"Invalid top_k={self.top_k}, clamping to [1, {global_num_experts}]"
            )
            self.top_k = max(1, min(self.top_k, global_num_experts))
        
        if self.top_k != default_top_k:
            logger.info(
                f"VariableKRouter: layer={layer_name}, "
                f"k={self.top_k} (default={default_top_k})"
            )
    
    def select_experts(
        self,
        hidden_states: torch.Tensor,
        router_logits: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Select top-k experts using standard routing with variable k.
        
        Args:
            hidden_states: Input token embeddings, shape (T, D)
            router_logits: Gating scores, shape (T, E)
        
        Returns:
            Tuple of:
                - topk_weights: Expert weights, shape (T, k)
                - topk_ids: Expert indices, shape (T, k)
        """
        # Standard top-k selection
        topk_weights, topk_ids = torch.topk(
            router_logits,
            k=self.top_k,
            dim=-1,
        )
        
        # Renormalize weights
        if self.renormalize:
            topk_weights = torch.softmax(topk_weights, dim=-1)
        
        return topk_weights, topk_ids.to(torch.int32)


# Global router instances (per-layer)
# This allows sharing state across forward passes
_router_cache: dict[str, PriceMoERouter | VariableKRouter] = {}


def get_or_create_router(
    layer_name: str,
    global_num_experts: int,
    top_k: int,
    renormalize: bool = True,
) -> Optional[PriceMoERouter | VariableKRouter]:
    """
    Get or create a router instance for the given layer.
    
    Returns None if no custom routing is enabled.
    """
    # Check cache first
    if layer_name in _router_cache:
        return _router_cache[layer_name]
    
    # Check if PriceMoE is enabled
    if is_price_moe_enabled():
        router = PriceMoERouter(
            global_num_experts=global_num_experts,
            top_k=top_k,
            renormalize=renormalize,
            layer_name=layer_name,
        )
        _router_cache[layer_name] = router
        return router
    
    # Check if variable-k is enabled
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
    """Clear all cached router instances."""
    global _router_cache
    _router_cache.clear()


def get_all_router_stats() -> list[dict]:
    """Get statistics from all cached routers."""
    stats = []
    for name, router in _router_cache.items():
        if hasattr(router, "get_stats"):
            stats.append(router.get_stats())
    return stats


def reset_all_routers() -> None:
    """Reset all cached routers."""
    for router in _router_cache.values():
        if hasattr(router, "reset"):
            router.reset()
