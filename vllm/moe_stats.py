"""Lightweight MoE routing statistics collector (Experiment E1.1).

This module is intentionally minimal and gated by environment variables.

Enable it by setting:
- VLLM_MOE_STATS_DIR=/path/to/write/partials
- VLLM_MOE_STATS_DOMAIN=<domain_name> (optional)

By default, only rank0 writes stats to avoid double counting under TP.
Set VLLM_MOE_STATS_ALL_RANKS=1 to write from all ranks.

The output is one compressed .npz per process:
- layer_names[L]

Total (backward-compatible):
- cnt_topk[L,E]
- cnt_top1[L,E]
- cnt_shared[L] (if shared experts exist)
- tokens_processed[L]

Phase-split (new):
- cnt_topk_prefill[L,E]
- cnt_top1_prefill[L,E]
- tokens_prefill[L]
- cnt_topk_decode[L,E]
- cnt_top1_decode[L,E]
- tokens_decode[L]
- cnt_shared_prefill[L] (optional)
- cnt_shared_decode[L] (optional)

Debug (only meaningful when `set_token_phase_mask` is used):
- dbg_mask_tokens[L]       (tokens where a mask was present and valid)
- dbg_mask_decode[L]       (of dbg_mask_tokens, tokens classified as decode)
- dbg_mask_mismatch[L]     (tokens where a mask was present but invalid)

- k_experts (scalar)
"""

from __future__ import annotations

import atexit
import os
import threading
from dataclasses import dataclass
from pathlib import Path

import numpy as np


_PHASE_PREFILL = "prefill"
_PHASE_DECODE = "decode"
_PHASE_UNKNOWN = "unknown"


_phase_local = threading.local()

# NOTE: vLLM can invoke MoE routing hooks from a different thread than the one
# that sets forward context. Thread-local state may therefore be invisible.
# We keep a module-global fallback for the per-token mask so phase-split stats
# still work in such cases.
_global_token_is_decode = None

# Scalar debug counters (written to npz for diagnosing phase-split wiring).
_dbg_set_mask_calls = 0
_dbg_set_mask_clears = 0
_dbg_set_mask_failures = 0
_dbg_set_mask_last_stage = 0

# Runtime enable switch (per-process). Useful to suppress warmup/dummy forwards
# while keeping stats enabled for real generation.
_runtime_enabled = True


def pause() -> None:
    global _runtime_enabled
    _runtime_enabled = False


def resume() -> None:
    global _runtime_enabled
    _runtime_enabled = True


def debug_mark_set_mask_failed(stage: int) -> None:
    """Record that the runner attempted to set a mask but failed.

    `stage` is an integer breadcrumb to localize where it failed.
    """
    global _dbg_set_mask_failures, _dbg_set_mask_last_stage
    _dbg_set_mask_failures += 1
    _dbg_set_mask_last_stage = int(stage)


def set_phase(phase: str) -> None:
    """Set the current routing stats phase for this thread.

    Expected values: 'prefill' or 'decode'. Any other value will be treated as
    'unknown' and will only contribute to total counters.
    """
    if phase not in (_PHASE_PREFILL, _PHASE_DECODE):
        phase = _PHASE_UNKNOWN
    _phase_local.phase = phase


def get_phase() -> str:
    return getattr(_phase_local, "phase", _PHASE_UNKNOWN)


def set_token_phase_mask(token_is_decode) -> None:
    """Set an optional per-token phase mask for the current forward.

    If provided, `token_is_decode` must be a 1D boolean tensor/array with length
    equal to the number of tokens in the current forward, where True marks
    decode tokens and False marks prefill tokens.

    This enables correct phase-splitting even when a single forward mixes decode
    and prefill tokens.
    """
    global _global_token_is_decode
    global _dbg_set_mask_calls, _dbg_set_mask_clears

    if token_is_decode is None:
        _dbg_set_mask_clears += 1
        if hasattr(_phase_local, "token_is_decode"):
            delattr(_phase_local, "token_is_decode")
        _global_token_is_decode = None
        return

    try:
        _dbg_set_mask_calls += 1
        import torch

        if torch.is_tensor(token_is_decode):
            t = token_is_decode.to(dtype=torch.bool)
        else:
            t = torch.as_tensor(token_is_decode, dtype=torch.bool)
        _phase_local.token_is_decode = t
        _global_token_is_decode = t
    except Exception:
        # Best-effort: never fail the model forward due to stats.
        if hasattr(_phase_local, "token_is_decode"):
            delattr(_phase_local, "token_is_decode")
        _global_token_is_decode = None
        debug_mark_set_mask_failed(stage=99)


def _get_token_phase_mask():
    m = getattr(_phase_local, "token_is_decode", None)
    if m is not None:
        return m
    return _global_token_is_decode


def _phase_for_counting() -> str:
    """Return a phase bucket for counting.

    If phase is unknown (e.g., cudagraph path or missing hook), we default to
    prefill so that phase-split counters remain usable instead of being all-zero.
    This is a pragmatic default for E1.1; callers can improve phase marking
    in the runner for higher fidelity.
    """
    p = get_phase()
    if p == _PHASE_UNKNOWN:
        return _PHASE_PREFILL
    return p


def _enabled() -> bool:
    return bool(os.environ.get("VLLM_MOE_STATS_DIR")) and _runtime_enabled


def _all_ranks() -> bool:
    return os.environ.get("VLLM_MOE_STATS_ALL_RANKS", "0") == "1"


def _domain() -> str:
    return os.environ.get("VLLM_MOE_STATS_DOMAIN", "unknown")


def _rank() -> int:
    try:
        import torch

        if torch.distributed.is_available() and torch.distributed.is_initialized():
            return int(torch.distributed.get_rank())
    except Exception:
        pass
    return 0


def _should_write() -> bool:
    if not _enabled():
        return False
    if _all_ranks():
        return True
    return _rank() == 0


@dataclass
class _LayerAgg:
    layer_name: str
    num_experts: int
    k_experts: int
    # Total (backward-compatible)
    cnt_topk: np.ndarray
    cnt_top1: np.ndarray
    tokens_processed: int

    # Phase split
    cnt_topk_prefill: np.ndarray
    cnt_top1_prefill: np.ndarray
    tokens_prefill: int
    cnt_topk_decode: np.ndarray
    cnt_top1_decode: np.ndarray
    tokens_decode: int

    # Debug counters for diagnosing phase-split logic.
    dbg_mask_tokens: int
    dbg_mask_decode: int
    dbg_mask_mismatch: int
    dbg_mask_absent: int


_lock = threading.Lock()
_layers: list[_LayerAgg] = []
_layer_index: dict[str, int] = {}
_shared_counts: dict[str, int] = {}
_shared_counts_prefill: dict[str, int] = {}
_shared_counts_decode: dict[str, int] = {}
_registered_atexit = False


def _ensure_registered() -> None:
    global _registered_atexit
    if _registered_atexit:
        return
    atexit.register(flush)
    _registered_atexit = True


def _get_or_create_layer(layer_name: str, num_experts: int, k_experts: int) -> _LayerAgg:
    if layer_name in _layer_index:
        layer = _layers[_layer_index[layer_name]]
        if layer.num_experts != num_experts:
            raise RuntimeError(
                f"num_experts mismatch for {layer_name}: {layer.num_experts} vs {num_experts}"
            )
        if layer.k_experts != k_experts:
            raise RuntimeError(
                f"k_experts mismatch for {layer_name}: {layer.k_experts} vs {k_experts}"
            )
        return layer

    idx = len(_layers)
    _layer_index[layer_name] = idx
    layer = _LayerAgg(
        layer_name=layer_name,
        num_experts=num_experts,
        k_experts=k_experts,
        cnt_topk=np.zeros((num_experts,), dtype=np.int64),
        cnt_top1=np.zeros((num_experts,), dtype=np.int64),
        tokens_processed=0,
        cnt_topk_prefill=np.zeros((num_experts,), dtype=np.int64),
        cnt_top1_prefill=np.zeros((num_experts,), dtype=np.int64),
        tokens_prefill=0,
        cnt_topk_decode=np.zeros((num_experts,), dtype=np.int64),
        cnt_top1_decode=np.zeros((num_experts,), dtype=np.int64),
        tokens_decode=0,
        dbg_mask_tokens=0,
        dbg_mask_decode=0,
        dbg_mask_mismatch=0,
        dbg_mask_absent=0,
    )
    _layers.append(layer)
    return layer


def record_topk(
    *,
    layer_name: str,
    topk_ids,
    num_experts: int,
    k_experts: int,
) -> None:
    """Record top-k expert ids.

    `topk_ids` is expected to be shape [num_tokens, k].
    """
    if not _should_write():
        return

    _ensure_registered()

    try:
        import torch

        ids = topk_ids
        if not torch.is_tensor(ids):
            return
        if ids.numel() == 0:
            return
        if ids.dim() == 1:
            ids = ids.unsqueeze(-1)

        ids = ids.to(dtype=torch.int64)

        # Always update total counters.
        flat = ids.reshape(-1)
        hist = torch.bincount(flat, minlength=num_experts)
        hist1 = torch.bincount(ids[:, 0], minlength=num_experts)

        # If a per-token decode mask is available, split within the batch.
        token_is_decode = _get_token_phase_mask()
        if token_is_decode is not None:
            try:
                m = token_is_decode
                if not torch.is_tensor(m):
                    m = torch.as_tensor(m, dtype=torch.bool, device=ids.device)
                elif m.device != ids.device:
                    m = m.to(device=ids.device)
                m = m[: ids.shape[0]]
                if m.numel() == ids.shape[0]:
                    ids_decode = ids[m]
                    ids_prefill = ids[~m]

                    n_decode_tokens = int(ids_decode.shape[0])
                    n_mask_tokens = int(ids.shape[0])

                    hist_p = None
                    hist1_p = None
                    if ids_prefill.numel() > 0:
                        flat_p = ids_prefill.reshape(-1)
                        hist_p = torch.bincount(flat_p, minlength=num_experts)
                        hist1_p = torch.bincount(ids_prefill[:, 0], minlength=num_experts)

                    hist_d = None
                    hist1_d = None
                    if ids_decode.numel() > 0:
                        flat_d = ids_decode.reshape(-1)
                        hist_d = torch.bincount(flat_d, minlength=num_experts)
                        hist1_d = torch.bincount(ids_decode[:, 0], minlength=num_experts)

                    with _lock:
                        layer = _get_or_create_layer(layer_name, num_experts, k_experts)
                        layer.cnt_topk += hist.detach().cpu().numpy().astype(np.int64, copy=False)
                        layer.cnt_top1 += hist1.detach().cpu().numpy().astype(np.int64, copy=False)
                        layer.tokens_processed += int(ids.shape[0])

                        layer.dbg_mask_tokens += n_mask_tokens
                        layer.dbg_mask_decode += n_decode_tokens

                        if hist_p is not None:
                            layer.cnt_topk_prefill += hist_p.detach().cpu().numpy().astype(
                                np.int64, copy=False
                            )
                            layer.cnt_top1_prefill += hist1_p.detach().cpu().numpy().astype(
                                np.int64, copy=False
                            )
                            layer.tokens_prefill += int(ids_prefill.shape[0])

                        if hist_d is not None:
                            layer.cnt_topk_decode += hist_d.detach().cpu().numpy().astype(
                                np.int64, copy=False
                            )
                            layer.cnt_top1_decode += hist1_d.detach().cpu().numpy().astype(
                                np.int64, copy=False
                            )
                            layer.tokens_decode += int(ids_decode.shape[0])
                    return
            except Exception:
                # Fall back to coarse phase bucketing below.
                pass

            # Mask was present but invalid; count it for debugging.
            try:
                with _lock:
                    layer = _get_or_create_layer(layer_name, num_experts, k_experts)
                    layer.dbg_mask_mismatch += int(ids.shape[0])
            except Exception:
                pass
        else:
            # No mask was set/visible for this token batch.
            try:
                with _lock:
                    layer = _get_or_create_layer(layer_name, num_experts, k_experts)
                    layer.dbg_mask_absent += int(ids.shape[0])
            except Exception:
                pass

        with _lock:
            layer = _get_or_create_layer(layer_name, num_experts, k_experts)
            layer.cnt_topk += hist.detach().cpu().numpy().astype(np.int64, copy=False)
            layer.cnt_top1 += hist1.detach().cpu().numpy().astype(np.int64, copy=False)
            layer.tokens_processed += int(ids.shape[0])

            phase = _phase_for_counting()
            if phase == _PHASE_PREFILL:
                layer.cnt_topk_prefill += hist.detach().cpu().numpy().astype(np.int64, copy=False)
                layer.cnt_top1_prefill += hist1.detach().cpu().numpy().astype(np.int64, copy=False)
                layer.tokens_prefill += int(ids.shape[0])
            elif phase == _PHASE_DECODE:
                layer.cnt_topk_decode += hist.detach().cpu().numpy().astype(np.int64, copy=False)
                layer.cnt_top1_decode += hist1.detach().cpu().numpy().astype(np.int64, copy=False)
                layer.tokens_decode += int(ids.shape[0])

    except Exception:
        # Never fail the model forward due to stats.
        return


def record_shared(*, layer_name: str, num_tokens: int) -> None:
    if not _should_write():
        return
    if num_tokens <= 0:
        return

    _ensure_registered()

    token_is_decode = _get_token_phase_mask()
    if token_is_decode is not None:
        try:
            import torch

            m = token_is_decode
            if not torch.is_tensor(m):
                m = torch.as_tensor(m, dtype=torch.bool)
            m = m[:num_tokens]
            if m.numel() == num_tokens:
                n_decode = int(m.sum().item())
                n_prefill = int(num_tokens) - n_decode
                with _lock:
                    _shared_counts[layer_name] = _shared_counts.get(layer_name, 0) + int(num_tokens)
                    if n_prefill:
                        _shared_counts_prefill[layer_name] = _shared_counts_prefill.get(
                            layer_name, 0
                        ) + n_prefill
                    if n_decode:
                        _shared_counts_decode[layer_name] = _shared_counts_decode.get(
                            layer_name, 0
                        ) + n_decode
                return
        except Exception:
            pass

    with _lock:
        _shared_counts[layer_name] = _shared_counts.get(layer_name, 0) + int(num_tokens)
        phase = _phase_for_counting()
        if phase == _PHASE_PREFILL:
            _shared_counts_prefill[layer_name] = _shared_counts_prefill.get(layer_name, 0) + int(
                num_tokens
            )
        elif phase == _PHASE_DECODE:
            _shared_counts_decode[layer_name] = _shared_counts_decode.get(layer_name, 0) + int(
                num_tokens
            )


def flush(reason: str | None = None) -> None:
    if not _should_write():
        return

    stats_dir = Path(os.environ["VLLM_MOE_STATS_DIR"]).expanduser()
    stats_dir.mkdir(parents=True, exist_ok=True)

    dom = _domain()
    rk = _rank()
    pid = os.getpid()

    with _lock:
        if not _layers:
            return

        # Build dense matrices. Some layers might have been created by record_shared
        # before record_topk, in which case num_experts==0. We skip those for now.
        valid_layers = [l for l in _layers if l.num_experts > 0 and l.k_experts >= 0]
        if not valid_layers:
            return

        layer_names = [l.layer_name for l in valid_layers]
        num_experts = valid_layers[0].num_experts
        k_experts = valid_layers[0].k_experts

        cnt_topk = np.stack([l.cnt_topk for l in valid_layers], axis=0)
        cnt_top1 = np.stack([l.cnt_top1 for l in valid_layers], axis=0)
        tokens_processed = np.array([l.tokens_processed for l in valid_layers], dtype=np.int64)

        cnt_topk_prefill = np.stack([l.cnt_topk_prefill for l in valid_layers], axis=0)
        cnt_top1_prefill = np.stack([l.cnt_top1_prefill for l in valid_layers], axis=0)
        tokens_prefill = np.array([l.tokens_prefill for l in valid_layers], dtype=np.int64)

        cnt_topk_decode = np.stack([l.cnt_topk_decode for l in valid_layers], axis=0)
        cnt_top1_decode = np.stack([l.cnt_top1_decode for l in valid_layers], axis=0)
        tokens_decode = np.array([l.tokens_decode for l in valid_layers], dtype=np.int64)

        dbg_mask_tokens = np.array([l.dbg_mask_tokens for l in valid_layers], dtype=np.int64)
        dbg_mask_decode = np.array([l.dbg_mask_decode for l in valid_layers], dtype=np.int64)
        dbg_mask_mismatch = np.array([l.dbg_mask_mismatch for l in valid_layers], dtype=np.int64)
        dbg_mask_absent = np.array([l.dbg_mask_absent for l in valid_layers], dtype=np.int64)

        # Shared counts are recorded independently (shared expert is counted
        # separately from the top-k experts).
        cnt_shared = np.array(
            [_shared_counts.get(l.layer_name, 0) for l in valid_layers], dtype=np.int64
        )

        cnt_shared_prefill = np.array(
            [_shared_counts_prefill.get(l.layer_name, 0) for l in valid_layers], dtype=np.int64
        )
        cnt_shared_decode = np.array(
            [_shared_counts_decode.get(l.layer_name, 0) for l in valid_layers], dtype=np.int64
        )

    out = stats_dir / f"routing_{dom}_rank{rk}_pid{pid}.npz"
    np.savez_compressed(
        out,
        layer_names=np.array(layer_names, dtype=object),
        cnt_topk=cnt_topk,
        cnt_top1=cnt_top1,
        tokens_processed=tokens_processed,
        cnt_topk_prefill=cnt_topk_prefill,
        cnt_top1_prefill=cnt_top1_prefill,
        tokens_prefill=tokens_prefill,
        cnt_topk_decode=cnt_topk_decode,
        cnt_top1_decode=cnt_top1_decode,
        tokens_decode=tokens_decode,
        dbg_mask_tokens=dbg_mask_tokens,
        dbg_mask_decode=dbg_mask_decode,
        dbg_mask_mismatch=dbg_mask_mismatch,
        dbg_mask_absent=dbg_mask_absent,
        dbg_set_mask_calls=np.int64(_dbg_set_mask_calls),
        dbg_set_mask_clears=np.int64(_dbg_set_mask_clears),
        dbg_set_mask_failures=np.int64(_dbg_set_mask_failures),
        dbg_set_mask_last_stage=np.int64(_dbg_set_mask_last_stage),
        k_experts=np.int64(k_experts),
        num_experts=np.int64(num_experts),
        domain=np.array(dom, dtype=object),
        rank=np.int64(rk),
        pid=np.int64(pid),
        reason=np.array(reason or "atexit", dtype=object),
    )

    # Only write shared fields if any shared tokens were recorded.
    # (Models without shared experts should not be forced to carry this field.)
    try:
        if int(cnt_shared.sum()) > 0:
            # Append shared arrays by re-saving with additional fields.
            # NOTE: numpy does not support in-place update of npz.
            # We keep this path minimal; shared is optional.
            np.savez_compressed(
                out,
                layer_names=np.array(layer_names, dtype=object),
                cnt_topk=cnt_topk,
                cnt_top1=cnt_top1,
                cnt_shared=cnt_shared,
                tokens_processed=tokens_processed,
                cnt_topk_prefill=cnt_topk_prefill,
                cnt_top1_prefill=cnt_top1_prefill,
                tokens_prefill=tokens_prefill,
                cnt_topk_decode=cnt_topk_decode,
                cnt_top1_decode=cnt_top1_decode,
                tokens_decode=tokens_decode,
                dbg_mask_tokens=dbg_mask_tokens,
                dbg_mask_decode=dbg_mask_decode,
                dbg_mask_mismatch=dbg_mask_mismatch,
                dbg_mask_absent=dbg_mask_absent,
                dbg_set_mask_calls=np.int64(_dbg_set_mask_calls),
                dbg_set_mask_clears=np.int64(_dbg_set_mask_clears),
                dbg_set_mask_failures=np.int64(_dbg_set_mask_failures),
                dbg_set_mask_last_stage=np.int64(_dbg_set_mask_last_stage),
                cnt_shared_prefill=cnt_shared_prefill,
                cnt_shared_decode=cnt_shared_decode,
                k_experts=np.int64(k_experts),
                num_experts=np.int64(num_experts),
                domain=np.array(dom, dtype=object),
                rank=np.int64(rk),
                pid=np.int64(pid),
                reason=np.array(reason or "atexit", dtype=object),
            )
    except Exception:
        pass


# ============================================================
# E1.3 additions: In-memory stats API for experiment runner
# ============================================================

def clear() -> None:
    """Clear all collected statistics. Useful for per-domain collection in E1.3."""
    global _layers, _layer_index, _shared_counts, _shared_counts_prefill, _shared_counts_decode
    global _dbg_set_mask_calls, _dbg_set_mask_clears, _dbg_set_mask_failures, _dbg_set_mask_last_stage
    global _runtime_enabled
    
    with _lock:
        _layers.clear()
        _layer_index.clear()
        _shared_counts.clear()
        _shared_counts_prefill.clear()
        _shared_counts_decode.clear()
    
    _dbg_set_mask_calls = 0
    _dbg_set_mask_clears = 0
    _dbg_set_mask_failures = 0
    _dbg_set_mask_last_stage = 0


def get_stats() -> dict:
    """Get current statistics as a dictionary. Useful for in-memory analysis in E1.3.
    
    Returns:
        Dictionary with:
        - layer_names: list of layer names
        - expert_counts: [L, E] matrix of topk counts per layer/expert
        - tokens_processed: list of token counts per layer
        - k_experts: number of experts selected per token
        - num_experts: total number of experts
    """
    with _lock:
        if not _layers:
            return {}
        
        valid_layers = [l for l in _layers if l.num_experts > 0 and l.k_experts >= 0]
        if not valid_layers:
            return {}
        
        # Build expert_counts matrix [L, E]
        expert_counts = np.stack([l.cnt_topk for l in valid_layers], axis=0)
        
        return {
            "layer_names": [l.layer_name for l in valid_layers],
            "expert_counts": expert_counts.tolist(),
            "tokens_processed": [l.tokens_processed for l in valid_layers],
            "k_experts": valid_layers[0].k_experts,
            "num_experts": valid_layers[0].num_experts,
        }
