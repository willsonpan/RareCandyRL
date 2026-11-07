"""Pure-PyTorch stand-in for flash-attn 2: the two functions amago calls (flash_attn_qkvpacked_func,
flash_attn_with_kvcache), for machines without a flash-attn build (e.g. PyTorch 2.14 / CUDA 13).

Same math as flash-attn: softmax attention with an optional causal mask and sliding window ``window_size =
(left, right)`` (-1 = unlimited), queries aligned to the end of the keys, and in-place key/value cache writes. It is
slower than the real kernel and meant for inference (dropout only in the packed function). Installed into the
metamon environment through a .pth file (see bridge/README or the setup notes); remove that file to undo it.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

__version__ = "2.0.0+rarecandy.shim"


def _allowed(q_pos: torch.Tensor, k_pos: torch.Tensor, k_valid: torch.Tensor, causal: bool,
             window: tuple[int, int]) -> torch.Tensor:
    """Boolean (B, Lq, Lk): may query i see key j. q_pos (B, Lq) and k_pos (Lk,) are absolute positions."""
    left, right = int(window[0]), int(window[1])
    rel = k_pos[None, None, :] - q_pos[:, :, None]               # key position minus query position
    ok = k_valid[:, None, :].expand(rel.shape).clone()
    if causal:
        ok &= rel <= 0
    if right >= 0:
        ok &= rel <= right
    if left >= 0:
        ok &= rel >= -left
    return ok


def _attend(q, k, v, ok, softmax_scale=None, dropout_p: float = 0.0):
    """q (B, Lq, H, D), k / v (B, Lk, H, D), ok (B, Lq, Lk) -> (B, Lq, H, D)."""
    scale = softmax_scale if softmax_scale is not None else 1.0 / math.sqrt(q.shape[-1])
    qh, kh, vh = (t.transpose(1, 2) for t in (q, k, v))
    out = F.scaled_dot_product_attention(qh, kh, vh, attn_mask=ok[:, None], dropout_p=dropout_p, scale=scale)
    return out.transpose(1, 2).contiguous()


def flash_attn_qkvpacked_func(qkv, dropout_p=0.0, softmax_scale=None, causal=False, window_size=(-1, -1), **_):
    """qkv (B, L, 3, H, D) -> (B, L, H, D)."""
    q, k, v = qkv.unbind(dim=2)
    b, n = q.shape[:2]
    pos = torch.arange(n, device=q.device)
    valid = torch.ones(b, n, dtype=torch.bool, device=q.device)
    return _attend(q, k, v, _allowed(pos[None].expand(b, n), pos, valid, causal, window_size), softmax_scale, dropout_p)


def flash_attn_func(q, k, v, dropout_p=0.0, softmax_scale=None, causal=False, window_size=(-1, -1), **_):
    """q (B, Lq, H, D), k / v (B, Lk, H, D); queries aligned to the last keys."""
    b, lq = q.shape[:2]
    lk = k.shape[1]
    q_pos = (torch.arange(lq, device=q.device) + (lk - lq))[None].expand(b, lq)
    valid = torch.ones(b, lk, dtype=torch.bool, device=q.device)
    ok = _allowed(q_pos, torch.arange(lk, device=q.device), valid, causal, window_size)
    return _attend(q, k, v, ok, softmax_scale, dropout_p)


def flash_attn_with_kvcache(q, k_cache, v_cache, k=None, v=None, cache_seqlens=None, softmax_scale=None,
                            causal=False, window_size=(-1, -1), **_):
    """Write k / v into the caches at ``cache_seqlens`` (in place), then attend q over each row's filled cache."""
    b, lq = q.shape[:2]
    if cache_seqlens is None:
        seq = torch.zeros(b, dtype=torch.long, device=q.device)
    elif isinstance(cache_seqlens, int):
        seq = torch.full((b,), cache_seqlens, dtype=torch.long, device=q.device)
    else:
        seq = cache_seqlens.to(device=q.device, dtype=torch.long)
    new = 0
    if k is not None and v is not None:
        new = k.shape[1]
        idx = seq[:, None] + torch.arange(new, device=q.device)[None]
        rows = torch.arange(b, device=q.device)[:, None].expand_as(idx)
        k_cache[rows, idx] = k.to(k_cache.dtype)
        v_cache[rows, idx] = v.to(v_cache.dtype)
    total = seq + new
    lk = int(total.max().item())
    kc = torch.nan_to_num(k_cache[:, :lk]).to(q.dtype)              # amago fills unused cache slots with NaN
    vc = torch.nan_to_num(v_cache[:, :lk]).to(q.dtype)
    k_pos = torch.arange(lk, device=q.device)
    valid = k_pos[None, :] < total[:, None]
    q_pos = total[:, None] - lq + torch.arange(lq, device=q.device)[None]
    return _attend(q, kc, vc, _allowed(q_pos, k_pos, valid, causal, window_size), softmax_scale)