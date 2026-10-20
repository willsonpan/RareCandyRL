"""The flash-attn stand-in matches direct attention, including the sliding window and the cache."""

import importlib.util
import math
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
SHIM = Path(__file__).resolve().parents[1] / "bridge" / "flash_attn_shim" / "flash_attn" / "__init__.py"


def _shim():
    spec = importlib.util.spec_from_file_location("rarecandy_flash_attn_shim", SHIM)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _reference(q, k, v, left):
    """Direct causal attention where query i sees keys max(0, i - left) .. i."""
    b, n, h, d = q.shape
    out = torch.zeros_like(q)
    for i in range(n):
        lo = 0 if left < 0 else max(0, i - left)
        s = torch.einsum("bhd,bjhd->bhj", q[:, i], k[:, lo:i + 1]) / math.sqrt(d)
        out[:, i] = torch.einsum("bhj,bjhd->bhd", torch.softmax(s, dim=-1), v[:, lo:i + 1])
    return out


@pytest.mark.parametrize("left", [-1, 0, 3])
def test_packed_matches_reference(left):
    fa = _shim()
    torch.manual_seed(0)
    qkv = torch.randn(2, 9, 3, 2, 8)
    out = fa.flash_attn_qkvpacked_func(qkv, causal=True, window_size=(left, 0))
    q, k, v = qkv.unbind(2)
    assert torch.allclose(out, _reference(q, k, v, left), atol=1e-5)


@pytest.mark.parametrize("left", [-1, 3])
def test_cache_decoding_matches_packed(left):
    fa = _shim()
    torch.manual_seed(1)
    b, n, h, d = 2, 9, 2, 8
    qkv = torch.randn(b, n, 3, h, d)
    full = fa.flash_attn_qkvpacked_func(qkv, causal=True, window_size=(left, 0))
    kc = torch.full((b, 16, h, d), float("nan"))
    vc = torch.full((b, 16, h, d), float("nan"))
    lens = torch.zeros(b, dtype=torch.int32)
    for t in range(n):
        q, k, v = qkv[:, t:t + 1].unbind(2)
        out = fa.flash_attn_with_kvcache(q, kc, vc, k=k, v=v, cache_seqlens=lens, causal=True, window_size=(left, 0))
        assert torch.allclose(out[:, 0], full[:, t], atol=1e-5)
        lens += 1