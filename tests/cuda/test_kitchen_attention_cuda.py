"""Run the actual Kitchen INT8 attention path, including masked DiT slots."""
import importlib.util

import pytest
import torch
import torch.nn.functional as F

from kandinsky.core.components.dit import (
    MultiheadCrossAttention,
    MultiheadSelfAttentionEnc,
)
from kandinsky.runtime.kernels import SelfAttentionEngine

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or importlib.util.find_spec('comfy_kitchen') is None,
    reason='CUDA and optional Kitchen are required',
)


@pytest.mark.parametrize('dtype', [torch.float16, torch.bfloat16])
@pytest.mark.parametrize('masked', [False, True])
@pytest.mark.parametrize('head_dim,queries,keys', [(64, 17, 29), (128, 257, 513)])
def test_kitchen_output_matches_independent_sdpa_with_unequal_lengths(dtype, masked, head_dim, queries, keys):
    generator = torch.Generator(device='cuda').manual_seed(76231)
    q = torch.randn(2, queries, 4, head_dim, device='cuda', dtype=dtype, generator=generator)
    k = torch.randn(2, keys, 4, head_dim, device='cuda', dtype=dtype, generator=generator)
    v = torch.randn(2, keys, 4, head_dim, device='cuda', dtype=dtype, generator=generator)
    mask = (torch.arange(keys, device='cuda') < keys // 2)[None, None, None, :] if masked else None
    actual = SelfAttentionEngine('kitchen_int8').get_attention(mask)(q, k, v, attn_mask=mask)
    expected = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), attn_mask=mask).transpose(1, 2)
    assert actual.shape == q.shape and actual.dtype == dtype
    assert torch.isfinite(actual).all()
    torch.testing.assert_close(actual, expected, rtol=0.08, atol=0.035)


@pytest.mark.parametrize('cross', [False, True])
@torch.no_grad()
def test_padded_dit_attention_really_executes_kitchen_masked_operator(cross):
    from torch.profiler import ProfilerActivity, profile

    cls = MultiheadCrossAttention if cross else MultiheadSelfAttentionEnc
    layer = cls(64, 64, engine='kitchen_int8', text_token_padding=True).to('cuda', dtype=torch.bfloat16)
    x = torch.linspace(-1, 1, 3 * 64, device='cuda').reshape(1, 3, 64).to(torch.bfloat16)
    mask = torch.tensor([True, True, False], device='cuda')[None, None, None, :]
    with profile(activities=[ProfilerActivity.CPU]) as trace:
        out = layer(x, x if cross else torch.eye(2, device='cuda'), attn_mask=mask)
    assert torch.isfinite(out).all() and out.shape == x.shape
    assert any(event.key == 'comfy_kitchen::int8_attention_masked' for event in trace.key_averages())


def test_kitchen_adapter_supports_fullgraph_compile():
    kernel = SelfAttentionEngine('kitchen_int8').get_attention()
    q = torch.linspace(-1, 1, 17 * 64, device='cuda').reshape(1, 17, 1, 64).to(torch.bfloat16)
    expected = kernel(q, q, q)
    actual = torch.compile(kernel, fullgraph=True)(q, q, q)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
