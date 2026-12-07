"""Execute actual INT8 kernels; a passing CPU suite is not CUDA evidence."""

import importlib.util

import pytest
import torch

from kandinsky.runtime.kernels import SelfAttentionEngine
from kandinsky.runtime.quantize.int8_convrot import Int8ConvRotLinear

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or importlib.util.find_spec("comfy_kitchen") is None,
    reason="CUDA and optional Kitchen are required",
)


def hadamard(size):
    # ConvRot uses the regular power-of-four matrix, not Sylvester's ordering.
    base = torch.ones(4, 4, dtype=torch.float32)
    base[0, 3] = base[1, 2] = base[2, 1] = base[3, 0] = -1
    matrix = base
    while matrix.shape[0] < size:
        matrix = torch.kron(matrix, base)
    return matrix / size**0.5


@pytest.mark.parametrize(("width", "group"), [(256, 256), (896, 64), (64, 16)])
@pytest.mark.parametrize("rows", [1, 3, 64])
def test_kernel_matches_independent_rotated_integer_reference(width, group, rows):
    generator = torch.Generator().manual_seed(1763)
    x = torch.randn(rows, width, generator=generator).to(torch.bfloat16)
    qweight = torch.randint(-40, 41, (64, width), generator=generator, dtype=torch.int8)
    scales = torch.linspace(0.001, 0.004, 64).reshape(64, 1)
    bias = torch.linspace(-0.1, 0.1, 64).to(torch.bfloat16)
    rotated = (x.float().reshape(rows, -1, group) @ hadamard(group)).reshape(rows, width)
    # Kitchen fuses group-256 rotation without a BF16 HBM round trip. Its
    # group-64/16 path materializes the rotation in the activation dtype.
    if group != 256:
        rotated = rotated.to(x.dtype)
    xscale = rotated.float().abs().amax(-1, keepdim=True).clamp_min(1e-30) / 127
    # Quantization division/rounding follows the activation's BF16 arithmetic,
    # even though the persisted/dequantization scales are FP32.
    qx = (rotated / xscale.to(x.dtype)).to(x.dtype).round().clamp(-128, 127).to(torch.int32)
    expected = (qx @ qweight.int().T).float() * xscale * scales.T + bias.float()
    layer = Int8ConvRotLinear(width, 64, group_size=group, bias=True, device="cuda")
    layer.weight.copy_(qweight)
    layer.weight_scale.copy_(scales)
    layer.bias.copy_(bias)
    actual = layer(x.cuda()).cpu()
    assert actual.shape == (rows, 64)
    assert actual.dtype == torch.bfloat16
    torch.testing.assert_close(actual.float(), expected, rtol=0.025, atol=0.025)


def test_regional_compile_uses_real_int8_operator():
    layer = Int8ConvRotLinear(256, 64, group_size=256, bias=False, device="cuda")
    layer.weight.fill_(2)
    layer.weight_scale.fill_(0.01)
    x = torch.linspace(-1, 1, 3 * 256, device="cuda").reshape(3, 256).to(torch.bfloat16)
    expected = layer(x)
    compiled = torch.compile(layer, fullgraph=True)
    torch.testing.assert_close(compiled(x), expected, rtol=0, atol=0)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("masked", [False, True])
@pytest.mark.parametrize("head_dim,queries,keys", [(64, 17, 29), (128, 257, 513)])
def test_kitchen_output_matches_independent_sdpa_with_unequal_lengths(dtype, masked, head_dim, queries, keys):
    generator = torch.Generator(device="cuda").manual_seed(76231)
    q = torch.randn(2, queries, 4, head_dim, device="cuda", dtype=dtype, generator=generator)
    k = torch.randn(2, keys, 4, head_dim, device="cuda", dtype=dtype, generator=generator)
    v = torch.randn(2, keys, 4, head_dim, device="cuda", dtype=dtype, generator=generator)
    mask = (torch.arange(keys, device="cuda") < keys // 2)[None, None, None, :] if masked else None
    actual = SelfAttentionEngine("kitchen_int8").get_attention(mask)(q, k, v, attn_mask=mask)
    expected = torch.nn.functional.scaled_dot_product_attention(
        q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), attn_mask=mask
    ).transpose(1, 2)
    assert actual.shape == q.shape and actual.dtype == dtype
    assert torch.isfinite(actual).all()
    torch.testing.assert_close(actual, expected, rtol=0.08, atol=0.035)
