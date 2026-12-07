"""Execute actual INT8 kernels; a passing CPU suite is not CUDA evidence."""

import importlib
import importlib.util

import pytest
import torch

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
    runtime = importlib.import_module("kandinsky.runtime.quantize.int8_convrot")
    generator = torch.Generator().manual_seed(1763)
    # Synthetic operator fixtures are deterministic; these are not video seeds.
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
    layer = runtime.Int8ConvRotLinear(width, 64, group_size=group, bias=True, device="cuda")
    layer.weight.copy_(qweight)
    layer.weight_scale.copy_(scales)
    layer.bias.copy_(bias)
    actual = layer(x.cuda()).cpu()
    assert actual.shape == (rows, 64)
    assert actual.dtype == torch.bfloat16
    torch.testing.assert_close(actual.float(), expected, rtol=0.025, atol=0.025)


def test_regional_compile_uses_real_int8_operator():
    runtime = importlib.import_module("kandinsky.runtime.quantize.int8_convrot")
    layer = runtime.Int8ConvRotLinear(256, 64, group_size=256, bias=False, device="cuda")
    layer.weight.fill_(2)
    layer.weight_scale.fill_(0.01)
    x = torch.linspace(-1, 1, 3 * 256, device="cuda").reshape(3, 256).to(torch.bfloat16)
    expected = layer(x)
    compiled = torch.compile(layer, fullgraph=True)
    torch.testing.assert_close(compiled(x), expected, rtol=0, atol=0)


def test_module_offload_pins_integer_weight_buffers():
    from kandinsky.runtime.offload.common import _pin_module
    from kandinsky.runtime.quantize.int8_convrot import Int8ConvRotLinear

    layer = Int8ConvRotLinear(256, 64, group_size=256, bias=False, device="cpu")
    _pin_module(layer)
    assert layer.weight.is_pinned(), "INT8 weight must support asynchronous H2D just like floating weights"
    assert layer.weight.dtype == torch.int8


@pytest.mark.parametrize("strategy", ["module", "block"])
@torch.no_grad()
def test_offload_stages_plain_int8_buffers_and_restores_cpu_storage(strategy):
    from kandinsky.runtime.offload import build_offload
    from kandinsky.runtime.quantize.int8_convrot import Int8ConvRotLinear

    class Toy(torch.nn.Module):
        def __init__(self):
            super().__init__()
            layer = Int8ConvRotLinear(256, 64, group_size=256, bias=False, device="cpu")
            layer.weight.fill_(2)
            layer.weight_scale.fill_(0.0034567)
            self.visual_transformer_blocks = torch.nn.ModuleList([torch.nn.Sequential(layer)])

        def forward(self, x):
            return self.visual_transformer_blocks[0](x)

    model = Toy()
    layer = model.visual_transformer_blocks[0][0]
    scales = layer.weight_scale.clone()
    offload = build_offload(strategy, torch.device("cuda"), pin_memory=True)
    offload.register("dit", model)
    x = torch.ones(3, 256, device="cuda", dtype=torch.bfloat16)
    with offload.use("dit"):
        output = model(x)
        assert torch.isfinite(output).all()
    assert layer.weight.device.type == "cpu"
    assert layer.weight.dtype == torch.int8
    assert layer.weight_scale.dtype == torch.float32
    assert torch.equal(layer.weight_scale, scales)


@torch.no_grad()
def test_real_transformer_block_regional_compile_preserves_int8_execution():
    from kandinsky.core.components.dit import TransformerEncoderBlock
    from kandinsky.runtime.compile import DiTCompiler
    from kandinsky.runtime.quantize.int8_convrot import (
        Int8ConvRotLinear,
        convrot_group_size,
    )

    block = TransformerEncoderBlock(64, 32, 128, 64, engine="sdpa").to("cuda", dtype=torch.bfloat16)
    block.text_modulation.float()
    block.text_modulation.out_layer.weight.fill_(0.01)
    block.text_modulation.out_layer.bias.fill_(0.02)
    for name, module in list(block.named_modules()):
        if type(module) is torch.nn.Linear and "modulation" not in name:
            quantized = Int8ConvRotLinear(
                module.in_features, module.out_features,
                group_size=convrot_group_size(module.in_features), bias=module.bias is not None, device="cuda",
            )
            quantized.weight.copy_(torch.arange(module.in_features, device="cuda", dtype=torch.int8).repeat(module.out_features, 1))
            quantized.weight_scale.fill_(0.0001)
            if quantized.bias is not None:
                quantized.bias.zero_()
            block.set_submodule(name, quantized)
    x = torch.linspace(-1, 1, 3 * 64, device="cuda").reshape(1, 3, 64).to(torch.bfloat16)
    time = torch.ones(1, 32, device="cuda", dtype=torch.bfloat16)
    rope = torch.eye(2, device="cuda")
    expected = block(x, time, rope)
    assert not torch.equal(expected, x), "Active gates must exercise attention/FFN results"
    DiTCompiler("torch").apply(block)
    actual = block(x, time, rope)
    assert torch.isfinite(actual).all()
    torch.testing.assert_close(actual, expected, rtol=0.03, atol=0.03)


@pytest.mark.parametrize('destination', ['cuda', 'cpu'])
def test_offload_copies_each_integer_and_scale_buffer_only_once(destination):
    from kandinsky.runtime.quantize.int8_convrot import Int8ConvRotLinear

    initial = 'cpu' if destination == 'cuda' else 'cuda'
    layer = Int8ConvRotLinear(256, 64, group_size=256, bias=False, device=initial)
    layer.weight_scale.fill_(0.1234567)
    # Profile real transfers. A duplicate scale.to from the original device
    # introduces a third _to_copy and synchronizes every prefetched layer.
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as trace:
        layer.to(destination, non_blocking=True)
    torch.cuda.synchronize()
    copies = [event for event in trace.events() if event.name == 'aten::_to_copy']
    assert len(copies) == 2, [(event.name, event.input_shapes) for event in copies]
    assert layer.weight_scale.dtype == torch.float32
    torch.testing.assert_close(layer.weight_scale.cpu(), torch.full((64, 1), 0.1234567))
