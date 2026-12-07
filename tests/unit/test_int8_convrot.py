"""INT8 policy must not quantize the numerically sensitive FP32 paths."""

import builtins
import importlib
import importlib.util

import pytest
import torch


def runtime():
    name = "kandinsky.runtime.quantize.int8_convrot"
    assert importlib.util.find_spec(name) is not None, "INT8 ConvRot runtime is missing"
    return importlib.import_module(name)


@pytest.mark.parametrize("name", [
    "visual_transformer_blocks.0.va_modulation.out_layer",
    "visual_transformer_blocks.1.audio_dec_block.visual_modulation.out_layer",
    "video_text_transformer_blocks.0.modulation.out_layer",
    "audio_out_layer.modulation.out_layer",
    "video_time_embeddings.timestep_embedder.linear_1",
    "out_layer.out_layer",
])
def test_sensitive_linear_is_protected(name):
    assert runtime().is_protected_linear(name)


@pytest.mark.parametrize("name", [
    "visual_transformer_blocks.0.video_dec_block.self_attention.to_query",
    "visual_transformer_blocks.1.audio_dec_block.feed_forward.net.0.proj",
    "audio_text_transformer_blocks.0.attn.to_key",
])
def test_attention_and_ffn_can_be_quantized(name):
    assert not runtime().is_protected_linear(name)


@pytest.mark.parametrize(("width", "group"), [(4096, 256), (896, 64), (48, 16)])
def test_group_size_handles_lite_audio(width, group):
    assert runtime().convrot_group_size(width) == group


@pytest.mark.parametrize("width", [0, -16, 17])
def test_unsupported_rotation_width_is_rejected(width):
    with pytest.raises(ValueError):
        runtime().convrot_group_size(width)


def test_quantized_storage_survives_state_dict_roundtrip_without_tensor_subclasses():
    cls = runtime().Int8ConvRotLinear
    layer = cls(64, 32, group_size=64, bias=True, device="cpu")
    layer.weight.copy_(torch.arange(64, dtype=torch.int8).repeat(32, 1))
    layer.weight_scale.fill_(0.1234567)
    layer.bias.fill_(0.25)
    other = cls(64, 32, group_size=64, bias=True, device="cpu")
    other.load_state_dict(layer.state_dict(), strict=True)
    assert other.weight.dtype == torch.int8
    assert other.weight_scale.dtype == torch.float32
    assert torch.equal(layer.weight, other.weight)
    assert torch.equal(layer.weight_scale, other.weight_scale)
    assert all(type(t) in (torch.Tensor, torch.nn.Parameter) for t in other.state_dict().values())
    assert sum(t.numel() * t.element_size() for t in other.buffers()) < 64 * 32 * 2


def test_int8_scale_is_not_rounded_by_module_dtype_conversion():
    layer = runtime().Int8ConvRotLinear(64, 32, group_size=64, bias=False, device="cpu")
    layer.weight_scale.fill_(0.1234567)
    before = layer.weight_scale.clone()
    layer.to(dtype=torch.bfloat16)
    assert layer.weight.dtype == torch.int8
    assert layer.weight_scale.dtype == torch.float32
    assert torch.equal(layer.weight_scale, before)


def test_cpu_generation_does_not_silently_use_float_matmul():
    layer = runtime().Int8ConvRotLinear(64, 32, group_size=64, bias=False, device="cpu")
    with pytest.raises(RuntimeError, match="CUDA"):
        layer(torch.ones(2, 64, dtype=torch.bfloat16))


def test_group_must_divide_input_width():
    with pytest.raises(ValueError):
        runtime().Int8ConvRotLinear(64, 32, group_size=256, bias=False, device="cpu")


def test_missing_optional_backend_has_actionable_error(monkeypatch):
    module = runtime()
    original_import = builtins.__import__

    def without_kitchen(name, *args, **kwargs):
        if name == "comfy_kitchen":
            raise ImportError("optional backend is not installed")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", without_kitchen)
    with pytest.raises(RuntimeError, match="--extra int8"):
        module.kitchen()
