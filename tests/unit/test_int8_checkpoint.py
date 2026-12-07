"""Exercise real safetensors artifacts and real module replacement."""

import importlib
import importlib.util
import json

import pytest
import torch
from safetensors.torch import save_file


def loader():
    name = "kandinsky.runtime.quantize.checkpoint"
    assert importlib.util.find_spec(name) is not None, "INT8 checkpoint loader is missing"
    return importlib.import_module(name)


def small_model():
    model = torch.nn.Module()
    model.visual_transformer_blocks = torch.nn.ModuleList([torch.nn.Module()])
    block = model.visual_transformer_blocks[0]
    block.video_dec_block = torch.nn.Module()
    block.video_dec_block.self_attention = torch.nn.Module()
    block.video_dec_block.self_attention.to_query = torch.nn.Linear(64, 32)
    block.va_modulation = torch.nn.Module()
    block.va_modulation.out_layer = torch.nn.Linear(16, 32)
    return model


QUERY = "visual_transformer_blocks.0.video_dec_block.self_attention.to_query"
MOD = "visual_transformer_blocks.0.va_modulation.out_layer"
NATIVE_QUERY = "visual_blocks.0.videoT.self_attention.to_query"
NATIVE_MOD = "visual_blocks.0.va_modulation.out_layer"


def artifact(model, *, native=False, group=64):
    tensors = {key: value.detach().clone() for key, value in model.state_dict().items()}
    tensors[QUERY + ".weight"] = torch.full((32, 64), 3, dtype=torch.int8)
    tensors[QUERY + ".weight_scale"] = torch.full((32, 1), 0.0034567)
    tensors[QUERY + ".comfy_quant"] = torch.tensor(list(json.dumps({
        "format": "int8_tensorwise", "convrot": True, "convrot_groupsize": group,
    }).encode()), dtype=torch.uint8)
    tensors[MOD + ".weight"].fill_(0.1234567)
    tensors[MOD + ".bias"].fill_(-0.2345678)
    if native:
        tensors = {key.replace(QUERY, NATIVE_QUERY).replace(MOD, NATIVE_MOD): value for key, value in tensors.items()}
    return tensors


@pytest.mark.parametrize("native", [False, True])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
def test_loads_both_layouts_and_preserves_original_modulation(tmp_path, native, dtype):
    model = small_model()
    tensors = artifact(model, native=native)
    mod_key = NATIVE_MOD if native else MOD
    tensors[mod_key + ".weight"] = tensors[mod_key + ".weight"].to(dtype)
    tensors[mod_key + ".bias"] = tensors[mod_key + ".bias"].to(dtype)
    path = tmp_path / "model.safetensors"
    save_file(tensors, path)
    loader().load_int8_checkpoint(model, path)
    layer = model.get_submodule(QUERY)
    assert layer.weight.dtype == torch.int8
    assert layer.weight_scale.dtype == torch.float32
    mod = model.get_submodule(MOD)
    assert mod.weight.dtype == mod.bias.dtype == dtype
    assert torch.equal(mod.weight, tensors[mod_key + ".weight"])
    assert torch.equal(mod.bias, tensors[mod_key + ".bias"])


@pytest.mark.parametrize("native", [False, True])
@pytest.mark.parametrize("group", [16, 64, 256])
def test_community_quantized_modulation_loads_and_runs_existing_float_math(tmp_path, native, group):
    from kandinsky.core.components.dit import Modulation

    model = small_model()
    model.visual_transformer_blocks[0].va_modulation = Modulation(group, 16, 2)
    tensors = artifact(model, native=native)
    name = NATIVE_MOD if native else MOD
    tensors[name + ".comfy_quant"] = torch.tensor(list(json.dumps({
        "format": "int8_tensorwise", "convrot": True, "convrot_groupsize": group,
    }).encode()), dtype=torch.uint8)
    quantized = torch.arange(-8, 8, dtype=torch.int8).repeat(32, group // 16)
    scales = torch.linspace(0.001, 0.003, 32).reshape(32, 1)
    tensors[name + ".weight"] = quantized
    tensors[name + ".weight_scale"] = scales
    path = tmp_path / "community.safetensors"
    save_file(tensors, path)
    before = path.read_bytes()
    loader().load_int8_checkpoint(model, path)
    modulation = model.get_submodule(MOD).weight
    # Independent regular rotation: literal H4, then normalized Kronecker powers.
    h4 = torch.tensor([[1, 1, 1, -1], [1, 1, -1, 1], [1, -1, 1, 1], [-1, 1, 1, 1]], dtype=torch.float32)
    rotation = h4
    while rotation.shape[0] < group:
        rotation = torch.kron(rotation, h4)
    expected_weight = (quantized.float() * scales) @ (rotation / group**0.5).T
    torch.testing.assert_close(modulation, expected_weight)
    x = torch.linspace(-1, 1, 3 * group).reshape(3, group).to(torch.bfloat16)
    expected = torch.nn.functional.linear(
        torch.nn.functional.silu(x.float()), expected_weight, tensors[name + ".bias"].float(),
    ).to(x.dtype)
    actual = model.visual_transformer_blocks[0].va_modulation(x)
    torch.testing.assert_close(actual, expected)
    assert modulation.dtype == torch.float32
    assert type(model.get_submodule(QUERY)).__name__ == "Int8ConvRotLinear"
    assert path.read_bytes() == before


@pytest.mark.parametrize("scale", [torch.tensor(float('nan')), torch.tensor(-1.0), torch.ones(17)])
def test_malformed_scale_is_rejected_before_module_replacement(tmp_path, scale):
    model = small_model()
    tensors = artifact(model)
    tensors[QUERY + ".weight_scale"] = scale
    path = tmp_path / "invalid.safetensors"
    save_file(tensors, path)
    with pytest.raises(ValueError, match="scale"):
        loader().load_int8_checkpoint(model, path)
    assert type(model.get_submodule(QUERY)) is torch.nn.Linear


def test_duplicate_native_and_diffusers_keys_are_rejected(tmp_path):
    model = small_model()
    tensors = artifact(model)
    tensors[NATIVE_QUERY + ".weight"] = tensors[QUERY + ".weight"].clone()
    path = tmp_path / "duplicate.safetensors"
    save_file(tensors, path)
    with pytest.raises(ValueError, match="conflict|duplicate"):
        loader().load_int8_checkpoint(model, path)


def test_missing_weight_is_not_silently_accepted(tmp_path):
    model = small_model()
    tensors = artifact(model)
    del tensors[MOD + ".bias"]
    path = tmp_path / "partial.safetensors"
    save_file(tensors, path)
    with pytest.raises(ValueError, match="missing|Missing"):
        loader().load_int8_checkpoint(model, path)


@pytest.mark.parametrize("field,value", [("format", "nvfp4"), ("convrot", False), ("convrot_groupsize", 32)])
def test_unsupported_quantization_metadata_is_rejected(tmp_path, field, value):
    model = small_model()
    tensors = artifact(model)
    marker = {"format": "int8_tensorwise", "convrot": True, "convrot_groupsize": 64, field: value}
    tensors[QUERY + ".comfy_quant"] = torch.tensor(list(json.dumps(marker).encode()), dtype=torch.uint8)
    path = tmp_path / "unsupported.safetensors"
    save_file(tensors, path)
    with pytest.raises(ValueError):
        loader().load_int8_checkpoint(model, path)


def test_scalar_scale_is_broadcast_without_losing_fp32(tmp_path):
    model = small_model()
    tensors = artifact(model)
    tensors[QUERY + ".weight_scale"] = torch.tensor(0.0034567)
    path = tmp_path / "scalar.safetensors"
    save_file(tensors, path)
    loader().load_int8_checkpoint(model, path)
    assert torch.equal(model.get_submodule(QUERY).weight_scale, torch.full((32, 1), 0.0034567))
