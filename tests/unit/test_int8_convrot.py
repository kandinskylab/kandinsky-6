"""ConvRot is opt-in. The normal presets, sampling and offload settings stay unchanged."""

import json

import pytest
import torch
from safetensors.torch import save_file

from kandinsky.core.components.dit import MultiheadCrossAttention
from kandinsky.pipeline.config import load_config
from kandinsky.pipeline.factory import bind_checkpoint_paths
from kandinsky.runtime.kernels import rebind_attention
from kandinsky.runtime.kernels.kitchen_int8 import kitchen_int8
from kandinsky.runtime.kernels.sdpa import sdpa
from kandinsky.runtime.quantize.checkpoint import load_int8_checkpoint
from kandinsky.runtime.quantize.int8_convrot import Int8ConvRotLinear


@pytest.mark.parametrize("device", ["h100", "rtx-5090"])
@pytest.mark.parametrize("model", ["pro", "pro-distill"])
def test_int8_preset_only_selects_weights_and_attention(device, model, tmp_path, monkeypatch):
    base = load_config([device, model])
    cfg = load_config([device, model, "int8"])
    assert base.quantization.method == "none"
    assert cfg.quantization.method == "int8_convrot"
    assert cfg.attention.engine == "kitchen_int8"
    assert cfg.model_copy(update={"quantization": base.quantization, "attention": base.attention}) == base

    roots = {model: tmp_path / model}
    monkeypatch.setattr("kandinsky.runtime.weights.ensure_int8_checkpoint", roots.__getitem__)
    monkeypatch.setattr("kandinsky.pipeline.factory.ensure_checkpoint", lambda _: pytest.fail("BF16 download"))
    bound = bind_checkpoint_paths(cfg)
    assert bound.paths.dit == str(roots[model] / "transformer/diffusion_pytorch_model.safetensors")
    assert bound.paths.qwen == str(roots[model] / "text_encoder")
    assert bound.paths.vae == str(roots[model] / "vae")
    assert bound.audio_vae.tod_vae_ckpt == str(roots[model] / "audio_vae")
    assert bound.vocoder.ckpt == str(roots[model] / "vocoder")


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_int8_loading_preserves_modulation_and_scale_precision(tmp_path, dtype):
    model = torch.nn.Module()
    model.projection = torch.nn.Linear(64, 32)
    model.modulation = torch.nn.Linear(32, 16, dtype=dtype)
    state = model.state_dict()
    marker = {"format": "int8_tensorwise", "convrot": True, "convrot_groupsize": 64}
    state["projection.comfy_quant"] = torch.tensor(list(json.dumps(marker).encode()), dtype=torch.uint8)
    state["projection.weight"] = torch.full((32, 64), 3, dtype=torch.int8)
    state["projection.weight_scale"] = torch.full((32, 1), 0.0034567)
    path = tmp_path / "model.safetensors"
    save_file(state, path)
    load_int8_checkpoint(model, path)
    assert isinstance(model.projection, Int8ConvRotLinear)
    assert model.projection.weight.dtype == torch.int8
    assert model.modulation.weight.dtype == dtype
    assert torch.equal(model.modulation.weight, state["modulation.weight"])
    model.bfloat16()
    assert model.projection.weight_scale.dtype == torch.float32
    assert torch.equal(model.projection.weight_scale, state["projection.weight_scale"])


def test_padded_attention_rebinds_to_the_selected_kernel():
    layer = MultiheadCrossAttention(64, 64, engine="kitchen_int8", text_token_padding=True)
    mask = torch.ones(1, 1, 1, 3, dtype=torch.bool)
    assert layer.attn.get_attention(mask) is kitchen_int8
    rebind_attention(layer, "sdpa")
    assert layer.attn.get_attention(mask) is sdpa
    rebind_attention(layer, "kitchen_int8")
    assert layer.attn.get_attention(mask) is kitchen_int8


def test_checkpoint_requires_exact_dit_keys(tmp_path):
    model = torch.nn.Module()
    model.visual_transformer_blocks = torch.nn.ModuleList([torch.nn.Linear(64, 32, bias=False)])
    marker = b'{"format":"int8_tensorwise","convrot":true,"convrot_groupsize":64}'
    path = tmp_path / "model.safetensors"
    save_file(
        {
            "visual_blocks.0.weight": torch.ones(32, 64, dtype=torch.int8),
            "visual_blocks.0.weight_scale": torch.ones(32, 1),
            "visual_blocks.0.comfy_quant": torch.tensor(list(marker), dtype=torch.uint8),
        },
        path,
    )
    original = path.read_bytes()
    with pytest.raises(ValueError, match="Checkpoint keys mismatch"):
        load_int8_checkpoint(model, path)
    assert type(model.visual_transformer_blocks[0]) is torch.nn.Linear
    assert path.read_bytes() == original
