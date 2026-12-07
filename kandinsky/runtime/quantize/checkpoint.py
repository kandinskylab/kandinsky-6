"""Strict community INT8 artifact loading into the Python DiT class hierarchy."""

from __future__ import annotations

import json
from pathlib import Path

import torch
from safetensors import safe_open
from torch import nn

from .int8_convrot import Int8ConvRotLinear, is_protected_linear, regular_hadamard

_FLOATS = {"F16", "BF16", "F32"}
_SUFFIXES = (".comfy_quant", ".weight_scale")


def python_key(key: str) -> str:
    """Map community native names to this pipeline's Diffusers-compatible names."""
    if key.startswith("visual_blocks."):
        key = "visual_transformer_blocks." + key.removeprefix("visual_blocks.")
    if key.startswith("audio_outLayer."):
        key = "audio_out_layer." + key.removeprefix("audio_outLayer.")
    for old, new in (
        (".videoT.", ".video_dec_block."),
        (".audioT.", ".audio_dec_block."),
        (".feed_forward.in_layer.", ".feed_forward.net.0.proj."),
        (".feed_forward.out_layer.", ".feed_forward.net.2."),
    ):
        key = key.replace(old, new)
    if key.startswith(("video_text_transformer_blocks.", "audio_text_transformer_blocks.")):
        key = key.replace(".self_attention.", ".attn.")
    if key.startswith(("video_time_embeddings.", "audio_time_embeddings.")):
        key = key.replace(".in_layer.", ".timestep_embedder.linear_1.")
        key = key.replace(".out_layer.", ".timestep_embedder.linear_2.")
    return key


def _marker(checkpoint, key: str) -> dict:
    view = checkpoint.get_slice(key)
    shape = view.get_shape()
    if view.get_dtype() != "U8" or len(shape) != 1 or not 0 < shape[0] <= 4096:
        raise ValueError(f"Invalid INT8 quantization marker: {key}")
    try:
        config = json.loads(bytes(checkpoint.get_tensor(key).tolist()))
    except (ValueError, TypeError, UnicodeError) as error:
        raise ValueError(f"Invalid INT8 quantization marker: {key}") from error
    if not isinstance(config, dict):
        raise ValueError(f"Invalid INT8 quantization marker: {key}")  # noqa: TRY004 - malformed artifact data
    params = config.get("params", {})
    if not isinstance(params, dict):
        raise ValueError(f"Invalid INT8 params: {key}")  # noqa: TRY004 - malformed artifact data
    group = config.get("convrot_groupsize", params.get("convrot_groupsize", 256))
    convrot = config.get("convrot", params.get("convrot", False))
    if config.get("format") != "int8_tensorwise" or convrot is not True:
        raise ValueError(f"Expected int8_tensorwise ConvRot metadata: {key}")
    if type(group) is not int or group not in (16, 64, 256):
        raise ValueError(f"Unsupported ConvRot group: {key}")
    return {"group": group}


def _inspect(checkpoint, dit: nn.Module):
    sources = {}
    for source in checkpoint.keys():  # noqa: SIM118 - safetensors is not a mapping
        key = python_key(source)
        if key in sources:
            raise ValueError(f"Conflicting/duplicate checkpoint keys normalize to {key}")
        sources[key] = source

    markers = {key.removesuffix(".comfy_quant"): value for key, value in sources.items() if key.endswith(".comfy_quant")}
    if not markers:
        raise ValueError("No INT8 ConvRot layers found in checkpoint")
    for name in markers:
        if is_protected_linear(name) and "modulation" not in name:
            raise ValueError(f"Unsupported quantized layer: {name}")

    expected = dit.state_dict()
    payload = {key for key in sources if not key.endswith(_SUFFIXES)}
    missing, unexpected = set(expected) - payload, payload - set(expected)
    if missing or unexpected:
        raise ValueError(f"Checkpoint keys mismatch: missing={sorted(missing)[:5]}, unexpected={sorted(unexpected)[:5]}")
    for key in payload:
        view = checkpoint.get_slice(sources[key])
        if tuple(view.get_shape()) != tuple(expected[key].shape):
            raise ValueError(f"Checkpoint shape mismatch for {key}: {view.get_shape()} != {list(expected[key].shape)}")
        quantized_weight = key.endswith(".weight") and key.removesuffix(".weight") in markers
        invalid_dtype = view.get_dtype() != "I8" if quantized_weight else view.get_dtype() not in _FLOATS
        if invalid_dtype:
            raise ValueError(f"Unexpected storage dtype for {key}: {view.get_dtype()}")

    layers, scales = {}, {}
    for name, source in markers.items():
        module = dit.get_submodule(name)
        if type(module) is not nn.Linear:
            raise ValueError(f"INT8 marker does not target an ordinary Linear: {name}")
        config = _marker(checkpoint, source)
        if module.in_features % config["group"]:
            raise ValueError(f"ConvRot group does not divide input width: {name}")
        scale_key = name + ".weight_scale"
        if scale_key not in sources:
            raise ValueError(f"Missing INT8 weight scale: {name}")
        view = checkpoint.get_slice(sources[scale_key])
        shape = tuple(view.get_shape())
        if view.get_dtype() != "F32" or shape not in ((), (1,), (module.out_features,), (module.out_features, 1)):
            raise ValueError(f"Invalid INT8 scale shape/dtype: {name}")
        scale = checkpoint.get_tensor(sources[scale_key])
        if not torch.isfinite(scale).all() or not (scale > 0).all():
            raise ValueError(f"INT8 scale must be finite and positive: {name}")
        if scale.numel() == 1:
            scale = scale.reshape(1, 1).expand(module.out_features, 1)
        scales[scale_key] = scale.reshape(module.out_features, 1).contiguous()
        layers[name] = config
    extras = {key for key in sources if key.endswith(".weight_scale")} - set(scales)
    if extras:
        raise ValueError(f"INT8 scales without matching markers: {sorted(extras)[:5]}")
    return sources, layers, scales


def _dequantize_modulation(weight, scale, group):
    # Modulation.forward reads weights through F.linear rather than calling the
    # child Linear. Decode community INT8 modulation once, then retain that math.
    result = torch.empty(weight.shape, dtype=torch.float32)
    rotation = regular_hadamard(group, "cpu").T
    for start in range(0, weight.shape[0], 256):
        rows = weight[start:start + 256].float() * scale[start:start + 256]
        result[start:start + 256] = (rows.reshape(rows.shape[0], -1, group) @ rotation).reshape_as(rows)
    return result


def load_int8_checkpoint(dit: nn.Module, path: str | Path) -> None:
    """Validate before replacement, then assign mmapped INT8 weights on CPU.

    Floating modulation dtypes/values are preserved, including BF16 and FP16.
    Already-quantized community modulation is decoded to FP32 once at load.
    """
    with safe_open(path, framework="pt", device="cpu") as checkpoint:
        sources, layers, scales = _inspect(checkpoint, dit)
        state = {}
        for key, source in sources.items():
            if key.endswith(_SUFFIXES):
                continue
            tensor = checkpoint.get_tensor(source)
            name = key.removesuffix(".weight")
            if key.endswith(".weight") and name in layers and "modulation" in name:
                tensor = _dequantize_modulation(tensor, scales[name + ".weight_scale"], layers[name]["group"])
            if tensor.dtype == torch.float32 and "modulation" not in key:
                tensor = tensor.to(torch.bfloat16)
            state[key] = tensor
        state.update({key: scale for key, scale in scales.items() if "modulation" not in key})
    for name, config in layers.items():
        if "modulation" in name:
            continue
        previous = dit.get_submodule(name)
        dit.set_submodule(name, Int8ConvRotLinear(
            previous.in_features, previous.out_features,
            group_size=config["group"], bias=previous.bias is not None, device="meta",
        ))
    dit.load_state_dict(state, strict=True, assign=True)
