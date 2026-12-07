"""Plain-buffer INT8 ConvRot Linear backed by optional Kitchen CUDA kernels.

The compute recipe follows Comfy Kitchen's TensorWiseINT8Layout, not ComfyUI
model-management code. Buffers deliberately are not QuantizedTensor subclasses:
the pipeline's bounded block offload can stage them like ordinary tensors.
"""

from __future__ import annotations

from functools import lru_cache

import torch
from torch import Tensor, nn


def is_protected_linear(name: str) -> bool:
    """Keep modulation, timestep, embeddings and final heads floating point."""
    return (
        "modulation" in name
        or "time_embeddings" in name
        or "embeddings" in name
        or name.startswith(("out_layer.", "audio_out_layer.", "audio_outLayer."))
    )


def convrot_group_size(in_features: int) -> int:
    for group in (256, 64, 16):
        if in_features > 0 and in_features % group == 0:
            return group
    raise ValueError(f"INT8 ConvRot input width must be divisible by 16, got {in_features}")


@lru_cache(maxsize=12)
def regular_hadamard(group: int, device: str):
    """Regular normalized rotation shared by artifact conversion and loading."""
    base = torch.ones(4, 4, dtype=torch.float32, device=device)
    base[0, 3] = base[1, 2] = base[2, 1] = base[3, 0] = -1
    result = base
    while result.shape[0] < group:
        result = torch.kron(result, base)
    return result / group**0.5


def kitchen():
    """Import only when explicitly using INT8; BF16 needs no Kitchen install."""
    try:
        import comfy_kitchen
    except ImportError as error:
        raise RuntimeError("INT8 ConvRot requires the optional dependency: uv sync --extra int8") from error
    return comfy_kitchen


def require_int8_runtime(device: str | torch.device) -> None:
    """Validate a public generation/reconfigure request before loading weights."""
    if torch.device(device).type != "cuda":
        raise RuntimeError("INT8 ConvRot generation requires a supported CUDA GPU")
    kitchen().registry.get_implementation("int8_linear", backend="cuda")


@torch.library.custom_op("kandinsky6::int8_convrot_linear", mutates_args=(), device_types="cuda")
def _int8_linear(x: Tensor, weight: Tensor, scale: Tensor, bias: Tensor | None, group: int) -> Tensor:
    ck = kitchen()
    kwargs = {
        "x": x, "weight": weight, "weight_scale": scale, "bias": bias,
        "out_dtype": x.dtype, "convrot": True, "convrot_groupsize": group,
    }
    # Explicit CUDA selection forbids a silent dequantize/eager backend fallback.
    kernel = ck.registry.get_implementation("int8_linear", backend="cuda", kwargs=kwargs)
    return kernel(**kwargs)


@_int8_linear.register_fake
def _fake_int8_linear(x, weight, scale, bias, group):
    return x.new_empty((*x.shape[:-1], weight.shape[0]))


class Int8ConvRotLinear(nn.Module):
    """W8A8 Linear with pre-rotated INT8 weights and FP32 per-output scales."""

    def __init__(self, in_features, out_features, *, group_size, bias, device=None):
        super().__init__()
        if group_size not in (16, 64, 256) or in_features <= 0 or in_features % group_size:
            raise ValueError(f"Invalid ConvRot group {group_size} for width {in_features}")
        if out_features <= 0:
            raise ValueError("out_features must be positive")
        self.in_features = in_features
        self.out_features = out_features
        self.group_size = group_size
        self.register_buffer("weight", torch.empty(out_features, in_features, dtype=torch.int8, device=device))
        self.register_buffer("weight_scale", torch.empty(out_features, 1, dtype=torch.float32, device=device))
        self.register_buffer("bias", torch.empty(out_features, dtype=torch.bfloat16, device=device) if bias else None)

    def _apply(self, fn, recurse=True):
        # Module.to(dtype=...) must not round the FP32 quantization scales.
        scale = self.weight_scale
        super()._apply(fn, recurse=recurse)
        if self.weight_scale.dtype != torch.float32:
            self.weight_scale = scale.to(device=self.weight_scale.device, dtype=torch.float32)
        return self

    def forward(self, x: Tensor) -> Tensor:
        if x.device.type != "cuda":
            raise RuntimeError("INT8 ConvRot generation requires a supported CUDA GPU")
        if x.dtype not in (torch.float16, torch.bfloat16, torch.float32):
            raise ValueError("INT8 ConvRot activations must be floating point")
        if x.shape[-1] != self.in_features:
            raise ValueError(f"Expected input width {self.in_features}, got {x.shape[-1]}")
        return _int8_linear(x, self.weight, self.weight_scale, self.bias, self.group_size)
