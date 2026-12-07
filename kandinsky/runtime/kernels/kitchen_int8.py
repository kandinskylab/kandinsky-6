"""Optional Comfy Kitchen INT8 attention in the DiT's NHD layout."""

from __future__ import annotations

from torch import Tensor


def kitchen_int8(q: Tensor, k: Tensor, v: Tensor, attn_mask=None) -> Tensor:
    try:
        import comfy_kitchen
    except ImportError as error:
        raise RuntimeError("Kitchen INT8 attention requires: uv sync --extra int8") from error
    # Use the same public operator as ComfyUI's Kitchen attention backend.
    # It validates CUDA support and masks explicitly; errors are not fallback.
    return comfy_kitchen.int8_attention(
        q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), attn_mask=attn_mask,
    ).transpose(1, 2)
