"""Internal, bounded-memory preparation of ready-to-use INT8 DiT artifacts.

The per-output-channel regular-Hadamard recipe follows the community ConvRot
exporters. This is preparation tooling, not an inference-time quantization pass.
Modulation and all other unselected tensors are copied without changing dtype.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import struct
import tempfile
import time
from pathlib import Path

import torch
from safetensors import safe_open

from .checkpoint import python_key
from .int8_convrot import convrot_group_size, is_protected_linear, regular_hadamard

_BYTES = {"F32": 4, "F16": 2, "BF16": 2, "I8": 1, "U8": 1}
_RECIPE = "kandinsky6-int8-convrot-source-modulation-v1"


def _selected(name: str, shape: list[int]) -> bool:
    return (
        name.endswith(".weight") and len(shape) == 2
        and not is_protected_linear(name.removesuffix(".weight"))
        and name.startswith(("visual_transformer_blocks.", "video_text_transformer_blocks.", "audio_text_transformer_blocks."))
        and any(part in name for part in (".self_attention.", ".cross_attention.", ".va_cross_attention.", ".av_cross_attention.", ".attn.", ".feed_forward."))
    )


@torch.no_grad()
def _quantize_rows(rows, group, device):
    weight = rows.to(device=device, dtype=torch.float32)
    if not torch.isfinite(weight).all():
        raise ValueError("Cannot quantize non-finite source weights")
    rotated = (weight.reshape(weight.shape[0], -1, group) @ regular_hadamard(group, str(device))).reshape_as(weight)
    if not torch.isfinite(rotated).all():
        raise ValueError("Non-finite rotated weights")
    maximum = rotated.abs().amax(-1, keepdim=True)
    scale = torch.where(maximum > 0, maximum / 127.0, torch.ones_like(maximum))
    if not (scale > 0).all():
        raise ValueError("Weight scale underflow")
    data = (rotated / scale).round().clamp(-127, 127).to(torch.int8)
    return data.cpu(), scale.cpu()


def _bytes(tensor):
    return tensor.contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()


def _plan(checkpoint):
    plan, groups, seen = {}, {}, set()
    for source in checkpoint.keys():  # noqa: SIM118 - safetensors is not a mapping
        name = python_key(source)
        if name in seen:
            raise ValueError(f"Conflicting normalized checkpoint key: {name}")
        seen.add(name)
        if name.endswith((".comfy_quant", ".weight_scale")):
            raise ValueError("Source is already quantized; use the original floating checkpoint")
        view = checkpoint.get_slice(source)
        shape, dtype = list(view.get_shape()), view.get_dtype()
        if dtype not in ("F32", "BF16", "F16"):
            raise ValueError(f"Expected floating source weights: {name}")
        if _selected(name, shape):
            group = convrot_group_size(shape[1])
            groups[name] = group
            plan[name] = {"dtype": "I8", "shape": shape, "source": source}
            stem = name.removesuffix(".weight")
            marker = json.dumps({"format": "int8_tensorwise", "convrot": True, "convrot_groupsize": group}).encode()
            plan[stem + ".weight_scale"] = {"dtype": "F32", "shape": [shape[0], 1]}
            plan[stem + ".comfy_quant"] = {"dtype": "U8", "shape": [len(marker)], "marker": marker}
        else:
            plan[name] = {"dtype": dtype, "shape": shape, "source": source}
    if not groups:
        raise ValueError("No Kandinsky attention/FFN Linear weights selected")
    return plan, groups


def _write_checkpoint(checkpoint, handle, plan, groups, *, row_chunk_size, device):
    schema, offset = {}, 0
    for key, entry in sorted(plan.items()):
        size = math.prod(entry["shape"]) * _BYTES[entry["dtype"]]
        schema[key] = {"dtype": entry["dtype"], "shape": entry["shape"], "data_offsets": [offset, offset + size]}
        offset += size
    metadata = dict(checkpoint.metadata() or {})
    metadata.update({"k6_quantization_recipe": _RECIPE, "modulation_dtype": "source"})
    header = json.dumps({"__metadata__": metadata, **schema}, separators=(",", ":")).encode()
    header += b" " * (-len(header) % 8)
    handle.write(struct.pack("<Q", len(header)))
    handle.write(header)
    data_start = 8 + len(header)
    handle.truncate(data_start + offset)
    protected_hashes = {}
    for key, entry in plan.items():
        if "marker" in entry:
            handle.seek(data_start + schema[key]["data_offsets"][0])
            handle.write(entry["marker"])
        if "source" not in entry:
            continue
        shape = entry["shape"]
        view = checkpoint.get_slice(entry["source"])
        rows = shape[0] if shape else 1
        digest = hashlib.sha256() if "modulation" in key else None
        for start in range(0, rows, row_chunk_size):
            tensor = view[start:min(start + row_chunk_size, rows)] if shape else checkpoint.get_tensor(entry["source"])
            row_elements = math.prod(shape[1:]) if shape else 1
            if key in groups:
                tensor, scales = _quantize_rows(tensor, groups[key], device)
                scale_key = key.removesuffix(".weight") + ".weight_scale"
                handle.seek(data_start + schema[scale_key]["data_offsets"][0] + start * 4)
                handle.write(_bytes(scales))
            data = _bytes(tensor)
            if digest is not None:
                digest.update(data)
            handle.seek(data_start + schema[key]["data_offsets"][0] + start * row_elements * _BYTES[entry["dtype"]])
            handle.write(data)
        if digest is not None:
            protected_hashes[key] = digest.hexdigest()
    handle.flush()
    return schema, protected_hashes


def _verify(path, schema, protected_hashes):
    with safe_open(path, framework="pt", device="cpu") as result:
        if set(result.keys()) != set(schema):
            raise ValueError("Converted artifact keys do not match plan")
        for key, entry in schema.items():
            view = result.get_slice(key)
            if view.get_shape() != entry["shape"] or view.get_dtype() != entry["dtype"]:
                raise ValueError(f"Converted artifact shape/dtype mismatch: {key}")
            if key.endswith(".weight_scale"):
                scales = result.get_tensor(key)
                if not torch.isfinite(scales).all() or not (scales > 0).all():
                    raise ValueError(f"Invalid converted scales: {key}")
            if key in protected_hashes:
                data = _bytes(result.get_tensor(key))
                if hashlib.sha256(data).hexdigest() != protected_hashes[key]:
                    raise ValueError(f"Modulation changed during conversion: {key}")


def convert_int8_checkpoint(source: str | Path, destination: str | Path, *, row_chunk_size: int = 256, device: str = "cpu") -> Path:
    """Prepare an artifact once; never overwrite a source or existing output."""
    source, destination = Path(source).resolve(), Path(destination).absolute()
    if destination.resolve() == source:
        raise ValueError("Source and destination must be different")
    receipt = destination.with_suffix(destination.suffix + ".manifest.json")
    if destination.exists() or destination.is_symlink() or receipt.exists() or receipt.is_symlink():
        raise FileExistsError(destination)
    if type(row_chunk_size) is not int or row_chunk_size < 1:
        raise ValueError("row_chunk_size must be positive")
    destination.parent.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    installed = False
    temporary = None
    temporary_receipt = None
    try:
        with safe_open(source, framework="pt", device="cpu") as checkpoint:
            plan, groups = _plan(checkpoint)
            with tempfile.NamedTemporaryFile(dir=destination.parent, prefix=".int8-", suffix=".tmp", delete=False) as handle:
                temporary = Path(handle.name)
                schema, hashes = _write_checkpoint(checkpoint, handle, plan, groups, row_chunk_size=row_chunk_size, device=device)
        _verify(temporary, schema, hashes)
        manifest = {
            "recipe": _RECIPE, "source": str(source), "source_bytes": source.stat().st_size,
            "output": str(destination), "output_bytes": temporary.stat().st_size,
            "quantized_layers": len(groups), "modulation_sha256": hashes,
            "modulation_dtype": "source", "elapsed_seconds": time.monotonic() - started,
            "references": {"t8": "0209499c3bd350c109238af5be31a8ab8e1eb7ef", "kitchen": "0.2.41"},
        }
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=destination.parent, prefix=".int8-receipt-", suffix=".tmp", delete=False) as handle:
            temporary_receipt = Path(handle.name)
            json.dump(manifest, handle, indent=2)
            handle.write("\n")
        # Each name is installed atomically; a receipt race rolls back our weights.
        os.link(temporary, destination)
        installed = True
        os.link(temporary_receipt, receipt)
    except BaseException:
        if installed and temporary is not None and destination.exists() and os.path.samefile(temporary, destination):
            destination.unlink()
        raise
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
        if temporary_receipt is not None:
            temporary_receipt.unlink(missing_ok=True)
    return destination
