"""Locate prepared INT8 transformers independently of the GPU device profile."""

from pathlib import Path

from ..home import weights_dir

_PREPARED_MODELS = ("pro", "pro-distill", "lite", "lite-distill")


def prepared_int8_checkpoint(checkpoint: str) -> Path:
    """Prefer an explicit prepared artifact, otherwise fetch the published bundle."""
    if checkpoint not in _PREPARED_MODELS:
        raise ValueError(
            f"No prepared INT8 preset for {checkpoint!r}; supported: {', '.join(_PREPARED_MODELS)}. "
            "Use an explicit paths.dit with a matching prepared checkpoint."
        )
    path = (
        weights_dir()
        / "int8_convrot"
        / checkpoint
        / "diffusion_pytorch_model.safetensors"
    ).resolve()
    if path.is_file():
        return path
    if checkpoint in ("pro", "pro-distill"):
        from ..weights import ensure_int8_checkpoint

        return ensure_int8_checkpoint(checkpoint).absolute() / "transformer/diffusion_pytorch_model.safetensors"
    raise FileNotFoundError(
        f"Prepared INT8 checkpoint not found: {path}. "
        "Set paths.dit to a matching local converted transformer. See docs/quantization.md."
    )
