"""Attention kernels. Each backend lives in its own module; this package binds one onto a DiT."""

from __future__ import annotations

from typing import Literal

from torch import nn
from pydantic import Field

from ..base import ConfigModel
from .attention_engine import SelfAttentionEngine, resolve_attention_engine
from .flash_attention_3 import flash_attention_3
from .policy import AttentionStepState, attention_step_callback, set_attention_step

AttentionEngineName = Literal[
    "flash_attention_3",
    "flash_attention_2",
    "sage",
    "kitchen_int8",
    "sdpa",
    "auto",
]


class AttentionConfig(ConfigModel):
    """Self-attention kernel for the DiT.

    The default asks for FlashAttention 3. ``resolve_attention_engine`` falls
    back to ``auto`` when that package is not installed.
    """

    engine: AttentionEngineName = "flash_attention_3"
    exact_initial_steps: int = Field(default=0, ge=0)
    exact_boundary_blocks: int = Field(default=0, ge=0)
    exact_engine: Literal["sdpa", "flash_attention_3"] = "sdpa"


def bind_attention(requested: str) -> str:
    """Resolve a config or CLI engine name to one that can be constructed."""
    return resolve_attention_engine(requested)


def rebind_attention(
    module: nn.Module, engine: str, *, exact_initial_steps: int = 0, exact_boundary_blocks: int = 0,
    exact_engine: str = "sdpa",
) -> None:
    """Bind kernels and optional unquantized guards for Kitchen INT8 only.

    Boundary blocks are counted within visual_transformer_blocks (the fused
    video/audio blocks for multimodal K6). Every attention slot in a protected
    block uses the exact engine; masked text falls back to SDPA. Text-only
    blocks also honor the initial-step guard.
    """
    if exact_initial_steps < 0 or exact_boundary_blocks < 0:
        raise ValueError("Exact attention limits must be non-negative")
    if exact_engine not in ("sdpa", "flash_attention_3"):
        raise ValueError(f"Unsupported exact attention engine: {exact_engine!r}")
    if (engine == "kitchen_int8" and (exact_initial_steps or exact_boundary_blocks)
            and exact_engine == "flash_attention_3" and flash_attention_3 is None):
        raise RuntimeError("Exact attention guards require FlashAttention 3, but it is not installed")
    state = AttentionStepState(exact_initial_steps, exact_engine) if engine == "kitchen_int8" and exact_initial_steps else None
    module._attention_step_state = state

    def bind_slots(root, selected_engine, selected_state):
        for child in root.modules():
            if isinstance(getattr(child, "attn", None), SelfAttentionEngine):
                effective = "sdpa" if getattr(child, "force_sdpa", False) and selected_engine != "kitchen_int8" else selected_engine
                child.attn = SelfAttentionEngine(effective, step_state=selected_state)

    bind_slots(module, engine, state)
    blocks = getattr(module, "visual_transformer_blocks", ())
    if engine == "kitchen_int8" and exact_boundary_blocks:
        for index, block in enumerate(blocks):
            if index < exact_boundary_blocks or index >= len(blocks) - exact_boundary_blocks:
                bind_slots(block, exact_engine, None)


__all__ = (
    "AttentionConfig",
    "AttentionEngineName",
    "SelfAttentionEngine",
    "bind_attention",
    "attention_step_callback",
    "rebind_attention",
    "resolve_attention_engine",
    "set_attention_step",
)
