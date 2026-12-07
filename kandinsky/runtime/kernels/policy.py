"""Sampler-owned state for selective Kitchen INT8 attention.

The sampler advances this state once per diffusion step, before either CFG
branch. Compiled blocks see only a boolean that changes between the initial
exact steps and the remaining steps, never a changing integer timestep.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import partial


@dataclass
class AttentionStepState:
    exact_initial_steps: int
    exact_engine: str = "sdpa"
    force_exact: bool = False


def set_attention_step(module, step_index: int) -> None:
    """Advance the bound policy; step zero also resets it for a new request."""
    if step_index < 0:
        raise ValueError("attention step_index must be non-negative")
    state = getattr(module, "_attention_step_state", None)
    if state is not None:
        state.force_exact = step_index < state.exact_initial_steps


def attention_step_callback(module):
    """Return a device-independent sampler callback only when needed."""
    if getattr(module, "_attention_step_state", None) is None:
        return None
    return partial(set_attention_step, module)
