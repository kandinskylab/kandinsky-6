"""Pick one installed attention kernel for a DiT attention slot."""

from __future__ import annotations

import logging

from .flash_attention_2 import flash_attention_2
from .flash_attention_3 import flash_attention_3
from .kitchen_int8 import kitchen_int8
from .policy import AttentionStepState
from .sage import sage
from .sdpa import sdpa

logger = logging.getLogger("kandinsky")

# Historic name used by export code that forces the SDPA implementation.
_sdpa = sdpa


def resolve_attention_engine(requested: str) -> str:
    """Resolve a config or CLI name to an engine that can be constructed.

    ``flash_attention_3`` falls back to ``auto`` when FA3 is not installed.
    Other explicit engines stay as requested.
    """
    if requested == "flash_attention_3" and flash_attention_3 is None:
        logger.warning("flash_attention_3 requested but not installed; falling back to auto")
        return "auto"
    return requested


class SelfAttentionEngine:
    """Selects one attention kernel at construction time."""

    _ENGINES = ("flash_attention_3", "flash_attention_2", "sage", "kitchen_int8", "sdpa", "auto")

    def __init__(self, engine: str = "auto", *, step_state: AttentionStepState | None = None):
        assert engine in self._ENGINES, f"Unknown attention engine: {engine!r}"
        engine = resolve_attention_engine(engine)
        self.step_state = step_state
        if engine == "flash_attention_3":
            if flash_attention_3 is None:
                raise RuntimeError("flash_attention_3 requested but not installed.")
            self._fn = flash_attention_3
        elif engine == "flash_attention_2":
            if flash_attention_2 is None:
                raise RuntimeError("flash_attention_2 requested but not installed.")
            self._fn = flash_attention_2
        elif engine == "sage":
            if sage is None:
                raise RuntimeError("sageattention requested but not installed.")
            self._fn = sage
        elif engine == "kitchen_int8":
            self._fn = kitchen_int8
        elif engine == "sdpa":
            self._fn = sdpa
        else:
            self._fn = sdpa
            if sage is not None:
                self._fn = sage
            if flash_attention_2 is not None:
                self._fn = flash_attention_2
            if flash_attention_3 is not None:
                self._fn = flash_attention_3

    def get_attention(self, attn_mask=None):
        if self._fn is kitchen_int8 and self.step_state is not None and self.step_state.force_exact:
            if self.step_state.exact_engine == "flash_attention_3" and attn_mask is None:
                return flash_attention_3
            return sdpa
        if attn_mask is not None and self._fn is not kitchen_int8:
            return sdpa
        return self._fn
