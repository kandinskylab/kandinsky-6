"""DiT cache policy. Each strategy lives in its own module.

Never monkey-patches ``DiffusionTransformer3D.forward``. The bare module stays
exportable and compilable via ``CacheDiT.module``.
"""

from __future__ import annotations

import logging
from contextlib import contextmanager
from collections.abc import Callable, Mapping, Sequence
from typing import Literal

from torch import nn

from ..base import ConfigModel
from .adataylor import AdaTaylorCache, AdaTaylorConfig
from .magcache import MagCache, MagCacheConfig, prepare_mag_ratios, select_mag_ratios
from .navicache import NaviCache, NaviCacheConfig
from .dicache import DiCache, DiCacheConfig, DiCacheState

logger = logging.getLogger(__name__)

CacheMode = Literal["none", "magcache", "navicache", "adataylor", "dicache"]
CacheModeName = CacheMode


class CacheConfig(ConfigModel):
    mode: CacheModeName = "none"
    magcache: MagCacheConfig | None = None
    navicache: NaviCacheConfig | None = None
    dicache: DiCacheConfig | None = None
    adataylor: AdaTaylorConfig | None = None


class CacheDiT(MagCache, NaviCache, AdaTaylorCache, DiCache, nn.Module):
    """Facade around a bare DiT with switchable MagCache / NaviCache / AdaTaylorCache / none."""

    def __init__(self, dit: nn.Module):
        super().__init__()
        self.module = dit
        self._cache_suspension_depth = 0
        self.mode: CacheMode = "none"
        self._mag: dict | None = None
        self._navi: dict | None = None
        self._di: DiCacheState | None = None
        self._ada: dict | None = None

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def set_cache(
        self,
        mode: CacheMode | None,
        *,
        num_steps: int | None = None,
        no_cfg: bool = False,
        # MagCache
        mag_ratios: Sequence[float] | Mapping[str, Sequence[float]] | None = None,
        mode_name: str | None = None,
        thresh: float | None = None,
        K: int | None = None,  # noqa: N803  # MagCache paper hyperparameter name
        retention_ratio: float | None = None,
        # NaviCache
        align_steps: int | None = None,
        process_noise: float | None = None,
        measurement_noise: float | None = None,
        probe_depth: int = 1,
        # AdaTaylorCache
        retain: int | None = None,
        cooldown: int | None = None,
        max_hits: int | None = None,
        extrap: bool | None = None,
    ) -> None:
        if mode is None:
            mode = "none"
        if mode not in ("none", "magcache", "navicache", "adataylor", "dicache"):
            raise ValueError(f"Unknown cache mode: {mode!r}")

        if mode == "none":
            self.mode = "none"
            self._mag = None
            self._navi = None
            self._di = None
            self._ada = None
            return

        if num_steps is None:
            raise ValueError(f"set_cache({mode!r}) requires num_steps")

        if mode == "dicache":
            if not getattr(self.module, "is_multimodal", False):
                raise NotImplementedError('DiCache requires a multimodal video+audio DiT')
            config = DiCacheConfig(thresh=0.1 if thresh is None else thresh,
                                   probe_depth=probe_depth,
                                   retention_ratio=0.2 if retention_ratio is None else retention_ratio)
            state = DiCacheState(config, num_steps, no_cfg, len(self.module.visual_transformer_blocks))
            self._di = state
            self._mag = self._navi = self._ada = None
            self.mode = 'dicache'
            return

        self._di = None

        if mode == "magcache":
            if mag_ratios is None:
                raise ValueError("set_cache('magcache') requires mag_ratios")
            mag_ratios, mode_name = select_mag_ratios(mag_ratios, mode_name)
            self._navi = None
            self._ada = None
            self._mag = {
                "num_steps": num_steps * 2,
                "gen_mode": mode_name,
                "no_cfg": no_cfg,
                "thresh": 0.12 if thresh is None else thresh,
                "K": 2 if K is None else K,
                "retention_ratio": 0.2 if retention_ratio is None else retention_ratio,
                "mag_ratios": prepare_mag_ratios(mag_ratios, num_steps),
            }
            self.mode = "magcache"
            self._reset_mag_state()
            return

        if mode == "adataylor":
            self._mag = None
            self._navi = None
            self._ada = {
                "num_steps": num_steps * 2,
                "no_cfg": no_cfg,
                "thresh": 0.3 if thresh is None else thresh,
                "retain": 15 if retain is None else retain,
                "cooldown": 2 if cooldown is None else cooldown,
                "max_hits": 2 if max_hits is None else max_hits,
                "extrap": True if extrap is None else extrap,
            }
            self.mode = "adataylor"
            self._reset_ada_state()
            return

        # navicache
        if not getattr(self.module, "is_multimodal", False):
            raise NotImplementedError("NaviCache is only implemented for the multimodal (video+audio) T2VA DiT.")
        self._mag = None
        self._ada = None
        self._navi = {
            "num_forwards": num_steps * 2,
            "num_steps": num_steps,
            "no_cfg": no_cfg,
            "thresh": 0.05 if thresh is None else thresh,
            "align_forwards": (10 if align_steps is None else align_steps) * 2,
            "cutoff_forwards": num_steps * 2 - 2,
            "process_noise": 0.05 if process_noise is None else process_noise,
            "measurement_noise": 0.05 if measurement_noise is None else measurement_noise,
        }
        self.mode = "navicache"
        self._reset_navi_state()

    def align_schedule(self, num_steps: int, generation_mode: str, *, apply: Callable[..., None]) -> None:
        """Rebuild MagCache or NaviCache when this call's step count or mode differs.

        ``apply`` is the pipeline ``set_cache``. The doubled MagCache counter stays
        inside this class. ``num_steps`` passed to ``apply`` is the schedule length.
        """
        if self.mode == "magcache" and self._mag is not None:
            steps_changed = self._mag["num_steps"] != num_steps * 2
            mode_changed = self._mag["gen_mode"] is not None and generation_mode != self._mag["gen_mode"]
            if mode_changed:
                logger.warning(
                    "MagCache uses different ratios per mode for this model. Generation mode changed: %s",
                    generation_mode,
                )
            if steps_changed or mode_changed:
                apply(
                    "magcache",
                    num_steps=num_steps,
                    mag_ratios=self._mag["mag_ratios"],
                    mode_name=generation_mode,
                    thresh=self._mag["thresh"],
                    K=self._mag["K"],
                    retention_ratio=self._mag["retention_ratio"],
                )
        elif self.mode == "navicache" and self._navi is not None:
            if self._navi["num_steps"] != num_steps:
                apply(
                    "navicache",
                    num_steps=num_steps,
                    thresh=self._navi["thresh"],
                    align_steps=self._navi["align_forwards"] // 2,
                    process_noise=self._navi["process_noise"],
                    measurement_noise=self._navi["measurement_noise"],
                )
        elif self.mode == "adataylor" and self._ada is not None:
            if self._ada["num_steps"] != num_steps * 2:
                apply(
                    "adataylor",
                    num_steps=num_steps,
                    thresh=self._ada["thresh"],
                    retain=self._ada["retain"],
                    cooldown=self._ada["cooldown"],
                    max_hits=self._ada["max_hits"],
                    extrap=self._ada["extrap"],
                )

    def reset_cache_state(self) -> None:
        if self.mode == "magcache":
            self._reset_mag_state()
        elif self.mode == "navicache":
            self._reset_navi_state()
        elif self.mode == 'dicache':
            self._di.reset()
        elif self.mode == "adataylor":
            self._reset_ada_state()

    def invalidate_shape_state(self) -> None:
        """Drop shape-dependent cached tensors on a mid-sampling grid change.

        Used by SPEED between stages: residuals, last-in/out buffers, and any
        other tensor shaped by the previous grid are reset so the next forward
        recomputes from scratch at the new spatial size. Step counters and
        scalar statistics are preserved to keep accounting coherent across
        stages.
        """
        if self.mode == "magcache":
            self._invalidate_mag_shape_state()
        elif self.mode == "navicache":
            self._invalidate_navi_shape_state()
        elif self.mode == "adataylor":
            self._invalidate_ada_shape_state()

        elif self.mode == "dicache" and self._di is not None:
            for history in self._di.branches:
                history.update(previous=None, error=0., probes=[], residuals=[])

    @property
    def last_generation_stats(self) -> dict | None:
        if self.mode == 'dicache' and self._di is not None:
            return self._di.stats
        if self.mode == "magcache" and self._mag is not None:
            return self._mag.get("last_generation_stats")
        if self.mode == "navicache" and self._navi is not None:
            return self._navi.get("last_generation_stats")
        if self.mode == "adataylor" and self._ada is not None:
            return self._ada.get("last_generation_stats")
        return None

    # ------------------------------------------------------------------
    # Forward dispatch
    # ------------------------------------------------------------------

    @contextmanager
    def suspend_cache(self):
        """Run transition evaluations densely without advancing cache histories."""
        self._cache_suspension_depth += 1
        try:
            yield
        finally:
            self._cache_suspension_depth -= 1

    def forward(self, *args, **kwargs):
        if self._cache_suspension_depth:
            output = self.module(*args, **kwargs)
            if self.mode == "dicache" and self._di is not None:
                self._di.stats["alignment_forwards"] += 1
            return output
        if self.mode == "none":
            return self.module(*args, **kwargs)
        if self.mode == "magcache":
            return self._magcache_forward(*args, **kwargs)
        if self.mode == 'dicache':
            return self._dicache_forward(*args, **kwargs)
        if self.mode == "adataylor":
            return self._adataylor_forward(*args, **kwargs)
        return self._navicache_forward(*args, **kwargs)

    def __getattr__(self, name: str):
        # nn.Module.__getattr__ raises AttributeError for missing attrs;
        # forward attribute lookups to the wrapped DiT (visual_cond, patch_size, …).
        try:
            return super().__getattr__(name)
        except AttributeError:
            module = self._modules.get("module") if "_modules" in self.__dict__ else None
            if module is None:
                raise
            return getattr(module, name)

__all__ = (
    "AdaTaylorConfig",
    "CacheConfig",
    "CacheDiT",
    "CacheMode",
    "CacheModeName",
    "DiCacheConfig",
    "MagCacheConfig",
    "NaviCacheConfig",
    "prepare_mag_ratios",
    "select_mag_ratios",
)
