"""DiCache shallow probes and dynamic residual trajectory alignment.

Adapted from https://github.com/Bujiazi/DiCache, WAN2.1/run_wan_dicache.py
(reference revision fdbe20b669c9174bbed5ec994de073fd881c8010).
For joint video/audio inference, both modalities must satisfy the error budget.
Each CFG branch has independent histories; denominators are protected, history
is bounded to two full evaluations, and the final denoising step is computed.
"""
from __future__ import annotations

import math

import torch
from pydantic import Field

from ..base import ConfigModel


class DiCacheConfig(ConfigModel):
    thresh: float = Field(default=0.1, ge=0, allow_inf_nan=False)
    probe_depth: int = Field(default=1, ge=1)
    retention_ratio: float = Field(default=0.2, ge=0, le=1, allow_inf_nan=False)


def _l1(x):
    return x.abs().mean(dtype=torch.float32)


class DiCacheState:
    """Per-generation probe state; ``run_blocks(x, start, stop)`` is exclusive."""

    def __init__(self, config: DiCacheConfig, num_steps: int, no_cfg: bool, num_blocks: int):
        if num_steps < 1:
            raise ValueError('num_steps must be positive')
        if config.probe_depth >= num_blocks:
            raise ValueError('probe_depth must be smaller than the number of transformer blocks')
        self.config = config
        self.num_steps = num_steps
        self.no_cfg = no_cfg
        self.num_blocks = num_blocks
        self.reset()

    def reset(self):
        self.count = 0
        self.branches = [dict(previous=None, error=0., probes=[], residuals=[]) for _ in range(2)]
        self.stats = dict(computed_forwards=0, skipped_forwards=0, total_forwards=0,
                          block_evaluations=0, alignment_forwards=0, decisions=[])

    def run(self, inputs, run_blocks):
        branches = 1 if self.no_cfg else 2
        if self.count == self.num_steps * branches:
            self.reset()
        step, branch = divmod(self.count, branches)
        st = self.branches[branch]
        cfg = self.config
        probe = run_blocks(inputs, 0, cfg.probe_depth)
        self.stats['block_evaluations'] += cfg.probe_depth
        warmup = max(2, math.ceil(self.num_steps * cfg.retention_ratio))
        full = step < warmup or step == self.num_steps - 1 or st['previous'] is None or len(st['residuals']) < 2
        if not full:
            # A large video tensor must not hide changes in the shorter audio stream.
            changes = torch.stack([_l1(x - y) / _l1(y).clamp_min(1e-8)
                                   for x, y in zip(probe, st['previous'], strict=True)])
            drift = float(changes.max())
            st['error'] += drift
            full = not math.isfinite(st['error']) or st['error'] >= cfg.thresh
        probe_residual = tuple(x - y for x, y in zip(probe, inputs, strict=True))
        if full:
            result = run_blocks(probe, cfg.probe_depth, self.num_blocks)
            residual = tuple(x - y for x, y in zip(result, inputs, strict=True))
            st['probes'] = (st['probes'] + [probe_residual])[-2:]
            st['residuals'] = (st['residuals'] + [residual])[-2:]
            st['error'] = 0.
            self.stats['computed_forwards'] += 1
            self.stats['block_evaluations'] += self.num_blocks - cfg.probe_depth
        else:
            result = []
            for i, x in enumerate(inputs):
                if len(st['residuals']) == 1:
                    residual = st['residuals'][-1][i]
                else:
                    p0, p1 = (p[i] for p in st['probes'])
                    r0, r1 = (r[i] for r in st['residuals'])
                    gamma = (_l1(probe_residual[i] - p0) / _l1(p1 - p0).clamp_min(1e-8)).clamp(1, 2)
                    residual = r0 + gamma.to(x.dtype) * (r1 - r0)
                result.append(x + residual)
            result = tuple(result)
            self.stats['skipped_forwards'] += 1
        st['previous'] = probe
        self.count += 1
        self.stats['total_forwards'] += 1
        self.stats['decisions'].append(dict(step=step, branch=branch, full=full))
        if self.count == self.num_steps * branches:
            # Release multi-GiB histories before VAE decoding; keep the report.
            for history in self.branches:
                history.update(previous=None, error=0., probes=[], residuals=[])
        return result


class DiCache:
    """Transformer adapter used by CacheDiT; bare DiT.forward stays untouched."""

    def _dicache_forward(self, x_video, x_audio, text_embed, pooled_text_embed,
                         time, visual_rope, audio_rope, text_rope,
                         attention_mask=None, visual_token_type_ids=None):
        if x_video is None or x_audio is None:
            raise ValueError('DiCache requires joint video and audio inputs')
        dit = self.module
        mask = dit._normalize_attn_mask(attention_mask)
        tv, ta = text_embed if isinstance(text_embed, list) else (text_embed, text_embed)
        pv, pa = pooled_text_embed if isinstance(pooled_text_embed, list) else (pooled_text_embed, pooled_text_embed)
        rv, ra = text_rope if isinstance(text_rope, list) else (text_rope, text_rope)
        sv, sa = time if isinstance(time, list) else (time, time)
        video_te, video_tm = dit._encode_text('video', tv, pv, sv, rv, mask)
        audio_te, audio_tm = dit._encode_text('audio', ta, pa, sa, ra, mask)
        vis, shape, vr = dit._embed_visual(x_video, visual_rope, visual_token_type_ids=visual_token_type_ids)
        aud, ar = dit._embed_audio(x_audio, audio_rope)

        def run_blocks(x, start, stop):
            for i in range(start, stop):
                x = dit.visual_transformer_blocks[i](
                    *x, video_te, audio_te, (video_tm, audio_tm), vr, ar, mask)
            return x

        vis, aud = self._di.run((vis, aud), run_blocks)
        return dit._project_fused(vis, aud, shape, video_tm, audio_tm)
