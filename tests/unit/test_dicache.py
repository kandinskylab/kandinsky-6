"""Behavior checks for DiCache's approximation and generation boundaries."""
import torch
import pytest

from kandinsky.runtime.cache import CacheDiT, DiCacheConfig
from kandinsky.runtime.cache.dicache import DiCacheState


def inputs(v=10.0, a=10.0):
    return torch.full((1, 3, 4), v), torch.full((1, 2, 4), a)


def runner(probe, deep, calls):
    def run(x, start, stop):
        calls.append((start, stop))
        for i in range(start, stop):
            delta = probe if i == 0 else deep
            x = tuple(t + delta for t in x)
        return x
    return run


def state(thresh=100.0, no_cfg=True, **params):
    return DiCacheState(DiCacheConfig(thresh=thresh, retention_ratio=0, **params), 5, no_cfg, 3)


def test_zero_threshold_runs_every_block_and_matches_exact_output():
    cache = state(thresh=0)
    for p in (1., 2., 3., 4., 5.):
        calls = []
        out = cache.run(inputs(), runner(p, p * 10, calls))
        assert torch.equal(out[0], torch.full((1, 3, 4), 10 + p * 21))
        assert calls == [(0, 1), (1, 3)]
    assert cache.stats['skipped_forwards'] == 0


def test_two_full_histories_align_deep_residual_to_current_probe():
    cache = state()
    for p in (1., 2.):
        cache.run(inputs(), runner(p, p * 10, []))
    calls = []
    out = cache.run(inputs(), runner(2.5, 999, calls))
    # Residuals 21 and 42; gamma=(2.5-1)/(2-1)=1.5 => 52.5.
    assert torch.equal(out[0], torch.full((1, 3, 4), 62.5))
    assert torch.equal(out[1], torch.full((1, 2, 4), 62.5))
    assert calls == [(0, 1)]
    assert cache.stats['skipped_forwards'] == 1


def test_cfg_branches_keep_separate_residual_histories():
    cache = state(no_cfg=False)
    for p in (1., 10., 2., 20., 2.5, 25.):
        out = cache.run(inputs(), runner(p, p * 10, []))
    assert torch.equal(out[0], torch.full((1, 3, 4), 535.))
    assert cache.stats['skipped_forwards'] == 2


def test_constant_probe_has_finite_cached_output():
    cache = state()
    for _ in range(3):
        out = cache.run(inputs(), runner(1., 2., []))
    assert torch.isfinite(out[0]).all()
    assert torch.equal(out[0], torch.full((1, 3, 4), 15.))


def test_audio_drift_forces_full_computation_even_with_constant_video():
    cache = state(thresh=.1)
    for _ in range(2):
        cache.run(inputs(), runner(1., 2., []))
    calls = []
    cache.run(inputs(a=100.), runner(1., 2., calls))
    assert calls == [(0, 1), (1, 3)]


def test_reset_drops_histories_and_final_step_is_always_full():
    cache = state()
    for _ in range(5):
        calls = []
        cache.run(inputs(), runner(1., 2., calls))
    assert calls == [(0, 1), (1, 3)]
    assert all(s['previous'] is None and s['probes'] == [] and s['residuals'] == []
               for s in cache.branches)
    assert cache.stats['total_forwards'] == 5
    cache.reset()
    calls = []
    out = cache.run(inputs(), runner(2., 3., calls))
    assert calls == [(0, 1), (1, 3)]
    assert torch.equal(out[0], torch.full((1, 3, 4), 18.))


@pytest.mark.parametrize('params', [{'thresh': -1}, {'probe_depth': 0}, {'retention_ratio': 1.1}])
def test_invalid_config_is_rejected(params):
    with pytest.raises(ValueError):
        DiCacheConfig(**params)


def test_probe_cannot_consume_entire_transformer():
    with pytest.raises(ValueError, match='probe_depth'):
        DiCacheState(DiCacheConfig(probe_depth=3), 5, True, 3)


def small_dit():
    from kandinsky.core.components.dit import DiffusionTransformer3D
    return DiffusionTransformer3D(
        in_visual_dim=2, out_visual_dim=2, in_text_dim=8, in_text_dim2=4,
        time_dim=16, model_dim=32, ff_dim=64, num_text_blocks=1,
        num_visual_blocks=3, axes_dims=(4, 6, 6), visual_cond=False,
        is_multimodal=True, in_audio_dim=2, attention_engine='sdpa').eval()


@torch.inference_mode()
def test_real_transformer_zero_threshold_is_bitwise_equal_with_cfg():
    from kandinsky.core.algo.prepare_ropes import compute_rope1d, compute_visual_rope
    torch.manual_seed(7)
    dit = small_dit()
    cache = CacheDiT(dit)
    cache.set_cache('dicache', num_steps=4, thresh=0, retention_ratio=0)
    kwargs = dict(
        x_video=torch.randn(1, 2, 4, 4, 2), x_audio=torch.randn(1, 3, 2),
        text_embed=torch.randn(1, 3, 8), pooled_text_embed=torch.randn(1, 4),
        time=torch.tensor([.5]),
        visual_rope=compute_visual_rope(dit.visual_rope, (2, 2, 2), (1., 2., 2.)),
        audio_rope=compute_rope1d(dit.audio_rope, 3),
        text_rope=[compute_rope1d(dit.video_text_rope, 3), compute_rope1d(dit.audio_text_rope, 3)])
    reference = dit(**kwargs)
    for _ in range(8):
        actual = cache(**kwargs)
        assert all(torch.equal(a, b) for a, b in zip(actual, reference))
    assert cache.last_generation_stats['computed_forwards'] == 8
    cache.set_cache('none')
    assert all(torch.equal(a, b) for a, b in zip(cache(**kwargs), reference))


def test_pipeline_can_select_dicache_from_config_without_loading_weights():
    from types import SimpleNamespace
    from kandinsky.pipeline.config import load_config
    from kandinsky.pipeline.pipeline import Kandinsky6Pipeline
    from kandinsky.pipeline.reconfigure import _apply_cache
    cfg = load_config('kandinsky/configs/devices/h100-dicache.yaml')
    pipe = SimpleNamespace(dit=CacheDiT(small_dit()), num_steps=50, guidance_weight=5., cache_conf=cfg.cache)
    pipe.set_cache = lambda mode, **kwargs: Kandinsky6Pipeline.set_cache(pipe, mode, **kwargs)
    _apply_cache(pipe, cfg.cache, 'dicache', force=True)
    assert pipe.dit.mode == 'dicache'
    assert pipe.dit._di.num_steps == 50
    assert pipe.dit._di.config.thresh == .1


@torch.inference_mode()
def test_pipeline_generations_with_changed_steps_and_cfg_release_histories():
    """Exercise real sampling/cache orchestration; replace only pretrained codecs/text."""
    from types import SimpleNamespace
    import numpy as np
    from kandinsky.pipeline.pipeline import Kandinsky6Pipeline

    class Text:
        def encode(self, captions):
            n = len(captions)
            return ({'text_embeds': torch.ones(n, 3, 8), 'pooled_embed': torch.ones(n, 4)},
                    torch.arange(n + 1, dtype=torch.int32) * 3, None)

    class VideoVAE(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.zeros(1))
            self.config = SimpleNamespace(scaling_factor=1.)

        def decode(self, x):
            return SimpleNamespace(sample=x[:, :1].expand(-1, 3, -1, -1, -1))

    class AudioVAE:
        downsample_factor = 1024

        def wrapped_decode(self, x):
            return x[:, :1]

    pipe = Kandinsky6Pipeline(
        CacheDiT(small_dit().to(torch.bfloat16)), Text(), VideoVAE(), torch.device('cpu'),
        audio_vae=AudioVAE(), vocoder=lambda mel: mel[:, 0],
        num_steps=5, guidance_weight=5., height=16, width=16, latent_frames=1)
    pipe.set_cache('dicache', thresh=0)
    for steps, guidance, forwards in [(3, 1., 3), (4, 5., 8), (4, 5., 8)]:
        cached = pipe('a moving subject', seed=7, num_steps=steps, guidance_weight=guidance)
        assert pipe.dit.last_generation_stats['total_forwards'] == forwards
        assert all(s['previous'] is None and not s['residuals'] for s in pipe.dit._di.branches)
    pipe.set_cache(None)
    uncached = pipe('a moving subject', seed=7, num_steps=4, guidance_weight=5.)
    assert torch.equal(cached.frames, uncached.frames)
    assert np.array_equal(cached.audio[0], uncached.audio[0])


def test_shape_invalidation_preserves_schedule_and_forces_full_refresh():
    cache = CacheDiT(small_dit())
    cache.set_cache('dicache', num_steps=5, no_cfg=True, retention_ratio=0, thresh=100)
    for _ in range(3):
        cache._di.run(inputs(), runner(1., 2., []))
    cache.invalidate_shape_state()
    calls = []
    cache._di.run(inputs(), runner(1., 2., calls))
    assert calls == [(0, 1), (1, 3)]
    assert cache.last_generation_stats['total_forwards'] == 4


def test_speed_with_dicache_is_rejected_before_sampling():
    from types import SimpleNamespace
    from kandinsky.runtime.speed import reject_incompatible_speed
    cfg = SimpleNamespace(speed=SimpleNamespace(enabled=True), piflow=SimpleNamespace(enabled=False))
    with pytest.raises(ValueError, match='DiCache'):
        reject_incompatible_speed(cfg, 'dicache')
