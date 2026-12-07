import pytest
import torch

from test_dicache import small_dit
from kandinsky.runtime.cache import CacheDiT
from kandinsky.core.algo.denoise_speed import denoise_speed
from kandinsky.core.algo.speed_schedule import SpeedStage
from kandinsky.core.algo.prepare_ropes import compute_rope1d, compute_visual_rope
from kandinsky.core.types import LatentBundle


@pytest.mark.parametrize('guidance', [1., 5.])
@pytest.mark.parametrize('substeps', [1, 3])
@pytest.mark.parametrize('threshold', [0., 100.])
@torch.inference_mode()
def test_speed_dicache_preserves_schedule_and_zero_threshold_parity(guidance, substeps, threshold):
    torch.manual_seed(7)
    dit = small_dit()
    cache = CacheDiT(dit)
    cache.set_cache('dicache', num_steps=10, no_cfg=guidance == 1., thresh=threshold, retention_ratio=0)
    video, audio = torch.randn(1, 2, 8, 8, 2), torch.randn(1, 3, 2)
    texts = {'text_embeds': torch.randn(1, 3, 8), 'pooled_embed': torch.randn(1, 4)}
    nulls = {'text_embeds': torch.zeros(1, 3, 8), 'pooled_embed': torch.zeros(1, 4)}
    kwargs = dict(
        stages=[SpeedStage(0,3,1.,(8,8)),SpeedStage(3,6,.5,(4,4)),SpeedStage(6,10,1.,(8,8))],
        timesteps=torch.linspace(1., 0., 11), text_embeds=texts, null_text_embeds=nulls,
        build_visual_rope=lambda h,w: compute_visual_rope(dit.visual_rope,(2,h,w),(1.,2.,2.)),
        audio_rope=compute_rope1d(dit.audio_rope,3),
        text_rope=[compute_rope1d(dit.video_text_rope,3),compute_rope1d(dit.audio_text_rope,3)],
        null_text_rope=[compute_rope1d(dit.video_text_rope,3),compute_rope1d(dit.audio_text_rope,3)],
        guidance_weight=guidance, patch_size=dit.patch_size, seed=42,
        audio_alignment='euler',audio_alignment_substeps=substeps)
    def bundle():
        return LatentBundle(video.clone(),audio.clone(),torch.tensor([0,2],dtype=torch.int32),torch.tensor([0,3],dtype=torch.int32))
    reference = denoise_speed(bundle(), dit, **kwargs)
    actual = denoise_speed(bundle(), cache, **kwargs)
    branches = 1 if guidance == 1. else 2
    stats=cache.last_generation_stats
    assert stats['total_forwards']==10*branches
    assert stats['alignment_forwards']==2*substeps*branches
    assert all(d['full'] for d in stats['decisions'] if d['step'] in [0,1,3,4,6,7,9])
    assert all(s['previous'] is None and not s['residuals'] for s in cache._di.branches)
    assert torch.isfinite(actual.video).all() and torch.isfinite(actual.audio).all()
    if threshold == 0:
        assert torch.equal(actual.video,reference.video)
        assert torch.equal(actual.audio,reference.audio)
    else:
        assert stats['skipped_forwards']>0


def test_cache_suspension_restores_after_exception():
    cache=CacheDiT(small_dit())
    with pytest.raises(RuntimeError,match='test error'):
        with cache.suspend_cache():
            raise RuntimeError('test error')
    assert cache._cache_suspension_depth==0
