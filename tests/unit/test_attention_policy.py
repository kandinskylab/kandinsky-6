"""Initial sampler steps and boundary blocks must never reach INT8 attention."""
from functools import partial

import pytest
import torch
from pydantic import ValidationError

from kandinsky.core.algo.denoise_loop import denoise_loop
from kandinsky.core.algo.piflow_sampler import piflow_denoise_loop
from kandinsky.core.components.dit import MultiheadSelfAttentionEnc
from kandinsky.core.types import LatentBundle
from kandinsky.runtime import kernels
from kandinsky.runtime.kernels.kitchen_int8 import kitchen_int8
from kandinsky.runtime.kernels.sdpa import sdpa
from kandinsky.runtime.kernels.flash_attention_3 import flash_attention_3


def model():
    module = torch.nn.Module()
    module.text = MultiheadSelfAttentionEnc(64, 64, engine="kitchen_int8", text_token_padding=True)
    module.visual_transformer_blocks = torch.nn.ModuleList([
        MultiheadSelfAttentionEnc(64, 64, engine="kitchen_int8", text_token_padding=True)
        for _ in range(60)
    ])
    return module


def test_first_and_last_six_blocks_use_exact_attention():
    module = model()
    kernels.rebind_attention(module, "kitchen_int8", exact_boundary_blocks=6)
    for index in [0, 5, 54, 59]:
        assert module.visual_transformer_blocks[index].attn.get_attention() is sdpa
    for index in [6, 30, 53]:
        assert module.visual_transformer_blocks[index].attn.get_attention() is kitchen_int8


def test_initial_step_is_exact_for_masked_and_unmasked_slots_and_resets():
    module = model()
    kernels.rebind_attention(module, "kitchen_int8", exact_initial_steps=1, exact_boundary_blocks=6)
    advance = getattr(kernels, "set_attention_step", None)
    assert advance is not None, "Sampler attention step policy is missing"
    mask = torch.ones(1, 1, 1, 3, dtype=torch.bool)
    for step, expected in [(0, sdpa), (1, kitchen_int8), (49, kitchen_int8), (0, sdpa)]:
        advance(module, step)
        assert module.text.attn.get_attention(mask) is expected
        assert module.visual_transformer_blocks[6].attn.get_attention() is expected
        assert module.visual_transformer_blocks[0].attn.get_attention() is sdpa
    # Execute the selected exact kernel, not a stand-in, on the protected step.
    q = torch.randn(1, 3, 1, 64)
    actual = module.text.attn.get_attention(mask)(q, q, q, attn_mask=mask)
    assert torch.isfinite(actual).all() and actual.shape == q.shape


def test_rebinding_restores_normal_attention_when_policy_is_disabled():
    module = model()
    kernels.rebind_attention(module, "kitchen_int8", exact_initial_steps=1, exact_boundary_blocks=6)
    kernels.rebind_attention(module, "kitchen_int8")
    assert all(block.attn.get_attention() is kitchen_int8 for block in module.visual_transformer_blocks)


def test_euler_step_callback_covers_both_cfg_branches_and_repeated_generations():
    advance = getattr(kernels, "set_attention_step", None)
    assert advance is not None, "Sampler attention step policy is missing"

    class Probe(torch.nn.Module):
        is_multimodal = False
        visual_cond = False

        def __init__(self):
            super().__init__()
            self.slot = MultiheadSelfAttentionEnc(64, 64, engine="kitchen_int8")
            self.seen = []

        def forward(self, x_video, **kwargs):
            self.seen.append(self.slot.attn.get_attention())
            return torch.zeros_like(x_video)

    module = Probe()
    kernels.rebind_attention(module, "kitchen_int8", exact_initial_steps=1)
    for _ in range(2):
        denoise_loop(
            bundle=LatentBundle(video=torch.zeros(1, 1, 1, 1, 2), audio=None,
                                video_cu_seqlens=torch.tensor([0, 1]), audio_cu_seqlens=None),
            dit=module,
            text_embeds={"text_embeds": torch.zeros(1, 1, 2), "pooled_embed": torch.zeros(1, 2)},
            null_text_embeds={"text_embeds": torch.zeros(1, 1, 2), "pooled_embed": torch.zeros(1, 2)},
            visual_rope=None, audio_rope=None, text_rope=None, null_text_rope=None,
            num_steps=3, guidance_weight=5, scheduler_scale=5,
            on_step_start=partial(advance, module),
        )
    assert module.seen == [sdpa, sdpa, kitchen_int8, kitchen_int8, kitchen_int8, kitchen_int8] * 2


def test_policy_config_rejects_negative_limits_and_roundtrips():
    config = kernels.AttentionConfig(engine="kitchen_int8", exact_initial_steps=1, exact_boundary_blocks=6)
    assert config.model_dump()["exact_initial_steps"] == 1
    for field in ["exact_initial_steps", "exact_boundary_blocks"]:
        with pytest.raises(ValidationError):
            kernels.AttentionConfig(**{field: -1})


@pytest.mark.skipif(flash_attention_3 is None, reason="FA3 package not installed")
def test_fa3_guard_preserves_masked_text_sdpa_and_boundary_protection():
    module = model()
    for block in module.visual_transformer_blocks:
        block.unmasked = MultiheadSelfAttentionEnc(64, 64, engine="kitchen_int8")
    kernels.rebind_attention(module, "kitchen_int8", exact_initial_steps=1,
                             exact_boundary_blocks=6, exact_engine="flash_attention_3")
    mask = torch.ones(1, 1, 1, 3, dtype=torch.bool)
    kernels.set_attention_step(module, 0)
    assert module.text.attn.get_attention() is flash_attention_3
    assert module.text.attn.get_attention(mask) is sdpa
    assert module.visual_transformer_blocks[6].unmasked.attn.get_attention() is flash_attention_3
    kernels.set_attention_step(module, 1)
    assert module.text.attn.get_attention(mask) is kitchen_int8
    # These fixture blocks are padded text slots, so boundaries stay on SDPA.
    assert module.visual_transformer_blocks[0].attn.get_attention(mask) is sdpa
    assert module.visual_transformer_blocks[6].attn.get_attention(mask) is kitchen_int8
    for index in [0, 5, 54, 59]:
        assert module.visual_transformer_blocks[index].unmasked.attn.get_attention() is flash_attention_3
    assert module.visual_transformer_blocks[6].unmasked.attn.get_attention() is kitchen_int8


def test_fa3_guard_fails_explicitly_if_package_is_missing(monkeypatch):
    module = model()
    monkeypatch.setattr(kernels, "flash_attention_3", None)
    with pytest.raises(RuntimeError, match="require FlashAttention 3"):
        kernels.rebind_attention(module, "kitchen_int8", exact_boundary_blocks=6,
                                 exact_engine="flash_attention_3")


def test_piflow_step_callback_runs_before_the_prediction():
    class Probe(torch.nn.Module):
        visual_cond = False
        is_multimodal = True

        def __init__(self):
            super().__init__()
            self.slot = MultiheadSelfAttentionEnc(64, 64, engine="kitchen_int8")
            self.seen = []

        def forward(self, x_video, x_audio, **kwargs):
            self.seen.append(self.slot.attn.get_attention())
            return torch.zeros_like(x_video), torch.zeros_like(x_audio)

    module = Probe()
    kernels.rebind_attention(module, "kitchen_int8", exact_initial_steps=1)
    piflow_denoise_loop(
        bundle=LatentBundle(video=torch.zeros(1, 2, 1, 1, 2), audio=torch.zeros(1, 2, 2),
                            video_cu_seqlens=torch.tensor([0, 2]), audio_cu_seqlens=torch.tensor([0, 2])),
        dit=module, text_embeds={"text_embeds": torch.zeros(1, 1, 2), "pooled_embed": torch.zeros(1, 2)},
        visual_rope=None, audio_rope=None, text_rope=None, num_steps=3, scheduler_scale=5,
        num_policy_substeps=2, on_step_start=partial(kernels.set_attention_step, module),
    )
    assert module.seen == [sdpa, kitchen_int8, kitchen_int8]


def test_speed_initial_guard_uses_global_steps_across_stages():
    from kandinsky.core.algo.denoise_speed import denoise_speed
    from kandinsky.core.algo.speed_schedule import SpeedStage

    class Probe(torch.nn.Module):
        visual_cond = False
        is_multimodal = False

        def __init__(self):
            super().__init__()
            self.slot = MultiheadSelfAttentionEnc(64, 64, engine="kitchen_int8")
            self.seen = []

        def forward(self, x_video, **kwargs):
            self.seen.append(self.slot.attn.get_attention())
            return torch.zeros_like(x_video)

    model = Probe()
    kernels.rebind_attention(model, "kitchen_int8", exact_initial_steps=1)
    for _ in range(2):
        denoise_speed(
            bundle=LatentBundle(video=torch.zeros(1, 1, 1, 1, 2), audio=None,
                                video_cu_seqlens=torch.tensor([0, 1]), audio_cu_seqlens=None),
            dit=model,
            stages=[SpeedStage(0, 2, 1., (1, 1)), SpeedStage(2, 4, 1., (1, 1))],
            timesteps=torch.linspace(1, 0, 5),
            text_embeds={"text_embeds": torch.zeros(1, 1, 2), "pooled_embed": torch.zeros(1, 2)},
            null_text_embeds={"text_embeds": torch.zeros(1, 1, 2), "pooled_embed": torch.zeros(1, 2)},
            build_visual_rope=lambda *_: torch.zeros(1, 1, 1), audio_rope=None,
            text_rope=None, null_text_rope=None, guidance_weight=5,
            patch_size=(1, 1, 1), seed=17,
            on_step_start=partial(kernels.set_attention_step, model),
        )
    assert model.seen == ([sdpa, sdpa] + [kitchen_int8] * 6) * 2
