from __future__ import annotations

from contextlib import contextmanager
from types import SimpleNamespace

import pytest
import torch
from PIL import Image
from transformers import BatchEncoding

from kandinsky.core.components.beautifier import build_beautifier
from kandinsky.core.components.beautifier.qwen35 import Qwen35Beautifier
from kandinsky.pipeline.config import BeautifierConfig
from kandinsky.pipeline.pipeline import Kandinsky6Pipeline

GOOD = "A woman says <S>Look there!<E>. <AUDCAP>A clear voice.<ENDAUDCAP>"
VALID = '{"quoted_segments_present":true,"language_correct":true,"audio_caption_tags_present":true}'
INVALID = '{"quoted_segments_present":true,"language_correct":false,"audio_caption_tags_present":true}'


class ScriptedModel(torch.nn.Module):
    """Replace only the expensive pretrained model, retaining real tensors and RNG."""

    def __init__(self, responses):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.zeros(1, dtype=torch.bfloat16))
        self.responses = iter(responses)
        self.generation_config = SimpleNamespace(eos_token_id=2)

    def generate(self, input_ids, **kwargs):
        torch.rand(1)
        response = next(self.responses)
        if isinstance(response, Exception):
            raise response
        return torch.cat(
            (
                input_ids,
                torch.tensor(
                    [[ord(c) + 10 for c in response] + [2]], device=input_ids.device
                ),
            ),
            dim=1,
        )


class ScriptedProcessor:
    tokenizer = SimpleNamespace(eos_token_id=2, pad_token_id=0)

    def apply_chat_template(self, messages, **kwargs):
        assert kwargs["enable_thinking"] is False
        return BatchEncoding({"input_ids": torch.tensor([[7, 8]])})

    def decode(self, tokens, **kwargs):
        return "".join(chr(int(t) - 10) for t in tokens if int(t) != 2)


@pytest.mark.parametrize("emitted_eos", [2, 4])
@pytest.mark.parametrize("max_tokens", [1, 4])
def test_real_generation_stops_at_chat_or_model_eos(emitted_eos, max_tokens):
    # A real tiny HF model with the same conflicting EOS configuration as the
    # 9B snapshot. Force one EOS deterministically; no weights/download/GPU.
    from transformers import GPT2Config, GPT2LMHeadModel

    model = GPT2LMHeadModel(
        GPT2Config(
            vocab_size=16,
            n_layer=1,
            n_head=1,
            n_embd=8,
            n_positions=16,
            eos_token_id=4,
            pad_token_id=0,
        )
    ).eval()
    model.lm_head = torch.nn.Linear(8, 16, bias=True)
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.zero_()
        model.lm_head.bias[emitted_eos] = 100

    class Processor(ScriptedProcessor):
        def decode(self, tokens, **kwargs):
            assert tokens.tolist() == [emitted_eos], "generation continued after EOS"
            return "finished"

    beauty = Qwen35Beautifier()
    beauty.model, beauty.processor = model, Processor()
    assert (
        beauty._complete([], torch.device("cpu"), max_tokens=max_tokens) == "finished"
    )


def install_model(monkeypatch, responses):
    import transformers

    model = ScriptedModel(responses)
    monkeypatch.setattr(
        transformers.AutoProcessor,
        "from_pretrained",
        lambda *a, **kw: ScriptedProcessor(),
    )
    monkeypatch.setattr(
        transformers.Qwen3_5ForConditionalGeneration,
        "from_pretrained",
        lambda *a, **kw: model,
    )
    return model


def test_public_backend_is_lazy_and_accepts_a_local_snapshot():
    config = BeautifierConfig(name="qwen35", model_path="/offline/qwen")
    beauty = build_beautifier(config.name, model_path=config.model_path)
    assert beauty.name == "qwen35"
    assert beauty.model_path == "/offline/qwen"
    assert beauty.model is None


def test_expansion_restores_rng_and_releases_model_on_success(monkeypatch):
    model = install_model(monkeypatch, ["REQUEST_LANGUAGE=English", GOOD, VALID])
    beauty = Qwen35Beautifier("/offline/qwen")
    before = torch.random.get_rng_state().clone()
    result = beauty.expand(
        'A woman says "Look there!"',
        audio=True,
        seed=123,
        text_embedder=SimpleNamespace(device=torch.device("cpu")),
    )
    assert result == GOOD
    assert torch.equal(before, torch.random.get_rng_state())
    assert model.weight.device.type == "cpu"


def test_verifier_refusal_regenerates_the_scene(monkeypatch):
    install_model(
        monkeypatch,
        [
            "REQUEST_LANGUAGE=English",
            GOOD,
            INVALID,
            GOOD,
            VALID,
        ],
    )
    beauty = Qwen35Beautifier("/offline/qwen")
    assert (
        beauty.expand(
            'She says "Look there!"',
            audio=True,
            seed=123,
            text_embedder=SimpleNamespace(device="cpu"),
        )
        == GOOD
    )


def test_failure_is_bounded_and_never_returns_rejected_text(monkeypatch):
    model = install_model(
        monkeypatch, ["REQUEST_LANGUAGE=English"] + [GOOD, INVALID] * 6
    )
    beauty = Qwen35Beautifier("/offline/qwen")
    before = torch.random.get_rng_state().clone()
    with pytest.raises(RuntimeError, match="verifier"):
        beauty.expand(
            "A woman", audio=True, seed=123, text_embedder=SimpleNamespace(device="cpu")
        )
    assert model.weight.device.type == "cpu"
    assert torch.equal(before, torch.random.get_rng_state())


def test_reference_image_reaches_the_processor(monkeypatch, tmp_path):
    install_model(monkeypatch, ["REQUEST_LANGUAGE=English", GOOD, VALID])
    seen = []
    original = ScriptedProcessor.apply_chat_template

    def inspect(self, messages, **kwargs):
        for message in messages:
            if isinstance(message["content"], list):
                seen.extend(
                    p["image"] for p in message["content"] if p["type"] == "image"
                )
        return original(self, messages, **kwargs)

    monkeypatch.setattr(ScriptedProcessor, "apply_chat_template", inspect)
    image = tmp_path / "reference.png"
    Image.new("RGB", (32, 16), "red").save(image)
    Qwen35Beautifier("/offline/qwen").expand(
        "A woman", image=image, audio=True, text_embedder=SimpleNamespace(device="cpu")
    )
    assert len(seen) == 1
    assert seen[0].size == (32, 16)
    assert seen[0].getpixel((0, 0)) == (255, 0, 0)


def test_independent_beautifier_runs_before_text_and_dit_staging():
    events = []

    class Offload:
        def releases(self, name):
            return False

        @contextmanager
        def use(self, *names, **kwargs):
            events.append("stage encoder and prefetch DiT")
            yield

    class Beauty:
        name = "qwen35"
        uses_text_embedder = False

        def expand(self, prompt, **kwargs):
            events.append("expand and release beautifier")
            return "expanded"

    pipe = object.__new__(Kandinsky6Pipeline)
    pipe.offload = Offload()
    pipe.beautifier = Beauty()
    pipe.text_embedder = SimpleNamespace(device="cpu")
    pipe.device = torch.device("cpu")
    with pipe._caption_stage(
        ["short"], images=None, do_audio=True, seed=123
    ) as captions:
        assert captions == ["expanded"]
        events.append("encode")
    assert events == [
        "expand and release beautifier",
        "stage encoder and prefetch DiT",
        "encode",
    ]


def test_legacy_beautifier_still_runs_inside_encoder_stage():
    events = []

    class Offload:
        @contextmanager
        def use(self, *names, **kwargs):
            events.append("encoder loaded")
            yield

    class Beauty:
        name = "qwen25"

        def expand(self, prompt, **kwargs):
            events.append("expand using loaded encoder")
            return prompt

    pipe = object.__new__(Kandinsky6Pipeline)
    pipe.offload, pipe.beautifier, pipe.text_embedder = Offload(), Beauty(), None
    with pipe._caption_stage(
        ["short"], images=None, do_audio=True, seed=123
    ) as captions:
        assert captions == ["short"]
    assert events == ["encoder loaded", "expand using loaded encoder"]


def test_explicit_pipeline_device_overrides_encoder_storage_device(monkeypatch):
    install_model(monkeypatch, ["REQUEST_LANGUAGE=English", GOOD, VALID])
    result = Qwen35Beautifier("/offline/qwen").expand(
        "A woman",
        audio=True,
        device="cpu",
        text_embedder=SimpleNamespace(device="cuda:6"),
    )
    assert result == GOOD


def test_independent_batch_uses_pipeline_device_and_reproducible_distinct_seeds():
    calls = []

    class Beauty:
        name = "qwen35"
        uses_text_embedder = False

        def expand(self, prompt, **kwargs):
            calls.append((kwargs.get("device"), kwargs["seed"]))
            return prompt

    pipe = object.__new__(Kandinsky6Pipeline)
    pipe.beautifier = Beauty()
    pipe.device = torch.device("cpu")
    pipe.text_embedder = SimpleNamespace(device="cuda:6")
    pipe.offload = SimpleNamespace(releases=lambda name: False)
    for _ in range(2):
        pipe._expand_captions(["a", "b"], images=None, do_audio=True, seed=123)
    assert calls == [(torch.device("cpu"), 123), (torch.device("cpu"), 124)] * 2


def test_eagerly_loaded_drop_on_exit_encoder_is_released_before_expansion():
    state = {"encoder_resident": True}

    class Beauty:
        name = "qwen35"
        uses_text_embedder = False

        def expand(self, prompt, **kwargs):
            assert not state["encoder_resident"]
            return prompt

    def release(*names):
        assert names == ("text_embedder",)
        state["encoder_resident"] = False

    pipe = object.__new__(Kandinsky6Pipeline)
    pipe.beautifier, pipe.device, pipe.text_embedder = (
        Beauty(),
        torch.device("cpu"),
        None,
    )
    pipe.offload = SimpleNamespace(releases=lambda name: True, release=release)
    assert pipe._expand_captions(["short"], images=None, do_audio=True, seed=123) == [
        "short"
    ]


def test_reference_exif_orientation_matches_existing_vae_pixels(monkeypatch, tmp_path):
    install_model(monkeypatch, ["REQUEST_LANGUAGE=English", GOOD, VALID])
    seen = []
    original = ScriptedProcessor.apply_chat_template

    def inspect(self, messages, **kwargs):
        for message in messages:
            if isinstance(message["content"], list):
                seen.extend(
                    p["image"].size for p in message["content"] if p["type"] == "image"
                )
        return original(self, messages, **kwargs)

    monkeypatch.setattr(ScriptedProcessor, "apply_chat_template", inspect)
    image = Image.new("RGB", (32, 16), "red")
    exif = image.getexif()
    exif[274] = 6
    path = tmp_path / "rotated.jpg"
    image.save(path, exif=exif)
    Qwen35Beautifier("/offline/qwen").expand(
        "A woman", image=path, audio=True, text_embedder=SimpleNamespace(device="cpu")
    )
    assert seen == [(32, 16)]


@pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA required for residency/RNG checks"
)
@pytest.mark.parametrize("failure", [False, True])
def test_real_cuda_parameters_and_rng_are_released_after_success_or_inference_error(
    monkeypatch, failure
):
    model = install_model(
        monkeypatch,
        [RuntimeError("inference failed")]
        if failure
        else ["REQUEST_LANGUAGE=English", GOOD, VALID],
    )
    before = torch.cuda.get_rng_state().clone()
    beauty = Qwen35Beautifier("/offline/qwen")
    kwargs = {"audio": True, "device": "cuda:0", "seed": 123}
    if failure:
        with pytest.raises(RuntimeError, match="inference failed"):
            beauty.expand("A woman", **kwargs)
    else:
        assert beauty.expand("A woman", **kwargs) == GOOD
    assert model.weight.device.type == "cpu"
    assert torch.equal(before, torch.cuda.get_rng_state())


@pytest.mark.parametrize('device', ['cpu', 'cuda'])
def test_retained_inference_exception_does_not_retain_temporary_tensors(monkeypatch, device):
    import gc
    import weakref

    if device == 'cuda' and not torch.cuda.is_available():
        pytest.skip('CUDA required for temporary GPU allocation check')
    model = install_model(monkeypatch, [])
    temporary = []

    def fail_with_temporary(input_ids, **kwargs):
        buffer = torch.ones(1024, device=input_ids.device)
        temporary.append(weakref.ref(buffer))
        raise RuntimeError('temporary allocation failure')

    monkeypatch.setattr(model, 'generate', fail_with_temporary)
    beauty = Qwen35Beautifier('/offline/qwen')
    with pytest.raises(RuntimeError, match='temporary allocation failure') as retained:
        beauty.expand('A woman', audio=True, device=device, seed=123)
    assert retained.value.__traceback__ is not None
    gc.collect()
    assert temporary and temporary[0]() is None
    assert model.weight.device.type == 'cpu'
