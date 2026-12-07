from __future__ import annotations

import pytest
import torch
from PIL import Image

from kandinsky.core.components.beautifier import build_beautifier
from kandinsky.core.components.beautifier import qwen35_prompts as prompts


def test_scene_messages_keep_quotes_and_reference_image():
    image = Image.new("RGB", (16, 16))
    messages = prompts.scene_messages('Женщина говорит: "Look there!"', image, "Russian")
    assert messages[0]["content"].startswith("REQUEST_LANGUAGE: Russian\n")
    assert "«Look there!»" in messages[0]["content"]
    assert "The image is the ground truth" in messages[0]["content"]
    assert messages[1]["content"][0] == {"type": "image", "image": image}
    assert messages[1]["content"][1]["text"] == "[SCENE DESCRIPTION]: Женщина говорит: «Look there!»"


def test_quoted_words_preserve_contractions_and_multilingual_lettering():
    assert prompts.quoted_phrases('She says "Don\'t go!" near the sign «Выход».') == [
        "Don't go!",
        "Выход",
    ]


def test_audio_closing_tag_is_normalized():
    assert prompts.validate_prompt("A cat. <AUDCAP>A purr.</AUDCAP>", "A cat.") == "A cat. <AUDCAP>A purr.<ENDAUDCAP>"


@pytest.mark.parametrize(
    "text",
    [
        "A cat.",
        "<S>Hello <AUDCAP>A voice.<ENDAUDCAP>",
        "<speech>Hello</speech> <AUDCAP>A voice.<ENDAUDCAP>",
    ],
)
def test_tag_check_rejects_missing_or_unbalanced_tags(text):
    with pytest.raises(ValueError):
        prompts.validate_prompt(text, "A cat.")


def test_missing_quoted_words_are_rejected():
    with pytest.raises(ValueError, match="quoted"):
        prompts.validate_prompt("A woman. <AUDCAP>A voice.<ENDAUDCAP>", 'She says "Look there!"')


@pytest.mark.parametrize(
    "verdict",
    [
        "{}",
        "not JSON",
        '{"quoted_segments_present":true,"language_correct":false,"audio_caption_tags_present":true}',
        '{"quoted_segments_present":"true","language_correct":true,"audio_caption_tags_present":true}',
    ],
)
def test_verifier_failure_is_rejected(verdict):
    with pytest.raises(ValueError):
        prompts.check_verdict(verdict)


def test_verifier_accepts_json_in_markdown():
    prompts.check_verdict(
        '```json\n{"quoted_segments_present":true,"language_correct":true,"audio_caption_tags_present":true}\n```'
    )


def test_verifier_retry_restores_rng_and_releases_model(monkeypatch):
    beauty = build_beautifier("qwen35")
    assert beauty.model is None
    beauty.model = torch.nn.Linear(1, 1)
    monkeypatch.setattr(beauty, "_load", lambda: None)
    scene = "She says <S>Hello<E>. <AUDCAP>A voice.<ENDAUDCAP>"
    verdict = '{"quoted_segments_present":true,"language_correct":true,"audio_caption_tags_present":true}'
    responses = iter(["English", scene, "{}", scene, verdict])

    def complete(*args, **kwargs):
        torch.rand(1)
        return next(responses)

    monkeypatch.setattr(beauty, "_complete", complete)
    before = torch.random.get_rng_state()
    assert beauty.expand('She says "Hello"', audio=True, device="cpu", seed=42) == scene
    assert torch.equal(torch.random.get_rng_state(), before)
    assert beauty.model.weight.device.type == "cpu"
