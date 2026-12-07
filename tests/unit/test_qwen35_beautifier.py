from __future__ import annotations

import json

import pytest
from PIL import Image

from kandinsky.core.components.beautifier import qwen35_prompts as prompts


def test_scene_messages_preserve_deniss_quote_preparation_and_reference_mode():
    image = Image.new("RGB", (16, 16))
    messages = prompts.scene_messages(
        'Женщина говорит: "Look there!"', image, "Russian"
    )
    assert messages[0]["content"].startswith("REQUEST_LANGUAGE: Russian\n")
    assert "«Look there!»" in messages[0]["content"]
    assert "The image is the ground truth" in messages[0]["content"]
    assert messages[1]["content"][0] == {"type": "image", "image": image}
    assert (
        messages[1]["content"][1]["text"]
        == "[SCENE DESCRIPTION]: Женщина говорит: «Look there!»"
    )


def test_no_quote_request_has_no_template_placeholder():
    messages = prompts.scene_messages("A woman turns around.", None, "English")
    assert "{PLACEHOLDER_DO_NOT_INCLUDE}" not in messages[0]["content"]


def test_original_quote_and_tag_checks_accept_a_plain_scene():
    text = "She says Look there! <AUDCAP>A woman speaks.<ENDAUDCAP>"
    assert prompts.validate_prompt(text, 'She says "Look there!"') == text


def test_quoted_words_preserve_contractions_and_multilingual_lettering():
    assert prompts.quoted_phrases('She says "Don\'t go!" near the sign «Выход».') == [
        "Don't go!",
        "Выход",
    ]


def test_audio_closing_tag_is_normalized():
    assert (
        prompts.validate_prompt("A cat. <AUDCAP>A purr.</AUDCAP>", "A cat.")
        == "A cat. <AUDCAP>A purr.<ENDAUDCAP>"
    )


@pytest.mark.parametrize(
    "text",
    [
        "A cat.",
        "<S>Hello <AUDCAP>A voice.<ENDAUDCAP>",
        "<speech>Hello</speech> <AUDCAP>A voice.<ENDAUDCAP>",
    ],
)
def test_original_tag_check_rejects_missing_or_unbalanced_tags(text):
    with pytest.raises(ValueError):
        prompts.validate_prompt(text, "A cat.")


def test_missing_quoted_words_are_rejected():
    with pytest.raises(ValueError, match="quoted"):
        prompts.validate_prompt(
            "A woman. <AUDCAP>A voice.<ENDAUDCAP>", 'She says "Look there!"'
        )


def test_language_detection_is_text_only_and_verifier_gets_original_words():
    source = "The woman says «Привет»."
    assert (
        prompts.language_messages(source)[1]["content"]
        == "[SCENE DESCRIPTION]: " + source
    )
    messages = prompts.verifier_messages(source, "expanded", "English")
    assert json.loads(messages[1]["content"]) == {
        "request_language": "English",
        "quoted_segments": ["Привет"],
        "original_request": source,
        "expanded_prompt": "expanded",
    }
    assert prompts.parse_language("REQUEST_LANGUAGE=English") == "English"
    assert prompts.parse_language("English") == "English"


@pytest.mark.parametrize(
    "verdict",
    [
        "{}",
        "not JSON",
        '{"quoted_segments_present":true,"language_correct":false,"audio_caption_tags_present":true}',
        '{"quoted_segments_present":"true","language_correct":true,"audio_caption_tags_present":true}',
    ],
)
def test_original_verifier_failure_is_rejected(verdict):
    with pytest.raises(ValueError):
        prompts.check_verdict(verdict)


def test_original_verifier_accepts_json_in_markdown():
    prompts.check_verdict(
        '```json\n{"quoted_segments_present":true,"language_correct":true,"audio_caption_tags_present":true}\n```'
    )
