"""Plain v14 prompt preparation, validation, and package resource loading."""

from __future__ import annotations

import json
import re
from importlib.resources import files


def check_tags(text):
    """Return the text if the tag pairs are balanced and the audio caption is present, else raise."""
    t = re.sub(
        r"</\s*(?:END\s*)?AUDCAP\s*>", "<ENDAUDCAP>", text.strip(), flags=re.IGNORECASE
    )
    if t.count("<S>") != t.count("<E>") or "<speech>" in t:
        raise ValueError(
            f"unbalanced speech tags: <S> {t.count('<S>')}, <E> {t.count('<E>')}"
        )
    if t.count("<AUDCAP>") != 1 or t.count("<ENDAUDCAP>") != 1:
        raise ValueError(
            f"audio caption tag counts: <AUDCAP> {t.count('<AUDCAP>')}, <ENDAUDCAP> {t.count('<ENDAUDCAP>')}"
        )
    return t


def _request_language(text):
    text = text.strip()
    if not text:
        raise ValueError("language detector returned an empty response")
    match = re.search(r"\bREQUEST_LANGUAGE\s*[:=]\s*([^\r\n]+)", text, re.IGNORECASE)
    language = match.group(1) if match else text.splitlines()[0]
    if not match:
        language = re.sub(
            r"^REQUEST_LANGUAGE\s*(?:is\s+|[:=]\s*)?", "", language, flags=re.IGNORECASE
        )
    language = language.strip().strip(" `\"'.,;:")
    if (
        not language
        or not any(char.isalpha() for char in language)
        or len(language.split()) > 4
        or language.lower().startswith("the ")
    ):
        raise ValueError(f"language detector returned no language: {text!r}")
    return language


def _quoted_regions(text):
    pairs = {
        "«": ("»",),
        "‹": ("›",),
        "“": ("”",),
        "„": ("“", "”"),
        "‟": ("”",),
        "‘": ("’",),
        "‚": ("‘", "’"),
        "‛": ("’",),
        "「": ("」",),
        "『": ("』",),
        "《": ("》",),
        "〈": ("〉",),
        "〝": ("〞", "〟"),
        "❝": ("❞",),
        "❛": ("❜",),
    }
    stack, found = [], []
    i = 0
    while i < len(text):
        if text.startswith(("<<", ">>"), i):
            token = text[i : i + 2]
            if token == ">>" and stack and stack[-1][3] == (">>",):
                open_start, open_end, content_start, _, _ = stack.pop()
                if content_start < i:
                    found.append(
                        (
                            open_start,
                            open_end,
                            content_start,
                            i,
                            i + 2,
                            text[content_start:i],
                        )
                    )
            elif token == "<<":
                stack.append((i, i + 2, i + 2, (">>",), 2))
            i += 2
            continue
        char = text[i]
        if char in {'"', "'", "`"}:
            end = i + 1
            while end < len(text) and text[end] == char:
                end += 1
            width = end - i
            if (
                char == "'"
                and i
                and end < len(text)
                and text[i - 1].isalnum()
                and text[end].isalnum()
            ):
                i = end
                continue
            if stack and stack[-1][3] == (char,) and stack[-1][4] == width:
                open_start, open_end, content_start, _, _ = stack.pop()
                if content_start < i:
                    found.append(
                        (
                            open_start,
                            open_end,
                            content_start,
                            i,
                            end,
                            text[content_start:i],
                        )
                    )
            else:
                stack.append((i, end, end, (char,), width))
            i = end
            continue
        if stack and char in stack[-1][3]:
            open_start, open_end, content_start, _, _ = stack.pop()
            if content_start < i:
                found.append(
                    (
                        open_start,
                        open_end,
                        content_start,
                        i,
                        i + 1,
                        text[content_start:i],
                    )
                )
        elif char in pairs:
            stack.append((i, i + 1, i + 1, pairs[char], 1))
        i += 1
    return sorted(found)


def _quoted_phrases(text, return_quoted=True):
    prefix = "«" if return_quoted else ""
    postfix = "»" if return_quoted else ""
    return [prefix + region[5] + postfix for region in _quoted_regions(text)]


def _replace_quoted_delimiters(text):
    edits = {}
    for open_start, open_end, _, close_start, close_end, _ in _quoted_regions(text):
        edits[(open_start, open_end)] = "«"
        edits[(close_start, close_end)] = "»"
    if not edits:
        return text
    out, cursor = [], 0
    for (start, end), replacement in sorted(edits.items()):
        out.extend((text[cursor:start], replacement))
        cursor = end
    out.append(text[cursor:])
    return "".join(out)


def _read(name: str) -> str:
    return (
        files(__package__)
        .joinpath("prompts", "qwen35", name)
        .read_text(encoding="utf-8")
    )


def language_messages(prompt: str) -> list[dict]:
    return [
        {"role": "system", "content": _read("language_detect_system.txt")},
        {"role": "user", "content": f"[SCENE DESCRIPTION]: {prompt}"},
    ]


def scene_messages(prompt: str, image: object | None, language: str) -> list[dict]:
    prompt = normalize_quoted_delimiters(prompt)
    mode = "i2av" if image is not None else "t2av"
    system = _read(f"{mode}_system_v14.txt").replace(
        "{PLACEHOLDER_DO_NOT_INCLUDE}",
        "\n".join(f"«{phrase}»" for phrase in quoted_phrases(prompt)),
    )
    system = (
        f"REQUEST_LANGUAGE: {language}\n"
        "This is the required language for all newly generated prose, including the audio caption. "
        "Do not infer another language from the text or image.\n\n" + system
    )
    content = []
    if image is not None:
        content.append({"type": "image", "image": image})
    content.append({"type": "text", "text": f"[SCENE DESCRIPTION]: {prompt}"})
    return [{"role": "system", "content": system}, {"role": "user", "content": content}]


def verifier_messages(prompt: str, expanded: str, language: str) -> list[dict]:
    request = {
        "request_language": language,
        "quoted_segments": quoted_phrases(prompt),
        "original_request": prompt,
        "expanded_prompt": expanded,
    }
    return [
        {"role": "system", "content": _read("verifier_system_v1.txt")},
        {"role": "user", "content": json.dumps(request, ensure_ascii=False)},
    ]


def quoted_phrases(text: str) -> list[str]:
    return _quoted_phrases(text, return_quoted=False)


def normalize_quoted_delimiters(text: str) -> str:
    return _replace_quoted_delimiters(text)


def parse_language(text: str) -> str:
    return _request_language(text)


def validate_prompt(text: str, source: str) -> str:
    text = check_tags(text)
    missing = [
        phrase for phrase in quoted_phrases(source) if phrase and phrase not in text
    ]
    if missing:
        raise ValueError(f"quoted segments absent: {missing[:3]!r}")
    return text


def check_verdict(text: str) -> None:
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        raise ValueError("verifier did not return a JSON object")
    verdict = json.loads(match.group(0))
    required = (
        "quoted_segments_present",
        "language_correct",
        "audio_caption_tags_present",
    )
    if not isinstance(verdict, dict) or any(
        verdict.get(key) is not True for key in required
    ):
        raise ValueError(f"verifier rejected expanded prompt: {verdict}")
