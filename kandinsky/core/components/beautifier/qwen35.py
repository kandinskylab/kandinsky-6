"""Single-device Qwen3.5-9B scene expansion; weights stay on CPU between calls."""

from __future__ import annotations

import logging
import secrets
import traceback
from pathlib import Path

import torch
from PIL import Image

from ....runtime.home import weights_dir
from . import qwen35_prompts as prompts

logger = logging.getLogger("kandinsky")
_MODEL = "Qwen/Qwen3.5-9B"
_RETRIES = 5


class Qwen35Beautifier:
    """Plain v14 audio-video prompts with language, quote and verifier checks.

    This is a separate model, not the Qwen2.5 text encoder. No vLLM, distributed
    workers, quantization or compilation is used. A shared instance is serial,
    like the containing generation pipeline.
    """

    name = "qwen35"
    uses_text_embedder = False

    def __init__(self, model_path: str | None = None):
        self.model_path = model_path or _MODEL
        self.processor = None
        self.model = None

    def _load(self) -> None:
        try:
            from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration
        except ImportError as error:
            raise RuntimeError(
                "qwen35 requires Transformers with Qwen3.5 support; update the K6 environment"
            ) from error
        kwargs = {"cache_dir": str(weights_dir())}
        if self.processor is None:
            self.processor = AutoProcessor.from_pretrained(self.model_path, **kwargs)
        if self.model is None:
            logger.info("loading beautifier %s on CPU", self.model_path)
            self.model = Qwen3_5ForConditionalGeneration.from_pretrained(
                self.model_path,
                dtype=torch.bfloat16,
                low_cpu_mem_usage=True,
                attn_implementation="sdpa",
                **kwargs,
            ).eval()

    def _complete(
        self,
        messages: list[dict],
        device: torch.device,
        *,
        max_tokens: int,
        temperature: float = 0.0,
    ) -> str:
        inputs = self.processor.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
            enable_thinking=False,
        ).to(device)
        sampling = {
            "max_new_tokens": max_tokens,
            "do_sample": temperature > 0,
            "repetition_penalty": 1.1 if temperature > 0 else 1.0,
        }
        if temperature > 0:
            # Match vLLM SamplingParams defaults used by the reference plain
            # beautifier instead of inheriting the model's generation config.
            sampling.update(temperature=temperature, top_p=1.0, top_k=0)
        # The 9B snapshot has no generation_config.json: its text config uses
        # <|endoftext|>, whereas the chat template/tokenizer use <|im_end|>.
        # Match vLLM's stop set: tokenizer EOS plus extra model-config EOS IDs.
        tokenizer = self.processor.tokenizer
        model_eos = self.model.generation_config.eos_token_id
        model_eos = model_eos if isinstance(model_eos, (list, tuple)) else [model_eos]
        eos = list(
            dict.fromkeys(
                token
                for token in [tokenizer.eos_token_id, *model_eos]
                if token is not None
            )
        )
        if not eos:
            raise ValueError("Qwen3.5 model/tokenizer define no EOS token")
        sampling["eos_token_id"] = eos
        if tokenizer.pad_token_id is not None:
            sampling["pad_token_id"] = tokenizer.pad_token_id
        output = self.model.generate(**inputs, **sampling)
        tokens = output[0, inputs["input_ids"].shape[-1] :]
        if len(tokens) >= max_tokens and int(tokens[-1]) not in eos:
            raise ValueError("Qwen3.5 answer truncated by max_new_tokens")
        return self.processor.decode(tokens, skip_special_tokens=True).strip()

    @torch.inference_mode()
    def expand(
        self,
        prompt: str,
        *,
        image: object | None = None,
        audio: bool = False,
        seed: int | None = None,
        text_embedder=None,
        device: str | torch.device | None = None,
    ) -> str:
        if not audio:
            raise ValueError(
                "qwen35 v14 supports video with audio; select qwen25 or none for silent-video mode"
            )
        if not prompt.strip():
            raise ValueError("beautifier prompt must not be empty")
        prompt = prompts.normalize_quoted_delimiters(prompt)
        device = torch.device(
            device
            if device is not None
            else getattr(
                text_embedder, "device", "cuda" if torch.cuda.is_available() else "cpu"
            )
        )
        devices = []
        if device.type == "cuda":
            device = torch.device(
                "cuda",
                device.index
                if device.index is not None
                else torch.cuda.current_device(),
            )
            devices = [device.index]
        if isinstance(image, (str, Path)):
            with Image.open(image) as source:
                image = source.convert("RGB").copy()
        elif image is not None:
            if not isinstance(image, Image.Image):
                raise TypeError(f"Unsupported beautifier image: {type(image).__name__}")
            image = image.convert("RGB")
        base_seed = seed if seed is not None else secrets.randbits(32)
        # Restore the caller's RNG: expansion must not change the video's noise.
        with torch.random.fork_rng(devices=devices):
            try:
                self._load()
                if device.type == "cuda":
                    needed = sum(
                        p.numel() * p.element_size() for p in self.model.parameters()
                    ) + (2 << 30)
                    free, _ = torch.cuda.mem_get_info(device)
                    if free < needed:
                        raise RuntimeError(
                            f"qwen35 needs about {needed / 2**30:.1f} GiB free on {device}; "
                            f"{free / 2**30:.1f} GiB available. Use module/block pipeline offload, "
                            "or select beautifier.name: qwen25 / none on smaller GPUs."
                        )
                self.model.to(device)
                reason = "no valid output"
                language = prompts.parse_language(
                    self._complete(
                        prompts.language_messages(prompt),
                        device,
                        max_tokens=32,
                    )
                )
                for attempt in range(_RETRIES + 1):
                    attempt_seed = (base_seed + attempt) % 2**32
                    torch.random.default_generator.manual_seed(attempt_seed)
                    if device.type == "cuda":
                        with torch.cuda.device(device):
                            torch.cuda.manual_seed(attempt_seed)
                    try:
                        messages = prompts.scene_messages(prompt, image, language)
                        candidate = self._complete(
                            messages,
                            device,
                            max_tokens=8192,
                            temperature=0.3,
                        )
                        expanded = prompts.validate_prompt(candidate, prompt)
                        prompts.check_verdict(
                            self._complete(
                                prompts.verifier_messages(prompt, expanded, language),
                                device,
                                max_tokens=192,
                            )
                        )
                        return expanded
                    except ValueError as error:
                        reason = str(error)
                        logger.warning(
                            "qwen35 attempt %d/%d rejected: %s",
                            attempt + 1,
                            _RETRIES + 1,
                            reason,
                        )
                raise RuntimeError(
                    f"qwen35 failed after {_RETRIES + 1} attempts: {reason}"
                )
            except BaseException as error:
                # A notebook can retain the propagated exception. Finished
                # generate frames must not keep GPU inputs/caches alive after
                # the model has been offloaded; preserve stack and message.
                traceback.clear_frames(error.__traceback__)
                raise
            finally:
                if self.model is not None:
                    self.model.to("cpu")
                if device.type == "cuda":
                    torch.cuda.empty_cache()
