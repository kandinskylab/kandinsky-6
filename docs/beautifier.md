# Prompt beautification

The existing `qwen25` backend reuses K6's text encoder. The optional `qwen35`
backend uses [Qwen/Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B) with plain
v14 instructions for text-to-video-with-audio and first-frame-to-video-with-audio.
Select it in your device YAML:

```yaml
beautifier:
  name: qwen35
```

The model and processor are downloaded automatically from Hugging Face on first
use (about 19 GB). The repository's normal setup includes Qwen3.5 support.

The model runs in BF16 on the pipeline's one selected device. Allow roughly
24 GB **free** GPU memory, with additional headroom for large reference images,
and sufficient host RAM for the extra weights. It runs before text encoding and
DiT prefetch, then returns to CPU after every call, including failed calls.
Use module/block pipeline offload so other model weights do not occupy this
memory. There is no automatic beautifier quantization; on smaller GPUs use
`qwen25` or `none`. CPU execution is also supported, but is substantially slower.

For a first-frame request, the beautifier receives the reference image as well
as the original text. It detects the request's language, expands the scene,
preserves quoted speech and visible lettering, checks speech/audio tags, and
uses another Qwen pass to verify language, quotes and audio-caption tags.
Rejected results are regenerated with distinct seeds, up to six attempts.
Fixed-seed batches derive distinct reproducible seeds
for their individual captions. The text encoder keeps its usual token limit.
Thinking is disabled. A supplied generation seed makes expansion reproducible
within the same model/runtime; the caller's RNG state is restored afterward.

The instructions produce a 180–300-word description and an audio caption.
They set a static camera when the request gives no camera motion. Verification
does not establish image fidelity or complete semantic equivalence: inspect
the expanded prompts and a small video basket before switching defaults.
These v14 instructions support audio-video modes; for silent-video generation
select `qwen25` or `none`.

Existing device configs use `qwen25` by default. Use `beautifier.name: none`
to pass your text through unchanged, including prompts expanded offline.
