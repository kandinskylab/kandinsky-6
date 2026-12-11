# DiCache quickstart

The native non-distilled Pro pipeline supports [DiCache](https://github.com/Bujiazi/DiCache)
for joint video/audio generation. The first fused block probes the current step;
the remaining blocks may reuse residuals aligned to the two most recent full
evaluations. Conditional and unconditional CFG passes have separate histories.
Video and audio each constrain the accumulated relative L1 error budget.

Run from the repository root after the [standard setup](quick_start.md):

```bash
.venv/bin/python -m kandinsky generate \
  "A golden retriever runs along a sunny beach" \
  --config kandinsky/configs/devices/h100-dicache.yaml --seed 42 --out dicache.mp4
```

The preset selects non-distilled Pro, 864×480, 121 frames, 50 steps, CFG 5,
BF16, FlashAttention 3, module offload, and audio. To change the cache policy,
edit the preset:

```yaml
cache:
  mode: dicache
  dicache:
    thresh: 0.1
    probe_depth: 1
    retention_ratio: 0.2
```

The YAML controls `cache.dicache.thresh` (preset default 0.1), `probe_depth` (1), and
`retention_ratio` (0.2). Larger thresholds permit more approximation. The first
20% of steps and the final step run all blocks. At least two initial full steps
are required. Threshold zero evaluates every block. Histories are freed before
decoding. PiFlow/distilled sampling and video-only generation are unsupported.

On an existing pipeline, use `pipe.set_cache("dicache", thresh=0.1)` or
`pipe.set_cache(None)` to disable it. Memory usage increases while denoising
because both video/audio residual histories remain on the GPU.

Python quickstart:

```python
from kandinsky import get_pipeline

pipe = get_pipeline("kandinsky/configs/devices/h100-dicache.yaml")
pipe.set_cache("dicache", thresh=0.3)  # override the YAML threshold
result = pipe(text="A golden retriever runs along a sunny beach",
              seed=42, save_path="dicache.mp4")
print(pipe.dit.last_generation_stats)
pipe.set_cache(None)  # subsequent generations use the uncached path
```

## DiCache measurements

All rows use H100 80 GB, and the generation settings above: non-distilled Pro,
864×480, 121 frames, 50 steps, CFG 5, BF16, FlashAttention 3, module offload,
and audio. `torch.compile` is enabled (`compile.strategy: torch`); SPEED is
disabled. DiCache uses `probe_depth: 1` and `retention_ratio: 0.2`.

| Cache threshold | Mean inference time |
|---|---:|
| 0.1 | 330 s |
| 0.15 | 283 s |
| 0.2 | 263 s |
| 0.3 | 238 s |

```yaml
compile:
  strategy: torch
```

Reproduce timing and output-deviation measurements with
`benchmarks/benchmark_dicache.py`; `--mode` accepts `baseline` or a numeric
threshold, and `--checkpoint-dir` binds a complete local Pro snapshot.
Each run saves CUDA-synchronized inference/denoising times, peak memory, cache
decisions, raw frames/latents, audio, and an MP4. Loading, serialization, and
MP4 encoding are excluded from inference timing. Compare the saved runs with
`benchmarks/analyze_dicache.py OUTPUT_DIRECTORY` (requires `lpips` and
`scikit-image`). These are reference-output similarity measurements, not a
general assessment of perceptual quality.
