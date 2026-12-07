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
    thresh: 0.2
    probe_depth: 1
    retention_ratio: 0.2
```

The YAML controls `cache.dicache.thresh` (preset default 0.2), `probe_depth` (1), and
`retention_ratio` (0.2). Larger thresholds permit more approximation. The first
20% of steps and the final step run all blocks. At least two initial full steps
are required. Threshold zero evaluates every block. Histories are freed before
decoding. PiFlow/distilled sampling and video-only generation are unsupported.

On an existing pipeline, use `pipe.set_cache("dicache", thresh=0.2)` or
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

All rows use the original DiCache implementation (`1b5f5a8`), the same
prompt and seed 42, H100 80 GB, and the settings above, without SPEED.
The uncached, 0.1 and 0.2 rows are the historical two-run measurements;
0.3 is an additional single run on GPU 1. Loading and MP4 encoding are excluded.

| Cache threshold | Mean inference time | Same-GPU speedup | Video SSIM ↑ | LPIPS ↓ |
|---|---:|---:|---:|---:|
| Uncached | 932.9 s | 1.00× | 1.000 | 0.000 |
| 0.1 | 442.3 s | 2.09× | 0.847 | 0.104 |
| 0.2 | 334.3 s | 2.76× | 0.801 | 0.136 |
| 0.3 | 320.4 s | 2.89× | 0.778 | 0.159 |

Speedups and quality metrics use the corresponding same-GPU uncached reference.
The 0.3 run reuses the saved historical GPU 1 baseline (925.7 s), rather
than a newly timed baseline. SSIM averages all 121 uncompressed frames; LPIPS
averages 16 evenly spaced frames. The 0.3 run used 32 full and 68 cached passes.
In the historical runs, denoising peak allocated memory increased from 64.53
to 69.14 GiB; pipeline peak stayed about 72.80 GiB. The additional 0.3 run
peaked at 69.10 GiB during denoising and 72.74 GiB overall.
The preset now defaults to threshold 0.2; threshold 0.1 preserved more reference
fidelity in the historical sample. These instrumented, single-prompt results measure reference fidelity
and do not establish general perceptual quality.

Reproduce timing and output-deviation measurements with
`benchmarks/benchmark_dicache.py`; `--mode` accepts `baseline` or a numeric
threshold, and `--checkpoint-dir` binds a complete local Pro snapshot.
Each run saves CUDA-synchronized inference/denoising times, peak memory, cache
decisions, raw frames/latents, audio, and an MP4. Loading, serialization, and
MP4 encoding are excluded from inference timing. Compare the saved runs with
`benchmarks/analyze_dicache.py OUTPUT_DIRECTORY` (requires `lpips` and
`scikit-image`). These are reference-output similarity measurements, not a
general assessment of perceptual quality.
