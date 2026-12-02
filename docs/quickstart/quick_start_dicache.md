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

The YAML controls `cache.dicache.thresh` (default 0.1), `probe_depth` (1), and
`retention_ratio` (0.2). Larger thresholds permit more approximation. The first
20% of steps and the final step run all blocks. At least two initial full steps
are required. Threshold zero evaluates every block. Histories are freed before
decoding. PiFlow/distilled sampling, video-only generation, and combination with SPEED
are unsupported. SPEED adds transition evaluations outside DiCache's fixed-step schedule.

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

Historical measurements on the original DiCache integration (`1b5f5a8`), before
the upstream pipeline refactoring; these have not been rerun on the updated
pipeline. Measured on H100 80 GB with the settings above, one prompt/seed and two
runs per setting (loading and MP4 encoding excluded):

| Cache threshold | Mean inference time | Same-GPU speedup | Video SSIM ↑ | LPIPS ↓ |
|---|---:|---:|---:|---:|
| Uncached | 932.9 s | 1.00× | 1.000 | 0.000 |
| 0.1 | 442.3 s | 2.09× | 0.847 | 0.104 |
| 0.2 | 334.3 s | 2.76× | 0.801 | 0.136 |
| 0.4 | 301.7 s | 3.08× | 0.726 | 0.208 |

Speedups use an additional uncached run on each threshold's GPU. SSIM covers
all 121 frames; LPIPS covers 16 sampled frames against the uncached output.
Denoising peak allocated memory increased from 64.53 to 69.14 GiB; overall
pipeline peak stayed about 72.80 GiB because text encoding dominates it.
Threshold 0.1 is the conservative choice in this sample; 0.4 produced visible
artifacts. These instrumented, single-prompt results measure reference fidelity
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
