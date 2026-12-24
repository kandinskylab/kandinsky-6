# Temporal and Adaptive Block Cache on H200

Runs `bench_2026-12-23T11-16-41` through `bench_2026-12-23T13-37-40` on NVIDIA H200 (143771 MiB visible).

This uses the `just bench --only pro-distill-sd` configuration and generation profiler with FlashAttention 3, BF16 Qwen, torch compile, and no offload. The base clip is 480×864 with audio, sampled with PiFlow in 10 steps at guidance 1. Each mode uses the same 20 prompt and seed pairs. The reported time is the median. Module shares are normalized within each mode.

The baseline is `pro-distill-sd`. The other rows apply [`temporal-fixed`](../../kandinsky/configs/accelerations/temporal-fixed.yaml), [`temporal-a2`](../../kandinsky/configs/accelerations/temporal-a2.yaml), [`adaptive-block-cache`](../../kandinsky/configs/accelerations/adaptive-block-cache.yaml), or their combinations.

## Charts

### Baseline

```mermaid
pie
    title Baseline (SD)
    "dit (78.79%)" : 78.79
    "vae_decoder (14.83%)" : 14.83
    "text_encoder (0.04%)" : 0.04
    "vocoder (0.08%)" : 0.08
    "other (6.25%)" : 6.25
```

### Fixed Temporal

```mermaid
pie
    title Fixed Temporal (SD)
    "dit (76.44%)" : 76.44
    "vae_decoder (16.41%)" : 16.41
    "text_encoder (0.05%)" : 0.05
    "vocoder (0.09%)" : 0.09
    "other (7.00%)" : 7.00
```

### Adaptive Temporal

```mermaid
pie
    title Adaptive Temporal (SD)
    "dit (75.40%)" : 75.40
    "vae_decoder (17.34%)" : 17.34
    "text_encoder (0.05%)" : 0.05
    "vocoder (0.10%)" : 0.10
    "other (7.10%)" : 7.10
```

### Adaptive Block Cache

```mermaid
pie
    title Adaptive Block Cache (SD)
    "dit (72.00%)" : 72.00
    "vae_decoder (19.18%)" : 19.18
    "text_encoder (0.06%)" : 0.06
    "vocoder (0.11%)" : 0.11
    "other (8.65%)" : 8.65
```

### Fixed Temporal + Adaptive Block Cache

```mermaid
pie
    title Fixed Temporal + Adaptive Block Cache (SD)
    "dit (67.76%)" : 67.76
    "vae_decoder (21.91%)" : 21.91
    "text_encoder (0.06%)" : 0.06
    "vocoder (0.12%)" : 0.12
    "other (10.13%)" : 10.13
```

### Adaptive Temporal + Adaptive Block Cache

```mermaid
pie
    title Adaptive Temporal + Adaptive Block Cache (SD)
    "dit (68.54%)" : 68.54
    "vae_decoder (22.24%)" : 22.24
    "text_encoder (0.06%)" : 0.06
    "vocoder (0.12%)" : 0.12
    "other (9.02%)" : 9.02
```

## Share of total time, %

| run | s | baseline s | Δ | offload | dit | vae_decoder | text_encoder | vocoder | audio_vae_decoder | text_encoder_2 | other |
| --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline | 86.9 | 86.9 | +0.0% | none | 78.8 | 14.8 | 0.04 | 0.08 | &lt;0.01 | &lt;0.01 | 6.25 |
| Fixed Temporal | 78.8 | 86.9 | -9.3% | none | 76.4 | 16.4 | 0.05 | 0.09 | &lt;0.01 | &lt;0.01 | 7.00 |
| Adaptive Temporal | 74.4 | 86.9 | -14.3% | none | 75.4 | 17.3 | 0.05 | 0.10 | &lt;0.01 | &lt;0.01 | 7.10 |
| Adaptive Block Cache | 65.8 | 86.9 | -24.2% | none | 72.0 | 19.2 | 0.06 | 0.11 | &lt;0.01 | &lt;0.01 | 8.65 |
| Fixed Temporal + Adaptive Block Cache | 58.8 | 86.9 | -32.4% | none | 67.8 | 21.9 | 0.06 | 0.12 | &lt;0.01 | &lt;0.01 | 10.1 |
| Adaptive Temporal + Adaptive Block Cache | 58.6 | 86.9 | -32.5% | none | 68.5 | 22.2 | 0.06 | 0.12 | &lt;0.01 | &lt;0.01 | 9.02 |

Peak allocated memory is 93.7 GiB in every mode.
