# INT8 ConvRot

The Python pipeline can load prepared INT8 ConvRot models without ComfyUI.
Weights use INT8 storage, activations are dynamically rotated/quantized, and
matrix multiplication runs through Kitchen's CUDA INT8 kernels. There is no
silent full-weight BF16/dequantization fallback.

## Install and run

Install the optional kernel dependency:

```bash
just setup --extra int8
```

Complete models are available on Hugging Face:

| Model | Steps | Modulation | Weights |
|---|---|---|---|
| Pro | 50 | FP32 | [Pro INT8 ConvRot](https://huggingface.co/kandinskylab/Kandinsky-6.0-Pro-5s-INT8-ConvRot) |
| Pro Distill | 10 | BF16 | [Pro Distill INT8 ConvRot](https://huggingface.co/kandinskylab/Kandinsky-6.0-Pro-distill-5s-INT8-ConvRot) |

Select the model and `int8` preset. The first run downloads its complete bundle,
including text encoders, tokenizers, video/audio VAEs and vocoder:

```bash
just generate 'A woman turns toward the camera and says <S>Hello!<E>' --configs h100 pro int8
just generate 'A woman turns toward the camera and says <S>Hello!<E>' --configs h100 pro-distill int8
```

Use `rtx-5090` instead of `h100` for RTX 5090.

The shared `int8` preset selects ConvRot weights and Kitchen INT8 attention.
Sampler, compile, cache, beautifier and offload are inherited from the other
presets: H100 uses module offload, RTX 5090 uses block offload. All components
come from the selected INT8 repository; the original BF16 transformer is not
downloaded. Inference does not convert weights.

To use a downloaded bundle, set `paths.dit` to the absolute path of its
`transformer/diffusion_pytorch_model.safetensors` in the full configuration.
Relative component paths resolve within that bundle. A standalone transformer
file is also supported, with the remaining components from the original model.
Weight quantization and attention can be selected independently:

```yaml
quantization:
  method: int8_convrot
attention:
  engine: kitchen_int8
```

The default `quantization.method` is `none`; ordinary floating checkpoints do
not require Kitchen. Distilled models keep PiFlow sampling. Explicit INT8
selection fails on missing or unsupported kernels instead of silently changing
the backend. Other attention engines keep their existing behavior.

## Checkpoints and precision

Use an artifact prepared from the matching original Kandinsky transformer.
The supported community schema stores `weight`, FP32 `weight_scale` and a
`comfy_quant` marker with `format: int8_tensorwise`, `convrot: true`, and a
rotation group of 256, 64 or 16. Both native Comfy and Diffusers module names
are recognized and strictly checked against the configured model.

Only attention/FFN projections are quantized by our preparation recipe.
**Our prepared checkpoints keep modulation's original dtype and bytes.**
FP32 remains FP32; BF16/FP16 remain BF16/FP16. The existing modulation arithmetic
is unchanged. The ordinary floating-checkpoint loader retains its existing
FP32-to-BF16 conversion behavior.

Community files with INT8 ConvRot modulation are also accepted: their modulation
weights are decoded to FP32 once during loading so the existing `F.linear`
computation can use them. This retains the approximation in those files; it
cannot recover the original pre-quantization values. Attention/FFN weights stay
INT8 and run through the integer kernels. Not every INT8 checkpoint is
interchangeable with this format. Text encoders, VAEs and the vocoder retain
their original weights and configurations; the converter is preparation tooling, not a public
generation command or an inference-time conversion step.

## Runtime compatibility

- A supported NVIDIA CUDA GPU and the binary Kitchen CUDA backend are required.
  CPU generation and missing native backends fail explicitly.
- `none`, `module` and bounded `block` offload support the ordinary INT8 buffers.
  Use `block` when the transformer cannot remain resident on your GPU.
- Regional `compile.strategy: torch` is optional; its first call compiles.
  AOTI export and existing AOTI packages do not support ConvRot weights, Kitchen
  INT8 attention or selective attention guards; these combinations fail explicitly.
- Changing quantization via `reconfigure` reloads the DiT. Existing cache and
  attention policies are not automatically changed or recalibrated for INT8.
- Quantization changes numerics. Memory savings do not guarantee faster
  generation on every GPU; measure loading, first generation and warm generation
  separately, and inspect both video and audio quality.

# Selective INT8 attention

Kitchen INT8 attention can keep the initial diffusion steps and boundary visual
blocks on FlashAttention 3 while ConvRot Linear remains quantized:

```yaml
attention:
  engine: kitchen_int8
  exact_initial_steps: 1
  exact_boundary_blocks: 6
  exact_engine: flash_attention_3
```

On Pro, blocks 0–5 and 54–59 use FA3 for unmasked attention, including audio
and cross-modal slots. All DiT attention is unquantized on the first sampler step,
including both conditional and unconditional CFG forwards. Interior blocks
6–53 use Kitchen INT8 from the second step. Text-only blocks honor the same
initial-step rule. These guards affect only `kitchen_int8`; defaults are zero.
Masked text attention uses SDPA because the FA3 adapter does not support these
masks. `exact_engine: sdpa` selects SDPA for all protected slots (the default).
Selecting FA3 for active guards requires its package; no automatic backend
substitution is made.

The sampler supplies the step index, so CFG and MagCache forward counts do not
change the policy. A new generation resets the first-step guard. Regional
`torch.compile` specializes exact and INT8 paths; prebuilt AOTI exports cannot
be rebound to this policy. This is configurable protection inspired by the
[Fractalyze showcase](https://huggingface.co/Fractalyze/kandinsky6-rtx5090-showcase),
not a quality guarantee for every model or prompt.
