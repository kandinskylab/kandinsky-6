"""Quantization is a weight-loading policy, not another sampling pipeline."""

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from pydantic import ValidationError
from safetensors.torch import save_file

from kandinsky.core.components.dit import DiffusionTransformer3D
from kandinsky.pipeline.config import DiTConfig, PathsConfig, PipelineConfig
from kandinsky.pipeline.factory import create_bare_dit
from kandinsky.pipeline.reconfigure import _dit_needs_reload
from kandinsky.runtime.profile import _effective_run
from kandinsky.runtime.quantize.config import DiTQuantizationConfig
from kandinsky.runtime.quantize.convert import convert_int8_checkpoint
from kandinsky.runtime.quantize.int8_convrot import Int8ConvRotLinear


def tiny_config():
    return PipelineConfig(
        paths=PathsConfig(dit="unused", qwen="unused", clip="unused", vae="unused"),
        dit=DiTConfig(
            in_visual_dim=4, out_visual_dim=4, in_audio_dim=4, out_audio_dim=4,
            in_text_dim=8, in_text_dim2=8, model_dim=64, model_dim_a=32,
            time_dim=32, time_dim_a=32, ff_dim=128, ff_dim_a=64,
            num_text_blocks=1, num_visual_blocks=1, axes_dims=(16, 24, 24),
            axes_dims_a=(8, 12, 12), is_multimodal=True,
        ),
    )


def test_default_config_does_not_enable_quantization():
    config = tiny_config()
    assert getattr(config, "quantization", None) is not None, "DiT quantization config is missing"
    assert config.quantization.method == "none"


def test_changing_quantization_requires_reloading_dit():
    previous = tiny_config()
    current = previous.model_copy(update={"quantization": DiTQuantizationConfig(method="int8_convrot")})
    assert _dit_needs_reload(previous, current)
    assert not _dit_needs_reload(current, current)


def test_quantized_dit_cannot_bind_a_bf16_aoti_export():
    raw = tiny_config().model_dump()
    raw["quantization"] = {"method": "int8_convrot"}
    raw["paths"]["dit_export"] = "bf16.pt2"
    with pytest.raises(ValidationError, match="AOTI|dit_export"):
        PipelineConfig.model_validate(raw)


def test_profile_reports_quantization_mode_and_kernel_backend():
    config = tiny_config().model_copy(update={"quantization": DiTQuantizationConfig(method="int8_convrot")})
    result = _effective_run(SimpleNamespace(config=config), {}, None)
    assert result.get("dit_quantization") == "int8_convrot"
    assert result.get("quantization_backend") == "comfy_kitchen.cuda"


def test_factory_loads_quantized_layers_and_keeps_original_modulation_dtype(tmp_path):
    config = tiny_config()
    model = DiffusionTransformer3D(**config.dit.model_dump(), attention_engine="sdpa")
    tensors = {k: v.detach().clone() for k, v in model.state_dict().items()}
    modulation = {k: v.clone() for k, v in tensors.items() if "modulation" in k}
    source, destination = tmp_path / "source.safetensors", tmp_path / "int8.safetensors"
    save_file(tensors, source)
    convert_int8_checkpoint(source, destination)
    config = config.model_copy(update={
        "paths": config.paths.model_copy(update={"dit": str(destination)}),
        "quantization": DiTQuantizationConfig(method="int8_convrot"),
    })
    result = create_bare_dit(config, "cpu", "sdpa")
    assert any(isinstance(m, Int8ConvRotLinear) for m in result.modules())
    actual = result.state_dict()
    for key, original in modulation.items():
        assert actual[key].dtype == original.dtype
        assert torch.equal(actual[key], original)
    assert all(t.device.type != "meta" for t in result.buffers())


def test_regular_bf16_factory_path_remains_available(tmp_path):
    config = tiny_config()
    model = DiffusionTransformer3D(**config.dit.model_dump(), attention_engine="sdpa")
    path = Path(tmp_path) / "bf16.safetensors"
    save_file(model.state_dict(), path)
    config = config.model_copy(update={"paths": config.paths.model_copy(update={"dit": str(path)})})
    loaded = create_bare_dit(config, "cpu", "sdpa")
    assert not any(isinstance(m, Int8ConvRotLinear) for m in loaded.modules())
    assert all(t.device.type != "meta" for t in loaded.buffers())


def test_cpu_int8_generation_is_rejected_before_weight_download(monkeypatch):
    from kandinsky.pipeline import factory

    config = tiny_config().model_copy(update={"quantization": DiTQuantizationConfig(method="int8_convrot")})

    def must_not_download(_config):
        pytest.fail("INT8 CPU generation must fail before binding/downloading weights")

    monkeypatch.setattr(factory, "bind_checkpoint_paths", must_not_download)
    with pytest.raises(RuntimeError, match="CUDA"):
        factory._build_pipeline(config, "cpu", "sdpa")


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
def test_floating_loader_keeps_legacy_dtype_conversion(tmp_path, dtype):
    from kandinsky.runtime.weights import load_bf16_checkpoint

    model = torch.nn.Module()
    model.modulation = torch.nn.Linear(16, 32)
    values = {
        "modulation.weight": torch.full((32, 16), 0.1234567, dtype=dtype),
        "modulation.bias": torch.full((32,), -0.2345678, dtype=dtype),
    }
    path = tmp_path / "floating.safetensors"
    save_file(values, path)
    load_bf16_checkpoint(model, str(path))
    expected_dtype = torch.bfloat16 if dtype == torch.float32 else dtype
    assert model.modulation.weight.dtype == expected_dtype
    assert model.modulation.bias.dtype == expected_dtype
    assert torch.equal(model.modulation.weight, values["modulation.weight"].to(expected_dtype))
    assert torch.equal(model.modulation.bias, values["modulation.bias"].to(expected_dtype))


def test_kitchen_attention_cannot_relabel_a_floating_aoti_artifact():
    raw = tiny_config().model_dump()
    raw['paths']['dit_export'] = 'floating.pt2'
    raw['attention']['engine'] = 'kitchen_int8'
    with pytest.raises(ValidationError, match='AOTI'):
        PipelineConfig.model_validate(raw)


@pytest.mark.parametrize('entrypoint', ['factory', 'reconfigure'])
def test_attention_override_rejects_aoti_before_loading_or_mutating(entrypoint, monkeypatch):
    from kandinsky.pipeline import factory
    from kandinsky.pipeline.reconfigure import reconfigure

    cfg = tiny_config()
    cfg = cfg.model_copy(update={'paths':cfg.paths.model_copy(update={'dit_export':'floating.pt2'})})
    if entrypoint == 'factory':
        def no_download(_cfg):
            pytest.fail('incompatible AOTI request must fail before weight binding')
        monkeypatch.setattr(factory, 'bind_checkpoint_paths', no_download)
        with pytest.raises(ValueError, match='AOTI'):
            factory._build_pipeline(cfg, 'cpu', 'kitchen_int8')
    else:
        with pytest.raises(ValueError, match='AOTI'):
            reconfigure(SimpleNamespace(), cfg, attention_engine='kitchen_int8')


@pytest.mark.parametrize('variant', ['weights', 'attention', 'guards'])
def test_export_rejects_unrepresentable_int8_policy_before_download(variant, monkeypatch):
    import kandinsky.cli as cli
    from kandinsky.pipeline import factory

    cfg = tiny_config()
    if variant == 'weights':
        cfg=cfg.model_copy(update={'quantization':DiTQuantizationConfig(method='int8_convrot')})
    elif variant == 'attention':
        cfg=cfg.model_copy(update={'attention':cfg.attention.model_copy(update={'engine':'kitchen_int8'})})
    else:
        cfg=cfg.model_copy(update={'attention':cfg.attention.model_copy(update={'engine':'kitchen_int8','exact_initial_steps':1})})
    monkeypatch.setattr(cli, '_resolve_config_spec', lambda *a: 'unused')
    monkeypatch.setattr('kandinsky.pipeline.config.load_config', lambda *a: cfg)
    def no_download(_cfg):
        pytest.fail('unsupported AOTI export must fail before downloading weights')
    monkeypatch.setattr(factory, 'bind_checkpoint_paths', no_download)
    with pytest.raises(ValueError, match='AOTI'):
        cli.export()


@pytest.mark.parametrize('device', ['cpu', 'cuda'])
def test_reconfigure_rejects_unusable_int8_before_replacing_working_dit(device, monkeypatch):
    from kandinsky.pipeline.reconfigure import reconfigure
    from kandinsky.runtime.quantize import int8_convrot

    from kandinsky.pipeline.pipeline import Kandinsky6Pipeline
    from kandinsky.pipeline.reconfigure import remember
    from kandinsky.pipeline import factory

    previous = tiny_config()
    original = DiffusionTransformer3D(**previous.dit.model_dump(), attention_engine='sdpa')
    pipe = Kandinsky6Pipeline(dit=original, text_embedder=torch.nn.Linear(1, 1),
                             vae=torch.nn.Linear(1, 1), device=torch.device(device))
    remember(pipe, previous, attention_engine='sdpa', cache_mode='none', offload_strategy='none')
    cfg=previous.model_copy(update={'quantization':DiTQuantizationConfig(method='int8_convrot')})
    def must_not_reload(*args, **kwargs):
        pytest.fail('unusable backend must be rejected before loading replacement weights')
    monkeypatch.setattr(factory, 'create_bare_dit', must_not_reload)
    if device=='cuda':
        def no_kitchen():
            raise RuntimeError('INT8 backend unavailable')
        monkeypatch.setattr(int8_convrot,'kitchen',no_kitchen)
    with pytest.raises(RuntimeError,match='CUDA|INT8'):
        reconfigure(pipe,cfg)
    assert pipe.dit is original
