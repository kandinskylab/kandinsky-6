"""The common INT8 preset selects weights/kernels and inherits device residency."""

import pytest
from pydantic import ValidationError
from safetensors.torch import save_file

from kandinsky.core.components.dit import DiffusionTransformer3D
from kandinsky.pipeline.config import load_config
from kandinsky.pipeline.factory import bind_checkpoint_paths, create_bare_dit
from kandinsky.runtime.quantize.config import DiTQuantizationConfig
from kandinsky.runtime.quantize.convert import convert_int8_checkpoint
from kandinsky.runtime.quantize.int8_convrot import Int8ConvRotLinear
from tests.unit.test_int8_pipeline import tiny_config


@pytest.fixture(autouse=True)
def forbid_model_downloads(monkeypatch):
    def fail(*args, **kwargs):
        pytest.fail("unit path binding must not download model weights")

    monkeypatch.setattr("kandinsky.pipeline.factory.ensure_checkpoint", fail)


@pytest.mark.parametrize("device,offload", [("h100", "module"), ("rtx-5090", "block")])
@pytest.mark.parametrize("model", ["pro", "pro-distill", "lite", "lite-distill"])
def test_common_preset_changes_only_checkpoint_quantization_and_attention(
    device, offload, model
):
    original = load_config([device, model]).model_dump()
    actual = load_config([device, model, "int8"]).model_dump()
    assert actual["paths"]["dit"] == "auto"
    assert actual["quantization"]["method"] == "int8_convrot"
    assert actual["attention"]["engine"] == "kitchen_int8"
    assert actual["offload"]["strategy"] == offload
    actual["paths"]["dit"] = original["paths"]["dit"]
    actual["quantization"] = original["quantization"]
    actual["attention"]["engine"] = original["attention"]["engine"]
    assert actual == original


def test_common_preset_keeps_device_default_distilled_model():
    actual = load_config(["h100", "int8"])
    assert actual.checkpoint == "pro-distill"
    assert actual.piflow.enabled and actual.generation.num_steps == 10
    assert actual.paths.qwen == "text_encoder"
    assert actual.paths.dit == "auto"


def auto_config():
    cfg = tiny_config()
    return cfg.model_copy(
        update={
            "checkpoint": "pro",
            "paths": cfg.paths.model_copy(
                update={
                    "dit": "auto",
                    "qwen": "/unused/qwen",
                    "clip": "/unused/clip",
                    "vae": "/unused/vae",
                }
            ),
            "quantization": DiTQuantizationConfig(method="int8_convrot"),
        }
    )


def test_auto_path_loads_prepared_weights_through_regular_quantized_factory(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("KANDINSKY_HOME", str(tmp_path))
    cfg = auto_config()
    original = DiffusionTransformer3D(**cfg.dit.model_dump(), attention_engine="sdpa")
    save_file(original.state_dict(), tmp_path / "source.safetensors")
    target = tmp_path / "weights/int8_convrot/pro/diffusion_pytorch_model.safetensors"
    target.parent.mkdir(parents=True)
    convert_int8_checkpoint(tmp_path / "source.safetensors", target)
    bound = bind_checkpoint_paths(cfg)
    assert bound.paths.dit == str(target)
    loaded = create_bare_dit(bound, "cpu", "sdpa")
    assert any(isinstance(layer, Int8ConvRotLinear) for layer in loaded.modules())


def test_missing_auto_weights_fail_before_downloading_floating_checkpoint(
    tmp_path, monkeypatch
):
    from kandinsky.pipeline import factory

    monkeypatch.setenv("KANDINSKY_HOME", str(tmp_path))

    def must_not_download(*args, **kwargs):
        pytest.fail(
            "missing prepared INT8 weights must fail before downloading the base checkpoint"
        )

    monkeypatch.setattr(factory, "ensure_checkpoint", must_not_download)
    with pytest.raises(FileNotFoundError, match="int8_convrot/lite"):
        bind_checkpoint_paths(auto_config().model_copy(update={"checkpoint": "lite"}))


def test_auto_is_not_valid_for_floating_checkpoint():
    cfg = tiny_config().model_dump()
    cfg["paths"]["dit"] = "auto"
    with pytest.raises(ValidationError, match="auto.*int8_convrot"):
        type(tiny_config()).model_validate(cfg)


def test_auto_pretrain_does_not_silently_pick_sft_weights(tmp_path, monkeypatch):
    monkeypatch.setenv("KANDINSKY_HOME", str(tmp_path))
    with pytest.raises(ValueError, match="prepared|supported"):
        bind_checkpoint_paths(
            auto_config().model_copy(update={"checkpoint": "pro-pretrain"})
        )


def test_explicit_local_checkpoint_remains_authoritative(tmp_path):
    path = tmp_path / "my-int8.safetensors"
    path.touch()
    cfg = auto_config()
    cfg = cfg.model_copy(
        update={"paths": cfg.paths.model_copy(update={"dit": str(path)})}
    )
    assert bind_checkpoint_paths(cfg).paths.dit == str(path)


def test_relative_kandinsky_home_does_not_rebase_prepared_weights_under_hf(
    tmp_path, monkeypatch
):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("KANDINSKY_HOME", "cache")
    target = (
        tmp_path / "cache/weights/int8_convrot/pro/diffusion_pytorch_model.safetensors"
    )
    target.parent.mkdir(parents=True)
    target.touch()
    assert bind_checkpoint_paths(auto_config()).paths.dit == str(target)


@pytest.mark.parametrize("model", ["pro", "pro-distill", "lite", "lite-distill"])
def test_partial_path_config_expands_explicit_dit_module(tmp_path, model):
    import yaml

    path = tmp_path / "int8.yaml"
    raw = {
        "checkpoint": model,
        "dit": "transformer_pro" if model.startswith("pro") else "transformer_lite",
        "paths": {"dit": "auto"},
        "quantization": {"method": "int8_convrot"},
    }
    if model.endswith("distill"):
        raw["dit_overrides"] = {"out_visual_dim": 160, "out_audio_dim": 400}
    path.write_text(yaml.safe_dump(raw))
    actual = load_config(path)
    original = load_config([model])
    assert actual.dit == original.dit
    assert actual.piflow == original.piflow
    assert actual.generation == original.generation
    assert actual.paths.dit == "auto"
    assert actual.paths.qwen == original.paths.qwen


def test_reconfigure_accepts_unbound_auto_config_object(tmp_path, monkeypatch):
    import torch
    from kandinsky.pipeline.pipeline import Kandinsky6Pipeline
    from kandinsky.pipeline.reconfigure import reconfigure, remember

    monkeypatch.setenv("KANDINSKY_HOME", str(tmp_path))
    cfg = auto_config()
    original = DiffusionTransformer3D(**cfg.dit.model_dump(), attention_engine="sdpa")
    save_file(original.state_dict(), tmp_path / "source.safetensors")
    target = tmp_path / "weights/int8_convrot/pro/diffusion_pytorch_model.safetensors"
    target.parent.mkdir(parents=True)
    convert_int8_checkpoint(tmp_path / "source.safetensors", target)
    previous = cfg.model_copy(
        update={
            "paths": cfg.paths.model_copy(
                update={"dit": str(tmp_path / "source.safetensors")}
            ),
            "quantization": DiTQuantizationConfig(),
        }
    )
    pipe = Kandinsky6Pipeline(
        dit=original,
        text_embedder=torch.nn.Linear(1, 1),
        vae=torch.nn.Linear(1, 1),
        device=torch.device("cpu"),
    )
    remember(
        pipe,
        previous,
        attention_engine="sdpa",
        cache_mode="none",
        offload_strategy="none",
    )
    # This test loads real INT8 tensors on CPU without executing CUDA kernels.
    monkeypatch.setattr(
        "kandinsky.runtime.quantize.int8_convrot.require_int8_runtime", lambda _: None
    )
    reconfigure(pipe, cfg, attention_engine="sdpa")
    assert pipe.config.paths.dit == str(target)
    assert any(isinstance(m, Int8ConvRotLinear) for m in pipe.raw_dit.modules())
