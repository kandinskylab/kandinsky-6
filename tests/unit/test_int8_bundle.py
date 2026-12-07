"""Complete quantized snapshots provide every component without fetching the BF16 DiT."""

import pytest

from kandinsky.pipeline.config import load_config
from kandinsky.pipeline.factory import bind_checkpoint_paths
from kandinsky.runtime import weights


def snapshot(root):
    for name in (
        *weights._COMPONENT_FILES,
        "text_encoder/model.safetensors",
        "model_index.json",
        "transformer/config.json",
        "vae/config.json",
        "audio_vae/config.json",
        "vocoder/config.json",
        "text_encoder/config.json",
        "text_encoder/preprocessor_config.json",
        "text_encoder/tokenizer.json",
        "text_encoder/tokenizer_config.json",
        "text_encoder_2/config.json",
        "tokenizer_2/tokenizer.json",
        "tokenizer_2/tokenizer_config.json",
        "scheduler/scheduler_config.json",
    ):
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
    return root


@pytest.mark.parametrize("model", ["pro", "pro-distill"])
def test_auto_bundle_binds_all_components_without_original_snapshot(
    tmp_path, monkeypatch, model
):
    monkeypatch.setenv("KANDINSKY_HOME", str(tmp_path / "cache"))
    root = snapshot(tmp_path / "full")

    def prepared(name, **kwargs):
        assert name == model
        return root

    def no_base(*args, **kwargs):
        pytest.fail("complete INT8 bundle must not download the original checkpoint")

    monkeypatch.setattr(weights, "ensure_int8_checkpoint", prepared, raising=False)
    monkeypatch.setattr("kandinsky.pipeline.factory.ensure_checkpoint", no_base)
    bound = bind_checkpoint_paths(load_config(["h100", model, "int8"]))
    assert bound.paths.dit == str(
        root / "transformer/diffusion_pytorch_model.safetensors"
    )
    assert bound.paths.vae == str(root / "vae")
    assert bound.paths.qwen == str(root / "text_encoder")
    assert bound.paths.clip == str(root / "text_encoder_2")
    assert bound.audio_vae.tod_vae_ckpt == str(root / "audio_vae")
    assert bound.vocoder.ckpt == str(root / "vocoder")
    assert bound.generation.num_steps == (10 if model == "pro-distill" else 50)


def test_hub_symlink_keeps_snapshot_component_root(tmp_path, monkeypatch):
    monkeypatch.setenv("KANDINSKY_HOME", str(tmp_path / "cache"))
    root = snapshot(tmp_path / "full")
    blob = tmp_path / "blob"
    blob.touch()
    transformer = root / "transformer/diffusion_pytorch_model.safetensors"
    transformer.unlink()
    transformer.symlink_to(blob)
    monkeypatch.setattr(weights, "ensure_int8_checkpoint", lambda _: root)
    monkeypatch.setattr(
        "kandinsky.pipeline.factory.ensure_checkpoint",
        lambda _: pytest.fail("Hub symlink must retain its quantized bundle root"),
    )
    bound = bind_checkpoint_paths(load_config(["h100", "pro", "int8"]))
    assert bound.paths.dit == str(transformer)
    assert bound.paths.qwen == str(root / "text_encoder")


@pytest.mark.parametrize(
    "missing",
    ["model_index.json", "text_encoder/config.json", "tokenizer_2/tokenizer.json"],
)
def test_partial_bundle_resumes_missing_metadata(tmp_path, monkeypatch, missing):
    root = snapshot(tmp_path / "partial")
    (root / missing).unlink()
    calls = []

    def download(**kwargs):
        calls.append(kwargs)
        if not kwargs.get("local_files_only"):
            (root / missing).touch()
        return str(root)

    monkeypatch.setattr(weights, "snapshot_download", download)
    monkeypatch.setattr(weights, "_require_download_space", lambda *a: None)
    assert weights.ensure_int8_checkpoint("pro", cache_dir=tmp_path / "cache") == root
    assert len(calls) == 2
    assert calls[0]["local_files_only"] is True
    assert "local_files_only" not in calls[1]
    assert (root / missing).is_file()


def test_explicit_bundle_keeps_explicit_component_override(tmp_path, monkeypatch):
    root = snapshot(tmp_path / "full")
    cfg = load_config(["h100", "pro", "int8"])
    cfg = cfg.model_copy(
        update={
            "paths": cfg.paths.model_copy(
                update={
                    "dit": str(
                        root / "transformer/diffusion_pytorch_model.safetensors"
                    ),
                    "qwen": str(tmp_path / "custom-qwen"),
                }
            )
        }
    )
    monkeypatch.setattr(
        "kandinsky.pipeline.factory.ensure_checkpoint",
        lambda _: pytest.fail("no base download"),
    )
    bound = bind_checkpoint_paths(cfg)
    assert bound.paths.qwen == str(tmp_path / "custom-qwen")
    assert bound.paths.vae == str(root / "vae")
    assert bound.audio_vae.tod_vae_ckpt == str(root / "audio_vae")


def test_legacy_transformer_file_keeps_original_component_source(tmp_path, monkeypatch):
    monkeypatch.setenv("KANDINSKY_HOME", str(tmp_path))
    old = tmp_path / "weights/int8_convrot/pro/diffusion_pytorch_model.safetensors"
    old.parent.mkdir(parents=True)
    old.touch()
    original = snapshot(tmp_path / "original")
    monkeypatch.setattr(
        "kandinsky.pipeline.factory.ensure_checkpoint", lambda name: original
    )
    bound = bind_checkpoint_paths(load_config(["h100", "pro", "int8"]))
    assert bound.paths.dit == str(old)
    assert bound.paths.vae == str(original / "vae")


@pytest.mark.parametrize(
    "model,repo",
    [
        ("pro", "kandinskylab/Kandinsky-6.0-Pro-5s-INT8-ConvRot"),
        ("pro-distill", "kandinskylab/Kandinsky-6.0-Pro-distill-5s-INT8-ConvRot"),
    ],
)
def test_published_bundle_download_reuses_complete_snapshot(
    tmp_path, monkeypatch, model, repo
):
    monkeypatch.setenv("KANDINSKY_HOME", str(tmp_path / "cache"))
    root = snapshot(tmp_path / "full")
    calls = []

    def download(**kwargs):
        calls.append(kwargs)
        return str(root)

    monkeypatch.setattr(weights, "snapshot_download", download)
    result = weights.ensure_int8_checkpoint(model)
    assert result == root
    assert calls == [
        {
            "repo_id": repo,
            "cache_dir": str(tmp_path / "cache/weights"),
            "revision": "main",
            "local_files_only": True,
        }
    ]
