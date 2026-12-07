"""Converted artifacts retain original modulation bytes, including BF16/FP16."""

import importlib
import importlib.util

import pytest
import torch
from safetensors import safe_open
from safetensors.torch import save_file
from test_int8_checkpoint import MOD, QUERY, small_model


def converter():
    name = "kandinsky.runtime.quantize.convert"
    assert importlib.util.find_spec(name) is not None, "INT8 converter is missing"
    return importlib.import_module(name).convert_int8_checkpoint


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
def test_conversion_preserves_modulation_and_writes_real_int8(tmp_path, dtype):
    model = small_model()
    tensors = {key: value.detach().clone() for key, value in model.state_dict().items()}
    tensors[MOD + ".weight"] = torch.full((32, 16), 0.1234567, dtype=dtype)
    tensors[MOD + ".bias"] = torch.full((32,), -0.2345678, dtype=dtype)
    source, destination = tmp_path / "original.safetensors", tmp_path / "int8.safetensors"
    save_file(tensors, source)
    before = source.read_bytes()
    converter()(source, destination, row_chunk_size=7)
    assert source.read_bytes() == before
    with safe_open(destination, framework="pt") as checkpoint:
        assert checkpoint.get_tensor(QUERY + ".weight").dtype == torch.int8
        scales = checkpoint.get_tensor(QUERY + ".weight_scale")
        assert scales.dtype == torch.float32
        assert torch.isfinite(scales).all() and (scales > 0).all()
        for suffix in ("weight", "bias"):
            actual = checkpoint.get_tensor(MOD + "." + suffix)
            assert actual.dtype == dtype
            assert torch.equal(actual, tensors[MOD + "." + suffix])
    loaded = small_model()
    importlib.import_module("kandinsky.runtime.quantize.checkpoint").load_int8_checkpoint(loaded, destination)
    assert loaded.get_submodule(MOD).weight.dtype == dtype


def test_conversion_refuses_existing_destination(tmp_path):
    source, destination = tmp_path / "source.safetensors", tmp_path / "existing.safetensors"
    save_file(small_model().state_dict(), source)
    destination.write_bytes(b"user-owned artifact")
    with pytest.raises(FileExistsError):
        converter()(source, destination)
    assert destination.read_bytes() == b"user-owned artifact"


def test_conversion_refuses_source_as_destination(tmp_path):
    source = tmp_path / "source.safetensors"
    save_file(small_model().state_dict(), source)
    before = source.read_bytes()
    with pytest.raises(ValueError):
        converter()(source, source)
    assert source.read_bytes() == before


def test_zero_weight_rows_have_valid_scales(tmp_path):
    tensors = small_model().state_dict()
    tensors[QUERY + ".weight"].zero_()
    source, dest = tmp_path / "source.safetensors", tmp_path / "zero.safetensors"
    save_file(tensors, source)
    converter()(source, dest)
    with safe_open(dest, framework="pt") as checkpoint:
        assert checkpoint.get_tensor(QUERY + ".weight").count_nonzero() == 0
        assert (checkpoint.get_tensor(QUERY + ".weight_scale") > 0).all()


def test_non_finite_weight_rejects_without_installing_partial_artifact(tmp_path):
    tensors = small_model().state_dict()
    tensors[QUERY + ".weight"][0, 0] = float("nan")
    source, dest = tmp_path / "source.safetensors", tmp_path / "invalid.safetensors"
    save_file(tensors, source)
    with pytest.raises(ValueError, match="finite"):
        converter()(source, dest)
    assert not dest.exists()


def test_failed_receipt_write_leaves_no_partial_artifact(tmp_path, monkeypatch):
    source, dest = tmp_path / "source.safetensors", tmp_path / "converted.safetensors"
    save_file(small_model().state_dict(), source)
    convert = converter()

    def disk_full(manifest, handle, **kwargs):
        handle.write('{"partial":')
        raise OSError("disk full")

    monkeypatch.setattr(importlib.import_module(convert.__module__).json, "dump", disk_full)
    with pytest.raises(OSError, match="disk full"):
        convert(source, dest)
    assert not dest.exists()
    assert not dest.with_suffix(".safetensors.manifest.json").exists()
    assert sorted(path.name for path in tmp_path.iterdir()) == [source.name]
