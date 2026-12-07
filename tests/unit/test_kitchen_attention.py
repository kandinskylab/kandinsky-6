"""Explicit Kitchen selection must survive padded attention and rebinding."""
import builtins
import importlib
import importlib.util

import pytest
import torch

from kandinsky.core.components.dit import (
    MultiheadCrossAttention,
    MultiheadSelfAttentionEnc,
)
from kandinsky.runtime.kernels import (
    AttentionConfig,
    SelfAttentionEngine,
    rebind_attention,
)


def backend():
    name = 'kandinsky.runtime.kernels.kitchen_int8'
    assert importlib.util.find_spec(name) is not None, 'Kitchen INT8 attention adapter is missing'
    return importlib.import_module(name)


def test_explicit_kitchen_engine_is_a_valid_config():
    assert AttentionConfig(engine='kitchen_int8').engine == 'kitchen_int8'
    assert AttentionConfig().engine == 'flash_attention_3'


@pytest.mark.parametrize('layer_type', [MultiheadSelfAttentionEnc, MultiheadCrossAttention])
def test_padded_attention_selects_kitchen_and_rebinds_without_sdpa_fallback(layer_type):
    kernel = backend().kitchen_int8
    layer = layer_type(64, 64, engine='kitchen_int8', text_token_padding=True)
    mask = torch.ones(1, 1, 1, 3, dtype=torch.bool)
    assert layer.attn.get_attention(mask) is kernel
    rebind_attention(layer, 'sdpa')
    from kandinsky.runtime.kernels.sdpa import sdpa
    assert layer.attn.get_attention(mask) is sdpa
    rebind_attention(layer, 'kitchen_int8')
    assert layer.attn.get_attention(mask) is kernel


def test_kitchen_is_optional_and_missing_dependency_fails_explicitly(monkeypatch):
    backend()
    original_import = builtins.__import__

    def without_kitchen(name, *args, **kwargs):
        if name == 'comfy_kitchen':
            raise ImportError('Optional kernel package absent')
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, '__import__', without_kitchen)
    q = torch.ones(1, 3, 1, 64)
    assert SelfAttentionEngine('sdpa').get_attention()(q, q, q).shape == q.shape
    with pytest.raises(RuntimeError, match='--extra int8'):
        SelfAttentionEngine('kitchen_int8').get_attention()(q, q, q)
