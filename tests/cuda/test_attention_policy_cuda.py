"""Compiled protected steps must execute the exact backend, then INT8."""
import importlib.util

import pytest
import torch

from kandinsky.runtime.kernels import SelfAttentionEngine, rebind_attention, set_attention_step
from kandinsky.runtime.kernels.flash_attention_3 import flash_attention_3

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or importlib.util.find_spec("comfy_kitchen") is None,
    reason="CUDA and optional Kitchen are required",
)


@torch.no_grad()
@pytest.mark.parametrize("exact_engine", ["sdpa", "flash_attention_3"])
def test_compiled_policy_switches_exact_int8_and_resets(exact_engine):
    if exact_engine == "flash_attention_3" and flash_attention_3 is None:
        pytest.skip("FA3 package not installed")
    class Slot(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.attn = SelfAttentionEngine("kitchen_int8")

        def forward(self, q):
            return self.attn.get_attention()(q, q, q)

    slot = Slot()
    rebind_attention(slot, "kitchen_int8", exact_initial_steps=1, exact_engine=exact_engine)
    compiled = torch.compile(slot.forward, fullgraph=True)
    q = torch.randn(1, 257, 2, 128, device="cuda", dtype=torch.bfloat16)
    set_attention_step(slot, 0)
    exact = compiled(q)
    set_attention_step(slot, 1)
    from torch.profiler import ProfilerActivity, profile
    with profile(activities=[ProfilerActivity.CPU]) as trace:
        quantized = compiled(q)
    assert any("comfy_kitchen::int8_attention" in event.key for event in trace.key_averages())
    set_attention_step(slot, 0)
    reset = compiled(q)
    torch.testing.assert_close(reset, exact, rtol=0, atol=0)
    assert torch.isfinite(quantized).all()
