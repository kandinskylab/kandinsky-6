"""Optional DiT quantization; the text encoder has its own NF4 policy."""

from typing import Literal

from ..base import ConfigModel


class DiTQuantizationConfig(ConfigModel):
    method: Literal["none", "int8_convrot"] = "none"
