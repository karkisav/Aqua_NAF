"""
Model architectures for underwater image enhancement.

Provides a unified factory function ``get_model`` and re-exports all model classes.

Available models:
- student_unet / student_unet_freq: Full frequency-aware UNet
- student_unet_lite: Lightweight UNet variant
- factorized / factorized_aqua: Ultra-lightweight separable network
- water_nafnet: NAFNet-based restoration backbone (default ~6.4 M)
- water_nafnet_small: Lighter NAFNet variant (~1.1 M)
- water_nafnet_large: Heavier NAFNet variant (~17.1 M)
"""

import torch.nn as nn

from .factorized import FactorizedAquaStudent
from .student_unet import StudentUNetFreq, StudentUNetLite
from .water_nafnet import WaterNAFNet, WaterNAFNetLarge, WaterNAFNetSmall

__all__ = [
    "StudentUNetFreq",
    "StudentUNetLite",
    "FactorizedAquaStudent",
    "WaterNAFNet",
    "WaterNAFNetSmall",
    "WaterNAFNetLarge",
    "get_model",
]

# ============================================================
# Model Registry & Factory
# ============================================================

_MODEL_REGISTRY = {
    # UNet variants
    "student_unet": StudentUNetFreq,
    "student_unet_freq": StudentUNetFreq,
    "student_unet_lite": StudentUNetLite,
    # Factorized variants
    "factorized": FactorizedAquaStudent,
    "factorized_aqua": FactorizedAquaStudent,
    # NAFNet variants
    "water_nafnet": WaterNAFNet,
    "water_nafnet_small": WaterNAFNetSmall,
    "water_nafnet_large": WaterNAFNetLarge,
}


def get_model(name: str, **kwargs) -> nn.Module:
    """
    Factory function to instantiate models by name.

    Args:
        name: Model name (see ``_MODEL_REGISTRY`` for options)
        **kwargs: Additional arguments passed to model constructor
                  (e.g., ``base_channels``, ``in_ch``, ``out_ch``)

    Returns:
        Instantiated model

    Raises:
        ValueError: If model name is not recognised

    Example::

        model = get_model("student_unet", base_channels=32)
        model = get_model("student_unet_lite", base_channels=16)
        model = get_model("water_nafnet")          # default ~6.4M
        model = get_model("water_nafnet_small")    # ~1.1M
    """
    name = name.lower().strip()

    if name not in _MODEL_REGISTRY:
        available = ", ".join(_MODEL_REGISTRY.keys())
        raise ValueError(f"Unknown model: '{name}'. Available models: {available}")

    model_cls = _MODEL_REGISTRY[name]

    # ── Translate common config key "base_channels" ──
    # StudentUNet / Factorized use `base_ch`; WaterNAFNet uses `width`.
    _NAFNET_NAMES = {"water_nafnet", "water_nafnet_small", "water_nafnet_large"}

    if "base_channels" in kwargs:
        bc = kwargs.pop("base_channels")
        if name in _NAFNET_NAMES:
            kwargs.setdefault("width", bc)
        else:
            kwargs["base_ch"] = bc

    return model_cls(**kwargs)
