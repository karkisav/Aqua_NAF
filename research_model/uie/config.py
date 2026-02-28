"""
Configuration management for training pipeline.

Features:
- YAML-based configuration with dot notation access
- CLI argument overrides
- Automatic device detection
- Flat dict export for logging
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, Optional

import torch
import yaml

logger = logging.getLogger(__name__)


class Config:
    """
    Hierarchical configuration with dot notation access.

    Usage:
        cfg = Config({'model': {'name': 'unet', 'channels': 32}})
        print(cfg.model.name)  # 'unet'
        print(cfg.model.channels)  # 32
        print(cfg.get('model.name'))  # 'unet'
        print(cfg.get('missing.key', 'default'))  # 'default'
    """

    def __init__(self, config_dict: Dict[str, Any]):
        for key, value in config_dict.items():
            if isinstance(value, dict):
                setattr(self, key, Config(value))
            else:
                setattr(self, key, value)

    def __repr__(self) -> str:
        return f"Config({self.to_dict()})"

    def __contains__(self, key: str) -> bool:
        return hasattr(self, key)

    def get(self, key: str, default: Any = None) -> Any:
        """Get a value by dot-separated key path with optional default."""
        parts = key.split(".")
        node: Any = self
        for part in parts:
            if isinstance(node, Config) and hasattr(node, part):
                node = getattr(node, part)
            else:
                return default
        return node
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert back to nested dictionary."""
        result = {}
        for key, value in self.__dict__.items():
            result[key] = value.to_dict() if isinstance(value, Config) else value
        return result
    
    def flat_dict(self) -> Dict[str, Any]:
        """Flatten to single-level dict (for logging)."""
        result = {}
        for key, value in self.__dict__.items():
            if isinstance(value, Config):
                for sub_key, sub_value in value.flat_dict().items():
                    result[f"{key}.{sub_key}"] = sub_value
            else:
                result[key] = value
        return result


def load_config(config_path: str, overrides: Optional[Dict[str, Any]] = None) -> Config:
    """
    Load configuration from YAML file.
    
    Args:
        config_path: Path to YAML config file
        overrides: Flat dict of overrides (e.g., {'training.lr': 1e-3})
    
    Returns:
        Config object with dot notation access
    """
    with open(config_path, 'r') as f:
        config_dict = yaml.safe_load(f)
    
    # Apply CLI overrides
    if overrides:
        _apply_overrides(config_dict, overrides)
    
    # Auto-detect device
    if config_dict.get('device') is None:
        config_dict['device'] = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    return Config(config_dict)


def _apply_overrides(config_dict: Dict, overrides: Dict[str, Any]) -> None:
    """Apply flat key overrides to nested config dict."""
    for key, value in overrides.items():
        if value is None:
            continue
        
        keys = key.split('.')
        target = config_dict
        
        # Navigate to parent
        for k in keys[:-1]:
            if k not in target:
                target[k] = {}
            target = target[k]
        
        # Set value
        target[keys[-1]] = value
