"""Optionlib package config loader.

Loads ``config.yaml`` from this package directory and exposes the parsed
mapping as ``config``. Callers should prefer ``defaults`` for typed constants
and getters rather than reading raw keys ad hoc.
"""

from pathlib import Path
from typing import Any, Dict

import yaml

_CONFIG_PATH = Path(__file__).resolve().parent / "config.yaml"


def load_config() -> Dict[str, Any]:
    """Load optionlib defaults from the package-local YAML file.

    Returns:
        Configuration dictionary parsed from ``config.yaml`` beside this module.
    """
    with open(_CONFIG_PATH, mode="r", encoding="utf-8") as file:
        _config = yaml.safe_load(file)
    return _config


config = load_config()
