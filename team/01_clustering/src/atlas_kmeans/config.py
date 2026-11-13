"""Load and merge the experiment configuration.

The configuration file holds the full-mode settings at the top level and a
``modes`` section with overrides (for example ``quick``). The merged result is
saved with every run so each output can be traced to the exact settings.
"""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
from typing import Any

from .paths import DEFAULT_CONFIG

VALID_MODES = ("quick", "full")


class ConfigError(ValueError):
    """Raised when the configuration is missing or inconsistent."""


def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Return ``base`` updated recursively with ``override`` (inputs unchanged)."""
    merged = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = deep_merge(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def load_config(mode: str = "full", path: Path | None = None) -> dict[str, Any]:
    """Load the configuration for ``mode`` and check the settings that matter."""
    if mode not in VALID_MODES:
        raise ConfigError(f"Unknown mode {mode!r}. Use one of {VALID_MODES}.")
    path = path or DEFAULT_CONFIG
    if not path.exists():
        raise ConfigError(f"Configuration file not found: {path}")
    raw = json.loads(path.read_text(encoding="utf-8"))
    modes = raw.pop("modes", {})
    config = deep_merge(raw, modes.get(mode, {}))
    config["mode"] = mode
    validate_config(config)
    return config


def validate_config(config: dict[str, Any]) -> None:
    """Fail early with an actionable message if a setting is unusable."""
    kmeans = config["kmeans"]
    if not kmeans["k_values"] or min(kmeans["k_values"]) < 2:
        raise ConfigError("kmeans.k_values must contain values of at least 2.")
    if len(kmeans["seeds"]) < 2:
        raise ConfigError("At least two seeds are needed to measure seed stability.")
    if kmeans["n_init"] < 1:
        raise ConfigError("kmeans.n_init must be positive.")
    split = config["split"]
    train_end = split["train_years"][1]
    val_start, val_end = split["validation_years"]
    held_start = split["heldout_years"][0]
    if not train_end < val_start <= val_end < held_start:
        raise ConfigError(
            "Split years must be chronological: train < validation < held-out."
        )
    if config["primary_representation"] not in config["representations"]:
        raise ConfigError("primary_representation must name an entry in representations.")


def config_fingerprint(config: dict[str, Any]) -> str:
    """Short, stable hash of the configuration (for cache and label checks)."""
    text = json.dumps(config, sort_keys=True, default=str)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]
