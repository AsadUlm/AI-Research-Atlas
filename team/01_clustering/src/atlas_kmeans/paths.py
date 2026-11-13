"""Locations of the repository, this workspace and default configuration."""

from __future__ import annotations

import sys
from pathlib import Path

PACKAGE_DIR = Path(__file__).resolve().parent
WORKSPACE_DIR = PACKAGE_DIR.parents[1]  # team/01_clustering
REPO_ROOT = WORKSPACE_DIR.parents[1]
CONFIG_DIR = WORKSPACE_DIR / "config"
DEFAULT_CONFIG = CONFIG_DIR / "default.json"
CLUSTER_LABELS_FILE = CONFIG_DIR / "cluster_labels.json"


def resolve(path: str | Path) -> Path:
    """Resolve a path from the configuration relative to the repository root."""
    candidate = Path(path)
    return candidate if candidate.is_absolute() else REPO_ROOT / candidate


def ensure_repo_on_path() -> None:
    """Make ``src.shared`` importable (shared, read-only project helpers)."""
    root = str(REPO_ROOT)
    if root not in sys.path:
        sys.path.append(root)
