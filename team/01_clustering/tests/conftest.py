"""Shared fixtures for the K-Means tests.

ALL DATA HERE IS SYNTHETIC. The documents are generated from three invented
word lists (vision, language, robotics) and are not OpenAlex records. They
exist only to test code behaviour, never to produce research results.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from kmeans_synthetic import make_documents, write_synthetic_project  # noqa: E402


@pytest.fixture
def documents() -> pd.DataFrame:
    return make_documents()


@pytest.fixture
def synthetic_project(tmp_path: Path) -> dict[str, Path]:
    return write_synthetic_project(tmp_path)
