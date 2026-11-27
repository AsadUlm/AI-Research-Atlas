"""Read the saved Atlas artifacts with bounded, file-aware caches."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
GENERAL = "atlas-v1.0-20k"
NLP = "atlas-nlp-citation-v1.0"
KMEANS = "team/01_clustering/results"
APRIORI = "team/02_association_rules/results"
PAGERANK = "team/03_pagerank/results/nlp_census_2023"
INTEGRATED = "results/integrated"
NLP_DATA = f"data/processed/{NLP}"
SCORE_COLUMNS = (
    "paper_id",
    "year",
    "in_degree",
    "pagerank_beta_0.85",
    "rank_pagerank",
    "rank_in_degree",
)


class InputError(ValueError):
    """An artifact is missing or does not match the dashboard schema."""


def artifact(relative: str, root: Path) -> tuple[Path, int]:
    path = root / relative
    try:
        return path, path.stat().st_mtime_ns
    except FileNotFoundError as exc:
        action = (
            "Install the NLP citation release using the dashboard README."
            if relative.startswith(NLP_DATA)
            else "Restore the saved artifact from the project checkout."
        )
        raise InputError(f"Missing {relative}. {action}") from exc


def require_columns(columns, expected: tuple[str, ...], path: Path) -> None:
    missing = sorted(set(expected) - set(columns))
    if missing:
        raise InputError(
            f"{path.name} is missing required columns ({', '.join(missing)})."
        )


@st.cache_data(show_spinner=False, max_entries=64)
def _table(path: Path, stamp: int, required: tuple[str, ...]) -> pd.DataFrame:
    data = pd.read_csv(path, keep_default_na=False)
    require_columns(data.columns, required, path)
    return data


def table(relative: str, required: tuple[str, ...], root: Path = ROOT) -> pd.DataFrame:
    path, stamp = artifact(relative, root)
    try:
        return _table(path, stamp, required)
    except (OSError, pd.errors.ParserError, pd.errors.EmptyDataError) as exc:
        raise InputError(f"Cannot read {relative}. Restore the saved CSV.") from exc


@st.cache_data(show_spinner=False, max_entries=32)
def _record(path: Path, stamp: int) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def record(
    relative: str,
    required: tuple[str, ...],
    root: Path = ROOT,
    *,
    version: tuple[str, str] | None = None,
) -> dict:
    path, stamp = artifact(relative, root)
    try:
        data = _record(path, stamp)
    except (OSError, ValueError) as exc:
        raise InputError(f"Cannot read {relative}. Restore the saved JSON.") from exc
    if not isinstance(data, dict):
        raise InputError(f"{relative} must contain a JSON object.")
    require_columns(data, required, path)
    if version is not None:
        field, expected = version
        if data.get(field) != expected:
            raise InputError(f"{relative} must identify dataset {expected}.")
    return data


@st.cache_data(show_spinner=False, max_entries=4)
def _score_sample(path: Path, stamp: int, population: int) -> pd.DataFrame:
    # The artifact is ordered by PageRank. Take its first 150 rows and 1,450 evenly
    # spaced positions among the remainder, with no dense graph or metadata join.
    require_columns(pd.read_csv(path, nrows=0).columns, SCORE_COLUMNS, path)
    first = min(150, population)
    count = min(1450, population - first)
    positions = np.concatenate(
        (np.arange(first), np.linspace(first, population - 1, count, dtype=int))
    )
    selected = []
    offset = 0
    for chunk in pd.read_csv(
        path, usecols=list(SCORE_COLUMNS), chunksize=32_768, keep_default_na=False
    ):
        rows = positions[(positions >= offset) & (positions < offset + len(chunk))]
        if len(rows):
            selected.append(chunk.iloc[rows - offset])
        offset += len(chunk)
    if offset != population or not selected:
        raise InputError(
            f"{path.name} has {offset:,} scores. Expected {population:,} for the strict snapshot."
        )
    return pd.concat(selected, ignore_index=True)


def score_sample(population: int, root: Path = ROOT) -> pd.DataFrame:
    relative = f"{PAGERANK}/pagerank_scores.csv.gz"
    path, stamp = artifact(relative, root)
    try:
        return _score_sample(path, stamp, population)
    except (OSError, pd.errors.ParserError, pd.errors.EmptyDataError) as exc:
        raise InputError(
            f"Cannot read {relative}. Restore the compressed historical scores."
        ) from exc


def filter_rules(
    frame: pd.DataFrame,
    support: float,
    confidence: float,
    lift: float,
    persistent_only: bool,
) -> pd.DataFrame:
    mask = (
        frame.discovery_support.ge(support)
        & frame.discovery_confidence.ge(confidence)
        & frame.discovery_lift.ge(lift)
    )
    if persistent_only:
        mask &= frame.persistent.eq(True)
    return (
        frame.loc[mask]
        .sort_values(
            ["discovery_support", "antecedent", "consequent"],
            ascending=[False, True, True],
        )
        .reset_index(drop=True)
    )
