"""Evaluate historical rankings against later (held-out) citations.

The design is fixed in team/03_pagerank/evaluation_protocol.md, which was
committed before any NLP-census ranking was computed. In short:

- Ranked set: the nodes of a cutoff snapshot (e.g. 2023-12-31). Scores use only
  edges inside that snapshot.
- Outcome: number of distinct citing works published in the held-out years
  (2024-2025) that cite the node, from ``heldout_reference_edges.csv``. Nodes
  with no held-out citation get 0 (left join on the complete node set).
- Measures per ranking: Spearman and Kendall tau-b with the outcome,
  Precision@K against the top 1% by outcome, and NDCG@K with the outcome as
  gain. Ties in a ranking are broken by node order (node-file order), the same
  rule for every ranking (``evaluation.top_k``).
- Uncertainty: paired bootstrap over nodes of the difference between two
  rankings (fixed seed).
- Awards: hits of award papers in the top K, their median ordinal rank, and
  their median rank percentile within their own publication year.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd

import evaluation as ev

HELDOUT_YEARS = (2024, 2025)
RELEVANT_SHARE = 0.01
K_VALUES = (10, 100, 1000)
AWARD_K = (100, 1000)
N_BOOTSTRAP = 1000
BOOTSTRAP_SEED = 42
BOOTSTRAP_NDCG_K = 100


# --------------------------------------------------------------------------- outcome

def load_heldout_edges(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, keep_default_na=False, dtype=str,
                       usecols=["citing_paper_id", "cited_paper_id", "citing_year"])


def future_citations(node_ids: np.ndarray, heldout: pd.DataFrame,
                     years: tuple[int, int] = HELDOUT_YEARS) -> np.ndarray:
    """Distinct held-out citing works per node, aligned with ``node_ids`` (0 if none)."""
    citing_year = pd.to_numeric(heldout["citing_year"], errors="coerce")
    edges = heldout.loc[citing_year.between(*years), ["citing_paper_id", "cited_paper_id"]]
    edges = edges[edges["citing_paper_id"] != edges["cited_paper_id"]].drop_duplicates()
    counts = edges["cited_paper_id"].value_counts()
    return counts.reindex(pd.Index(node_ids, dtype=str), fill_value=0).to_numpy(dtype=np.int64)


def relevant_mask(outcome: np.ndarray, share: float = RELEVANT_SHARE) -> np.ndarray:
    """Top ``share`` of nodes by outcome; nodes tied with the last one are included.

    Nodes with outcome 0 are never relevant.
    """
    n = len(outcome)
    if n == 0:
        return np.zeros(0, bool)
    m = max(1, math.ceil(share * n))
    threshold = np.sort(outcome)[::-1][m - 1]
    return (outcome >= threshold) & (outcome > 0)


# --------------------------------------------------------------------------- measures

def precision_at_k(scores: np.ndarray, relevant: np.ndarray, k: int) -> float:
    k = min(k, len(scores))
    if k == 0:
        return float("nan")
    return float(relevant[ev.top_k(scores, k)].sum() / k)


def ndcg_at_k(scores: np.ndarray, gains: np.ndarray, k: int) -> float:
    k = min(k, len(scores))
    if k == 0:
        return float("nan")
    discount = 1.0 / np.log2(np.arange(2, k + 2))
    dcg = float((gains[ev.top_k(scores, k)] * discount).sum())
    idcg = float((np.sort(gains)[::-1][:k] * discount).sum())
    return dcg / idcg if idcg > 0 else float("nan")


def evaluate_rankings(rankings: dict[str, np.ndarray], outcome: np.ndarray,
                      groups: list[tuple[str, np.ndarray]]) -> list[dict]:
    """One row per (group, ranking). The relevant set is recomputed within each group."""
    rows = []
    for group, mask in groups:
        y = outcome[mask]
        relevant = relevant_mask(y)
        for name, scores in rankings.items():
            s = scores[mask]
            row = {"year_group": group, "ranking": name, "n_nodes": int(mask.sum()),
                   "n_with_future_citation": int((y > 0).sum()),
                   "n_relevant": int(relevant.sum()),
                   "spearman": ev.spearman(s, y), "kendall_tau_b": ev.kendall_tau_b(s, y)}
            for k in K_VALUES:
                row[f"precision_at_{k}"] = precision_at_k(s, relevant, k)
            for k in K_VALUES:
                row[f"ndcg_at_{k}"] = ndcg_at_k(s, y, k)
            rows.append(row)
    return rows


def paired_bootstrap(a: np.ndarray, b: np.ndarray, outcome: np.ndarray,
                     n_boot: int = N_BOOTSTRAP, seed: int = BOOTSTRAP_SEED,
                     ndcg_k: int = BOOTSTRAP_NDCG_K) -> pd.DataFrame:
    """Bootstrap (resampling nodes) of measure(a) - measure(b) for Spearman and NDCG@k."""
    rng = np.random.default_rng(seed)
    n = len(outcome)
    diffs = {"spearman": [], f"ndcg_at_{ndcg_k}": []}
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        y = outcome[idx]
        diffs["spearman"].append(ev.spearman(a[idx], y) - ev.spearman(b[idx], y))
        diffs[f"ndcg_at_{ndcg_k}"].append(ndcg_at_k(a[idx], y, ndcg_k) - ndcg_at_k(b[idx], y, ndcg_k))
    point = {"spearman": ev.spearman(a, outcome) - ev.spearman(b, outcome),
             f"ndcg_at_{ndcg_k}": ndcg_at_k(a, outcome, ndcg_k) - ndcg_at_k(b, outcome, ndcg_k)}
    rows = []
    for measure, values in diffs.items():
        v = np.asarray(values, dtype=float)
        rows.append({"measure": measure, "difference": point[measure],
                     "ci_low_2.5": float(np.nanpercentile(v, 2.5)),
                     "ci_high_97.5": float(np.nanpercentile(v, 97.5)),
                     "share_resamples_above_0": float(np.mean(v > 0)),
                     "n_boot": n_boot, "seed": seed})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- awards

def load_awards(path: Path) -> pd.DataFrame:
    """Award list; rows without a matched ``paper_id`` stay in the table as unmatched."""
    awards = pd.read_csv(path, keep_default_na=False, dtype=str)
    missing = {"paper_id", "award_set"} - set(awards.columns)
    if missing:
        raise ValueError(f"award list lacks columns {sorted(missing)}")
    return awards


def ordinal_ranks(scores: np.ndarray) -> np.ndarray:
    """1 = best; ties broken by node order, as in ``evaluation.top_k``."""
    ranks = np.empty(len(scores), dtype=np.int64)
    ranks[ev.top_k(scores, len(scores))] = np.arange(1, len(scores) + 1)
    return ranks


def within_year_percentile(scores: np.ndarray, years: np.ndarray) -> np.ndarray:
    """Ordinal rank within the node's publication year divided by the year's size (0-1, low = best)."""
    out = np.full(len(scores), np.nan)
    for y in np.unique(years[~np.isnan(years)]):
        idx = np.flatnonzero(years == y)
        out[idx] = ordinal_ranks(scores[idx]) / len(idx)
    return out


def award_rows(rankings: dict[str, np.ndarray], node_ids: np.ndarray,
               awards: pd.DataFrame, years: np.ndarray | None = None) -> list[dict]:
    position = pd.Series(np.arange(len(node_ids)), index=pd.Index(node_ids, dtype=str))
    ranks = {name: ordinal_ranks(s) for name, s in rankings.items()}
    pct = ({name: within_year_percentile(s, years) for name, s in rankings.items()}
           if years is not None else {})
    rows = []
    for award_set, group in awards.groupby("award_set", sort=True):
        listed = len(group)
        ids = group.loc[group["paper_id"] != "", "paper_id"].drop_duplicates()
        in_graph = position.reindex(ids).dropna().astype(int).to_numpy()
        for name, r in ranks.items():
            row = {"award_set": award_set, "ranking": name, "papers_listed": listed,
                   "papers_matched": int(len(ids)), "papers_in_graph": int(len(in_graph)),
                   "median_rank": float(np.median(r[in_graph])) if len(in_graph) else float("nan"),
                   "nodes_ranked": int(len(node_ids))}
            for k in AWARD_K:
                row[f"hits_top_{k}"] = int((r[in_graph] <= k).sum())
            if name in pct:
                row["median_within_year_percentile"] = (float(np.nanmedian(pct[name][in_graph]))
                                                        if len(in_graph) else float("nan"))
            rows.append(row)
    return rows
