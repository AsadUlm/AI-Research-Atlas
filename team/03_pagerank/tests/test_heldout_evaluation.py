"""Tests for the held-out evaluation and the pipeline's dataset/title handling.

All fixtures are synthetic: hand-made toy tables and a random graph with a
fixed seed, not project data.
Run from the repo root: python -m pytest team/03_pagerank/tests -q
"""
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC))           # heldout_evaluation imports evaluation


def _load(name):
    spec = importlib.util.spec_from_file_location(f"team3_{name}", SRC / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


he = _load("heldout_evaluation")
pipe = _load("pagerank_pipeline")


def test_future_citations_left_join_distinct_and_years():
    heldout = pd.DataFrame({
        "citing_paper_id": ["X1", "X1", "X2", "X3", "X4", "A"],
        "cited_paper_id":  ["A",  "A",  "A",  "B",  "B",  "A"],
        "citing_year":     ["2024", "2024", "2025", "2023", "2025", "2024"],
    })
    # A: X1 (duplicate counted once) + X2 = 2; self-citation A->A dropped.
    # B: X3 is outside 2024-2025, so only X4. C: no held-out citation -> 0.
    out = he.future_citations(np.array(["A", "B", "C"]), heldout)
    assert out.tolist() == [2, 1, 0]


def test_relevant_mask_top_share_with_ties_and_zeros():
    outcome = np.array([0] * 90 + [1] * 5 + [3, 3, 5, 7, 9])
    assert he.relevant_mask(outcome, 0.01).sum() == 1             # top 1 of 100
    assert he.relevant_mask(outcome, 0.04).tolist()[-5:] == [True, True, True, True, True]  # tie at 3
    assert not he.relevant_mask(np.zeros(50, int)).any()          # zeros never relevant


def test_precision_and_ndcg_hand_checked():
    scores = np.array([0.9, 0.8, 0.7, 0.1])
    gains = np.array([0, 3, 1, 2])
    relevant = gains >= 2
    assert he.precision_at_k(scores, relevant, 2) == 0.5
    dcg = 0 / np.log2(2) + 3 / np.log2(3)
    idcg = 3 / np.log2(2) + 2 / np.log2(3)
    assert he.ndcg_at_k(scores, gains, 2) == pytest.approx(dcg / idcg)
    assert he.ndcg_at_k(gains.astype(float), gains, 4) == pytest.approx(1.0)


def test_bootstrap_is_deterministic_and_signed():
    rng = np.random.default_rng(0)
    y = rng.poisson(3, 500)
    good, noisy = y + rng.normal(0, 0.1, 500), rng.normal(0, 1, 500)
    a = he.paired_bootstrap(good, noisy, y, n_boot=50, seed=7)
    b = he.paired_bootstrap(good, noisy, y, n_boot=50, seed=7)
    pd.testing.assert_frame_equal(a, b)
    spearman = a.set_index("measure").loc["spearman"]
    assert spearman["difference"] > 0 and spearman["ci_low_2.5"] > 0


def test_award_rows_ranks_and_unmatched():
    awards = pd.DataFrame({"paper_id": ["B", "", "Z"], "award_set": ["primary"] * 3})
    rows = he.award_rows({"s": np.array([0.1, 0.9, 0.5])}, np.array(["A", "B", "C"]), awards)
    row = rows[0]
    assert (row["papers_listed"], row["papers_matched"], row["papers_in_graph"]) == (3, 2, 1)
    assert row["median_rank"] == 1 and row["hits_top_100"] == 1


def test_within_year_percentile():
    scores = np.array([0.1, 0.9, 0.5, 0.7])
    years = np.array([2020, 2020, 2021, 2021], dtype=float)
    assert he.within_year_percentile(scores, years).tolist() == [1.0, 0.5, 1.0, 0.5]


@pytest.fixture
def nlp_like_dataset(tmp_path):
    """Synthetic graph laid out like atlas-nlp-citation-v1.0 (manifest, papers, held-out)."""
    rng = np.random.default_rng(42)
    n = 300
    years = rng.integers(2019, 2024, n)
    ids = np.array([f"S{i}" for i in range(n)])
    pd.DataFrame({"paper_id": ids, "year": years,
                  "publication_date": [f"{y}-06-01" for y in years]}).to_csv(tmp_path / "nodes.csv", index=False)
    src, dst = rng.integers(0, n, 1500), rng.integers(0, n, 1500)
    keep = (years[src] >= years[dst]) & (src != dst)
    pd.DataFrame({"citing_paper_id": ids[src[keep]], "cited_paper_id": ids[dst[keep]],
                  "citing_year": years[src[keep]]}).to_csv(tmp_path / "edges.csv", index=False)
    future = rng.integers(0, n, 800)
    pd.DataFrame({"citing_paper_id": [f"F{i}" for i in range(800)], "cited_paper_id": ids[future],
                  "citing_year": rng.integers(2024, 2026, 800)}).to_csv(
        tmp_path / "heldout_reference_edges.csv", index=False)
    pd.DataFrame({"paper_id": ids, "title": [f"Title {i}" for i in range(n)],
                  "primary_topic": "Synthetic"}).to_csv(tmp_path / "papers.csv", index=False)
    (tmp_path / "dataset_manifest.json").write_text(json.dumps({"version": "synthetic-v0"}))
    pd.DataFrame({"paper_id": [ids[0], ""], "award_set": ["primary", "primary"]}).to_csv(
        tmp_path / "awards.csv", index=False)
    return tmp_path


def test_pipeline_uses_local_manifest_titles_and_heldout(nlp_like_dataset):
    d = nlp_like_dataset
    out = d / "out"
    pipe.main(["--graph", "custom", "--name", "synthetic", "--nodes", str(d / "nodes.csv"),
               "--edges", str(d / "edges.csv"), "--awards", str(d / "awards.csv"),
               "--output-dir", str(out)])
    summary = json.loads((out / "run_summary.json").read_text())
    assert summary["dataset_version"] == "synthetic-v0"
    assert summary["heldout"]["eligible_nodes"] == 300
    top = pd.read_csv(out / "top_papers.csv", keep_default_na=False)
    assert top["title"].str.startswith("Title ").all()
    evaluation = pd.read_csv(out / "heldout_evaluation.csv")
    assert set(evaluation["cutoff"]) == {"2023-12-31"}             # never the "all" snapshot
    assert {"in_degree", "pagerank_beta_0.85"} <= set(evaluation["ranking"])
    assert "2020-2023" in set(evaluation["year_group"])
    awards = pd.read_csv(out / "award_precision.csv")
    assert (awards["papers_in_graph"] == 1).all()
    for name in ("heldout_bootstrap.csv", "heldout_precision_at_k.png"):
        assert (out / name).exists()


def test_stats_only_skips_heldout(nlp_like_dataset):
    d = nlp_like_dataset
    out = d / "stats"
    pipe.main(["--graph", "custom", "--name", "synthetic", "--nodes", str(d / "nodes.csv"),
               "--edges", str(d / "edges.csv"), "--stats-only", "--output-dir", str(out)])
    assert not (out / "heldout_evaluation.csv").exists()
    assert "heldout" not in json.loads((out / "run_summary.json").read_text())


ma = _load("match_awards")


def test_award_title_matching_rules():
    assert ma.normalise("Don’t Stop  Pretraining: Adapt LMs!") == ma.normalise("Don't stop pretraining - adapt LMs")
    papers = pd.DataFrame({
        "paper_id": ["W3", "W1", "W2", "W9"],
        "title": ["A Study", "A study.", "A STUDY", "Other"],
        "year": ["2021", "2020", "2021", "2021"],
        "publication_date": ["2021-05-01", "2020-12-01", "2021-01-01", "2021-01-01"],
        "publication_type": ["conference-paper", "preprint", "conference-paper", "article"],
    })
    sources = pd.DataFrame({"title": ["A study", "Missing", "Wrong wording"],
                            "alias_title": ["", "", "Other"], "award_set": ["primary"] * 3})
    out = ma.match(sources, papers).set_index("title")
    # conference-paper beats preprint; then the earliest date (W2 before W3)
    assert out.loc["A study", "paper_id"] == "W2"
    assert out.loc["A study", "match_status"] == "matched_multiple"
    assert set(out.loc["A study", "other_paper_ids"].split(";")) == {"W3", "W1"}
    assert out.loc["Missing", "match_status"] == "unmatched"
    assert out.loc["Wrong wording", "paper_id"] == "W9"           # alias tried second
