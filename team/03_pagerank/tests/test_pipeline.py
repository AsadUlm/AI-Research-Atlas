"""End-to-end smoke test of the pipeline on a synthetic graph.

The graph is random (fixed seed), written to a temporary folder in the
feasibility schema and run as --graph custom. No project data is used.
"""
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

SRC = Path(__file__).resolve().parents[1] / "src"
spec = importlib.util.spec_from_file_location("team3_pipeline", SRC / "pagerank_pipeline.py")
pipe = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = pipe
spec.loader.exec_module(pipe)

EXPECTED = ["graph_statistics.csv", "pagerank_scores.csv", "top_papers.csv",
            "baseline_rank_correlation.csv", "damping_sensitivity.csv",
            "construction_sensitivity.csv", "run_summary.json",
            "degree_distribution.png", "citation_network_core.png",
            "pagerank_vs_indegree.png", "topk_overlap.png"]


@pytest.fixture
def synthetic_graph(tmp_path):
    rng = np.random.default_rng(42)
    n = 300
    years = rng.integers(2017, 2026, n)
    nodes = pd.DataFrame({"paper_id": [f"S{i}" for i in range(n)], "year": years,
                          "publication_date": [f"{y}-06-01" for y in years]})
    src, dst = rng.integers(0, n, 1500), rng.integers(0, n, 1500)
    keep = years[src] >= years[dst] - 1        # mostly cite older work
    edges = pd.DataFrame({"citing_paper_id": nodes.paper_id.to_numpy()[src[keep]],
                          "cited_paper_id": nodes.paper_id.to_numpy()[dst[keep]]})
    nodes.to_csv(tmp_path / "nodes.csv", index=False)
    edges.to_csv(tmp_path / "edges.csv", index=False)
    return tmp_path


def test_custom_graph_writes_every_output(synthetic_graph):
    out = synthetic_graph / "out"
    pipe.main(["--graph", "custom", "--name", "synthetic", "--nodes", str(synthetic_graph / "nodes.csv"),
               "--edges", str(synthetic_graph / "edges.csv"), "--output-dir", str(out)])
    for name in EXPECTED:
        assert (out / name).exists(), name

    scores = pd.read_csv(out / "pagerank_scores.csv", keep_default_na=False)
    for beta in pipe.BETAS:
        assert abs(scores[f"pagerank_beta_{beta}"].sum() - 1) < 1e-9
    assert scores["rank_pagerank"].is_monotonic_increasing

    stats = pd.read_csv(out / "graph_statistics.csv", keep_default_na=False)
    assert set(stats["variant"]) == {"full", "no_time_inverted", "largest_component",
                                     "without_external"}  # 2017-2018 papers count as external
    damping = pd.read_csv(out / "damping_sensitivity.csv", keep_default_na=False)
    ref = damping[damping["beta"] == pipe.REFERENCE_BETA]
    assert np.allclose(ref[f"vs_beta_{pipe.REFERENCE_BETA}_spearman"], 1)
    summary = json.loads((out / "run_summary.json").read_text())
    assert summary["reference_beta"] == 0.85 and summary["seed"] == pipe.SEED


def test_pilot_graph_cannot_write_into_results():
    with pytest.raises(SystemExit):
        pipe.main(["--graph", "pilot_one_hop"])
