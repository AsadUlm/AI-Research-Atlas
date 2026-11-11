"""Tests for the citation graph builder.

All fixtures are synthetic: hand-made toy graphs, not project data.
Run from the repo root: python -m pytest team/03_pagerank/tests -q
"""
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd

SRC = Path(__file__).resolve().parents[1] / "src"


def _load(name):
    spec = importlib.util.spec_from_file_location(f"team3_{name}", SRC / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


cg = _load("citation_graph")


def toy():
    """Synthetic graph: A(2019) B(2020) C(2021) D(2022), plus external X (2015)."""
    nodes = pd.DataFrame({
        "paper_id": ["A", "B", "C", "D", "X"],
        "year": [2019, 2020, 2021, 2022, 2015],
        "publication_date": ["2019-03-01", "2020-05-01", "2021-07-01", "2022-09-01", "2015-01-01"],
    })
    edges = pd.DataFrame({
        "citing_paper_id": ["B", "C", "C", "D", "D", "A", "B", "C"],
        "cited_paper_id":  ["A", "A", "B", "C", "X", "B", "B", "A"],
    })  # A->B is time-inverted, B->B a self-loop, C->A a duplicate
    return nodes, edges


def edge_set(g):
    return {(g.node_ids[s], g.node_ids[d]) for s, d in zip(g.src, g.dst)}


def test_direction_dedup_and_self_loops():
    g = cg.build_graph(*toy())
    assert ("B", "A") in edge_set(g) and ("A", "B") in edge_set(g)
    assert ("B", "B") not in edge_set(g)
    assert g.n_edges == 6  # 8 rows - self-loop - duplicate
    indeg = dict(zip(g.node_ids, g.in_degree()))
    assert indeg["A"] == 2 and indeg["X"] == 1


def test_external_nodes_follow_study_years():
    nodes, edges = toy()
    g = cg.build_graph(nodes, edges, cg.GraphPolicy(include_external=False))
    assert "X" not in set(g.node_ids)
    assert ("D", "X") not in edge_set(g)


def test_cutoff_uses_citing_date_only():
    g = cg.build_graph(*toy(), cg.GraphPolicy(cutoff="2021-12-31"))
    assert "D" not in set(g.node_ids)       # published after the cutoff
    assert ("C", "B") in edge_set(g)
    assert all(c != "D" for c, _ in edge_set(g))


def test_time_inverted_edges_can_be_dropped():
    g = cg.build_graph(*toy(), cg.GraphPolicy(drop_time_inverted=True))
    assert ("A", "B") not in edge_set(g)
    assert cg.graph_statistics(g)["time_inverted_edges"] == 0
    assert cg.graph_statistics(cg.build_graph(*toy()))["time_inverted_edges"] == 1


def test_statistics_and_components():
    nodes = pd.DataFrame({"paper_id": list("PQRST"), "year": [2020] * 5,
                          "publication_date": ["2020-01-01"] * 5})
    edges = pd.DataFrame({"citing_paper_id": ["P", "Q", "S"], "cited_paper_id": ["Q", "R", "T"]})
    g = cg.build_graph(nodes, edges)
    stats = cg.graph_statistics(g)
    assert stats["nodes"] == 5 and stats["edges"] == 3
    assert stats["weak_components"] == 2 and stats["largest_component"] == 3
    assert stats["dangling_nodes"] == 2       # R and T cite nothing
    assert stats["isolated_nodes"] == 0
    assert abs(stats["density"] - 3 / 20) < 1e-12
    core = cg.build_graph(nodes, edges, cg.GraphPolicy(largest_component_only=True))
    assert set(core.node_ids) == {"P", "Q", "R"} and core.n_edges == 2


def test_undated_external_nodes_survive_cutoff_only_when_cited():
    nodes = pd.DataFrame({"paper_id": ["A", "B", "E1", "E2"], "year": [2019, 2023, np.nan, np.nan],
                          "publication_date": ["2019-01-01", "2023-01-01", "", ""],
                          "is_external": ["False", "False", "True", "True"]})
    edges = pd.DataFrame({"citing_paper_id": ["A", "B"], "cited_paper_id": ["E1", "E2"]})
    g = cg.build_graph(nodes, edges, cg.GraphPolicy(cutoff="2020-12-31"))
    assert set(g.node_ids) == {"A", "E1"}
    assert g.is_external.tolist() == [False, True]
