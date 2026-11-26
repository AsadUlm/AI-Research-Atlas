"""Chronology sensitivity: strict 2023 snapshot (B) against our own cutoff rule (A).

B = Member 1's historical_edges.csv (time-inverted edges removed).
A = edges.csv cut at 2023-12-31 by citation_graph.build_graph (time-inverted
    edges kept). Both have the same 254,867 nodes in atlas-nlp-citation-v1.0.

PageRank (each beta) and in-degree are compared between A and B on shared
nodes: Spearman, Kendall tau-b and top-K overlap. Writes
results/nlp_census_2023/chronology_sensitivity.csv.

Usage (from the repository root):
    python team/03_pagerank/src/chronology_sensitivity.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import citation_graph as cg  # noqa: E402
from pagerank import pagerank  # noqa: E402
from pagerank_pipeline import BETAS, EPS, RESULTS, compare  # noqa: E402

DATA = cg.PROCESSED / "atlas-nlp-citation-v1.0"
CUTOFF = "2023-12-31"


def main() -> None:
    strict = cg.build_graph(*cg.load_csv_graph(DATA / "historical_nodes.csv", DATA / "historical_edges.csv"),
                            cg.GraphPolicy())
    ours = cg.build_graph(*cg.load_csv_graph(DATA / "nodes.csv", DATA / "edges.csv"),
                          cg.GraphPolicy(cutoff=CUTOFF))
    position = pd.Series(np.arange(ours.n_nodes), index=ours.node_ids)
    shared = position.reindex(strict.node_ids)
    keep = shared.notna().to_numpy()
    idx = shared[keep].astype(int).to_numpy()

    rows = []
    scores = {f"pagerank_beta_{b}": (pagerank(strict.src, strict.dst, strict.n_nodes, b, EPS).scores,
                                     pagerank(ours.src, ours.dst, ours.n_nodes, b, EPS).scores)
              for b in BETAS}
    scores["in_degree"] = (strict.in_degree().astype(float), ours.in_degree().astype(float))
    for name, (b, a) in scores.items():
        rows.append({"ranking": name, "nodes_strict": strict.n_nodes, "nodes_ours": ours.n_nodes,
                     "edges_strict": strict.n_edges, "edges_ours": ours.n_edges,
                     **{f"strict_vs_ours_{k}": v for k, v in compare(b[keep], a[idx]).items()}})
    out = RESULTS / "nlp_census_2023" / "chronology_sensitivity.csv"
    pd.DataFrame(rows).to_csv(out, index=False)
    print(pd.DataFrame(rows).round(4).to_string(index=False))
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
