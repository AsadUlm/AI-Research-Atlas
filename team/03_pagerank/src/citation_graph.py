"""Build directed citation graphs and report their statistics.

Every graph uses one schema, whatever its source:

- nodes: ``paper_id``, ``year`` (float, NaN if unknown), ``publication_date``
  (``YYYY-MM-DD`` or ``""``), ``is_external`` (bool)
- edges: ``citing_paper_id``, ``cited_paper_id`` (direction ``citing -> cited``)

Edge direction follows lecture 11 (pages 13-16): paper i citing paper j is a
link i -> j, so column i of M holds 1/d_i in row j.

Graph construction rules (applied in this order by ``build_graph``):

1. External nodes: dropped unless ``include_external``. For the random sample,
   external = cited works outside the sample (no year, no outgoing references).
   For the feasibility graphs, external = published outside 2019-2025.
2. Cutoff snapshot: keep only edges whose citing paper was published on or
   before ``cutoff``, and only nodes published by then. A node with an unknown
   date is kept only if a kept edge touches it. So an edge whose cited paper is
   dated after the cutoff is dropped too: 97 such edges in the census at
   2023-12-31, which is why this gives 29,420 edges where
   docs/citation_feasibility.md (citing date only) gives 29,517. This is a
   reconstruction from today's reference lists, not what was observable at the
   cutoff.
3. Self-citations: OpenAlex gives no author data here, so only paper self-loops
   (a paper citing itself) can be detected. They are dropped by default.
4. Time-inverted edges (citing year earlier than cited year, mostly preprint
   dating): kept by default, optionally dropped. Compared by year, because many
   dates are only known to the year (stored as January 1).
5. Duplicate edges are collapsed.
6. Optionally keep only the largest weakly connected component.

Dangling nodes (no outgoing edges) are never removed; PageRank handles them by
re-inserting leaked mass (lecture 11, page 40; removing them is "bad", page 31).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

REPO_ROOT = Path(__file__).resolve().parents[3]
PROCESSED = REPO_ROOT / "data" / "processed"
FEASIBILITY = PROCESSED / "citation_feasibility"
STUDY_YEARS = (2019, 2025)


@dataclass(frozen=True)
class GraphPolicy:
    include_external: bool = True
    cutoff: str | None = None          # "YYYY-MM-DD", inclusive
    drop_self_citations: bool = True
    drop_time_inverted: bool = False
    largest_component_only: bool = False

    def as_dict(self) -> dict:
        return asdict(self)


@dataclass
class CitationGraph:
    """Nodes are indexed 0..n-1; ``src[k] -> dst[k]`` is edge k."""
    node_ids: np.ndarray
    years: np.ndarray
    is_external: np.ndarray
    src: np.ndarray
    dst: np.ndarray
    policy: GraphPolicy = field(default_factory=GraphPolicy)

    @property
    def n_nodes(self) -> int:
        return len(self.node_ids)

    @property
    def n_edges(self) -> int:
        return len(self.src)

    def in_degree(self) -> np.ndarray:
        return np.bincount(self.dst, minlength=self.n_nodes)

    def out_degree(self) -> np.ndarray:
        return np.bincount(self.src, minlength=self.n_nodes)


# --------------------------------------------------------------------------- loading

def _clean_nodes(nodes: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame({
        "paper_id": nodes["paper_id"].astype(str),
        "year": pd.to_numeric(nodes["year"], errors="coerce"),
        "publication_date": nodes["publication_date"].fillna("").astype(str),
    })
    if "is_external" in nodes:
        flag = nodes["is_external"]
        if not pd.api.types.is_bool_dtype(flag):  # read from CSV as text
            flag = flag.astype(str).str.lower().isin(["true", "1"])
        out["is_external"] = flag.astype(bool).to_numpy()
    else:
        lo, hi = STUDY_YEARS
        out["is_external"] = ~out["year"].between(lo, hi).to_numpy()
    return out.drop_duplicates("paper_id").reset_index(drop=True)


def load_feasibility_graph(name: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load ``topic_census_T12262`` or ``pilot_one_hop`` from the data release."""
    nodes = pd.read_csv(FEASIBILITY / f"{name}_nodes.csv", keep_default_na=False)
    edges = pd.read_csv(FEASIBILITY / f"{name}_edges.csv", keep_default_na=False)
    return _clean_nodes(nodes), edges[["citing_paper_id", "cited_paper_id"]]


NODE_COLUMNS = ("paper_id", "year", "publication_date", "is_external")
EDGE_COLUMNS = ("citing_paper_id", "cited_paper_id")


def load_csv_graph(nodes_path: Path, edges_path: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load any graph stored in the feasibility schema (e.g. the NLP census).

    Only the schema columns are read (IDs as strings), so extra columns such as
    the endpoint dates in atlas-nlp-citation-v1.0 cost no memory: its full edge
    file has 4.86M rows.
    """
    nodes = pd.read_csv(nodes_path, keep_default_na=False, dtype={"paper_id": str},
                        usecols=lambda c: c in NODE_COLUMNS)
    edges = pd.read_csv(edges_path, keep_default_na=False, dtype=str,
                        usecols=list(EDGE_COLUMNS))
    return _clean_nodes(nodes), edges


def load_sample_graph(data_dir: Path = PROCESSED) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load the random sample: sampled papers plus the external works they cite."""
    papers = pd.read_csv(data_dir / "papers.csv", keep_default_na=False,
                         usecols=["paper_id", "year", "publication_date"])
    edges = pd.read_csv(data_dir / "citation_edges.csv", keep_default_na=False,
                        usecols=["citing_paper_id", "cited_paper_id"])
    papers["is_external"] = False
    cited = pd.Series(edges["cited_paper_id"].unique())
    external_ids = cited[~cited.isin(papers["paper_id"])].to_numpy()
    external = pd.DataFrame({"paper_id": external_ids, "year": np.nan,
                             "publication_date": "", "is_external": True})
    return _clean_nodes(pd.concat([papers, external], ignore_index=True)), edges


# --------------------------------------------------------------------------- building

def build_graph(nodes: pd.DataFrame, edges: pd.DataFrame,
                policy: GraphPolicy = GraphPolicy()) -> CitationGraph:
    nodes = _clean_nodes(nodes)
    edges = edges[["citing_paper_id", "cited_paper_id"]].astype(str)

    # 1. external nodes
    if not policy.include_external:
        nodes = nodes[~nodes["is_external"]]

    # Edges may only join nodes in the node table.
    known = set(nodes["paper_id"])
    edges = edges[edges["citing_paper_id"].isin(known) & edges["cited_paper_id"].isin(known)]
    date = dict(zip(nodes["paper_id"], nodes["publication_date"]))
    year = dict(zip(nodes["paper_id"], nodes["year"]))

    # 2. cutoff snapshot
    if policy.cutoff is not None:
        citing_date = edges["citing_paper_id"].map(date)
        edges = edges[(citing_date != "") & (citing_date <= policy.cutoff)]
        published = (nodes["publication_date"] != "") & (nodes["publication_date"] <= policy.cutoff)
        undated_used = (nodes["publication_date"] == "") & (
            nodes["paper_id"].isin(edges["citing_paper_id"]) | nodes["paper_id"].isin(edges["cited_paper_id"]))
        nodes = nodes[published | undated_used]
        kept = set(nodes["paper_id"])
        edges = edges[edges["citing_paper_id"].isin(kept) & edges["cited_paper_id"].isin(kept)]

    # 3. self-citations (paper self-loops only)
    if policy.drop_self_citations:
        edges = edges[edges["citing_paper_id"] != edges["cited_paper_id"]]

    # 4. time-inverted edges
    if policy.drop_time_inverted:
        cy = edges["citing_paper_id"].map(year)
        dy = edges["cited_paper_id"].map(year)
        edges = edges[~(cy < dy)]

    # 5. duplicates
    edges = edges.drop_duplicates()

    nodes = nodes.reset_index(drop=True)
    index = pd.Series(np.arange(len(nodes)), index=nodes["paper_id"])
    graph = CitationGraph(
        node_ids=nodes["paper_id"].to_numpy(),
        years=nodes["year"].to_numpy(dtype=float),
        is_external=nodes["is_external"].to_numpy(dtype=bool),
        src=index.loc[edges["citing_paper_id"]].to_numpy(dtype=np.int64),
        dst=index.loc[edges["cited_paper_id"]].to_numpy(dtype=np.int64),
        policy=policy,
    )

    # 6. largest weakly connected component
    if policy.largest_component_only and graph.n_nodes:
        labels = weakly_connected_components(graph.n_nodes, graph.src, graph.dst)
        biggest = np.bincount(labels).argmax()
        graph = subgraph(graph, labels == biggest)
    return graph


def subgraph(graph: CitationGraph, keep: np.ndarray) -> CitationGraph:
    """Induced subgraph on the nodes where ``keep`` is True."""
    new_index = np.full(graph.n_nodes, -1, dtype=np.int64)
    new_index[keep] = np.arange(int(keep.sum()))
    edge_keep = keep[graph.src] & keep[graph.dst]
    return CitationGraph(graph.node_ids[keep], graph.years[keep], graph.is_external[keep],
                         new_index[graph.src[edge_keep]], new_index[graph.dst[edge_keep]],
                         graph.policy)


# --------------------------------------------------------------------------- statistics

def weakly_connected_components(n: int, src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """Component label per node, ignoring edge direction.

    Uses scipy's sparse graph search (C code). Labels are numbered in order of
    each component's lowest node index, as the earlier pure-Python union-find did.
    """
    if n == 0:
        return np.array([], dtype=np.int64)
    adjacency = coo_matrix((np.ones(len(src), dtype=np.int32), (src, dst)), shape=(n, n)).tocsr()
    _, labels = connected_components(adjacency, directed=True, connection="weak")
    return labels.astype(np.int64)


def graph_statistics(graph: CitationGraph) -> dict:
    """Statistics required for every graph (docs/experiment_protocol.md)."""
    n, m = graph.n_nodes, graph.n_edges
    indeg, outdeg = graph.in_degree(), graph.out_degree()
    labels = weakly_connected_components(n, graph.src, graph.dst) if n else np.array([], int)
    sizes = np.bincount(labels) if n else np.array([0])
    isolated = int(((indeg + outdeg) == 0).sum())
    dangling = int((outdeg == 0).sum())
    cy, dy = graph.years[graph.src], graph.years[graph.dst]
    return {
        "nodes": n,
        "edges": m,
        "density": m / (n * (n - 1)) if n > 1 else 0.0,
        "mean_out_degree": m / n if n else 0.0,
        "max_in_degree": int(indeg.max()) if n else 0,
        "max_out_degree": int(outdeg.max()) if n else 0,
        "isolated_nodes": isolated,
        "isolated_share": isolated / n if n else 0.0,
        "dangling_nodes": dangling,
        "dangling_share": dangling / n if n else 0.0,
        "weak_components": int(len(sizes)) if n else 0,
        "largest_component": int(sizes.max()),
        "largest_component_share": float(sizes.max() / n) if n else 0.0,
        "external_nodes": int(graph.is_external.sum()),
        "time_inverted_edges": int((cy < dy).sum()),
    }
