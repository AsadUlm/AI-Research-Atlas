"""Run the PageRank experiments on one citation graph and save tables and figures.

Usage (from the repository root):

    python team/03_pagerank/src/pagerank_pipeline.py --graph topic_census
    python team/03_pagerank/src/pagerank_pipeline.py --graph main_sample
    python team/03_pagerank/src/pagerank_pipeline.py --graph pilot_one_hop --output-dir /tmp/check
    python team/03_pagerank/src/pagerank_pipeline.py --graph custom --name nlp_census \
        --nodes path/nodes.csv --edges path/edges.csv

Graphs:
- topic_census: Hate Speech and Cyberbullying Detection census (development graph).
- main_sample: the random 20k sample. Statistics only: 83.4% of its papers are
  isolated, so rankings from it would be meaningless.
- pilot_one_hop: selection-biased; code checking only. Its rankings must never
  be reported, so it needs an explicit --output-dir outside results/.
- custom: any graph in the feasibility node/edge schema (e.g. the future
  NLP and Language Models census).

Experiments (docs/experiment_protocol.md, PageRank section):
- graph variants: full; time-inverted edges dropped; largest weak component;
  external nodes dropped (only when the graph has any)
- snapshots: all edges (today's reference lists) and a cutoff (default 2023-12-31)
- damping beta in {0.5, 0.85, 0.95}; 0.85 is the reference
- baseline: in-degree in the same snapshot; Spearman, Kendall tau-b, top-K
  overlap, overall and within publication-year groups
- held-out evaluation (when held-out edges are given or found next to the node
  file): PageRank and in-degree at the cutoff against 2024-2025 citations, and
  award papers' ranks (--awards). Design: team/03_pagerank/evaluation_protocol.md

For a custom graph, the dataset version is read from dataset_manifest.json
next to the node file (e.g. atlas-nlp-citation-v1.0); titles come from
papers.csv there, and held-out edges from heldout_reference_edges.csv.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
from dataclasses import replace
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker  # noqa: F401  (used as matplotlib.ticker)
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import citation_graph as cg  # noqa: E402
import evaluation as ev  # noqa: E402
import heldout_evaluation as he  # noqa: E402
from pagerank import pagerank  # noqa: E402

WORKSPACE = Path(__file__).resolve().parents[1]
REPO_ROOT = WORKSPACE.parents[1]
RESULTS = WORKSPACE / "results"

BETAS = (0.5, 0.85, 0.95)
REFERENCE_BETA = 0.85
EPS = 1e-10
SEED = 42                       # only used for jitter in the core-network figure
TOP_K = (10, 50, 100)
TOP_OVERALL, TOP_PER_YEAR = 20, 10
MIN_GROUP = 10                  # smallest year group that gets its own statistics
GZIP_ROWS = 100_000             # pagerank_scores.csv is gzipped above this many rows

# Reference palette (dataviz skill): categorical slots 1-3, blue sequential ramp.
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
YEAR_RAMP = ["#86b6ef", "#6da7ec", "#3987e5", "#2a78d6", "#1c5cab", "#184f95", "#0d366b"]
INK, INK_2, GRID = "#0b0b0b", "#52514e", "#e4e3df"

FEASIBILITY_NAMES = {"topic_census": "topic_census_T12262", "pilot_one_hop": "pilot_one_hop"}
NOTES = {
    "topic_census": "Development run on one small community. Not final project results.",
    "pilot_one_hop": "Code check only. Selection-biased graph: never report these rankings.",
    "main_sample": "Statistics only. The random sample is too sparse for PageRank.",
    "custom": "",
}


# --------------------------------------------------------------------------- helpers

def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def dataset_identity(args) -> tuple[str, Path]:
    """Version and manifest path of the dataset the inputs come from."""
    if args.graph == "custom":
        local = Path(args.nodes).resolve().parent / "dataset_manifest.json"
        if local.exists():
            return json.loads(local.read_text())["version"], local
    default = cg.PROCESSED / "dataset_manifest.json"
    return json.loads(default.read_text())["version"], default


def sibling(args, attr: str, filename: str) -> Path | None:
    """Explicit --flag, else the file next to --nodes for a custom graph."""
    explicit = getattr(args, attr, None)
    if explicit is not None:
        return Path(explicit)
    if args.graph == "custom" and args.nodes is not None:
        found = Path(args.nodes).resolve().parent / filename
        if found.exists():
            return found
    return None


def paper_metadata(path: Path | None) -> pd.DataFrame | None:
    if path is None:
        return None
    wanted = ("paper_id", "title", "primary_topic")
    return pd.read_csv(path, keep_default_na=False, dtype=str, usecols=lambda c: c in wanted)


def rel(path: Path) -> str:
    path = Path(path).resolve()
    return str(path.relative_to(REPO_ROOT)) if path.is_relative_to(REPO_ROOT) else str(path)


def rank_desc(x: np.ndarray) -> np.ndarray:
    """1 = highest; tied values share the best rank."""
    return pd.Series(x).rank(method="min", ascending=False).astype(int).to_numpy()


def year_groups(years: np.ndarray) -> list[tuple[str, np.ndarray]]:
    """Each study year on its own, older and newer works pooled; unknown years left out."""
    lo, hi = cg.STUDY_YEARS
    groups = [("before_2019", years < lo)]
    groups += [(str(y), years == y) for y in range(lo, hi + 1)]
    groups.append((f"after_{hi}", years > hi))
    return [(label, mask) for label, mask in groups if mask.sum() >= MIN_GROUP]


def variants(has_external: bool) -> dict[str, cg.GraphPolicy]:
    out = {
        "full": cg.GraphPolicy(),
        "no_time_inverted": cg.GraphPolicy(drop_time_inverted=True),
        "largest_component": cg.GraphPolicy(largest_component_only=True),
    }
    if has_external:
        out["without_external"] = cg.GraphPolicy(include_external=False)
    return out


def style_axes(ax) -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(INK_2)
    ax.tick_params(colors=INK_2, labelsize=9)
    ax.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def save(fig, path: Path) -> None:
    fig.savefig(path, dpi=200, bbox_inches="tight", facecolor="#fcfcfb")
    plt.close(fig)


# --------------------------------------------------------------------------- comparisons

def compare(a: np.ndarray, b: np.ndarray) -> dict:
    row = {"n": len(a), "spearman": ev.spearman(a, b), "kendall_tau_b": ev.kendall_tau_b(a, b)}
    for k in TOP_K:
        row[f"top{k}_overlap"] = ev.top_k_overlap(a, b, k)
    return row


def baseline_rows(variant: str, cutoff: str, graph: cg.CitationGraph, runs: dict) -> list[dict]:
    indeg = graph.in_degree()
    rows = []
    groups = [("all", np.ones(graph.n_nodes, bool))]
    groups += year_groups(graph.years)
    for beta, res in runs.items():
        for label, mask in groups:
            rows.append({"variant": variant, "cutoff": cutoff, "beta": beta, "year_group": label,
                         **compare(res.scores[mask], indeg[mask])})
    return rows


# --------------------------------------------------------------------------- figures

def plot_degree_distribution(graph: cg.CitationGraph, title: str, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    for degree, color, label in ((graph.in_degree(), BLUE, "In-degree (times cited)"),
                                 (graph.out_degree(), ORANGE, "Out-degree (references)")):
        values = np.sort(degree[degree > 0])
        if len(values) == 0:
            continue
        uniq, first = np.unique(values, return_index=True)
        ccdf = 1 - first / len(values)                  # share of nodes with degree >= k
        ax.plot(uniq, ccdf, color=color, linewidth=2, label=label)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Degree k", color=INK)
    ax.set_ylabel("Share of nodes with degree ≥ k\n(among nodes with degree > 0)", color=INK)
    ax.set_title(title, loc="left", color=INK, fontsize=11)
    ax.legend(frameon=False, fontsize=9)
    style_axes(ax)
    save(fig, path)


def plot_pagerank_vs_indegree(graph, scores, title, path) -> None:
    indeg = graph.in_degree()
    years = graph.years
    fig, ax = plt.subplots(figsize=(6.4, 4.6))
    groups = year_groups(years)
    for i, (label, m) in enumerate(groups):
        color = YEAR_RAMP[round(i * (len(YEAR_RAMP) - 1) / max(len(groups) - 1, 1))]
        ax.scatter(indeg[m] + 1, scores[m], s=10, color=color, alpha=0.75,
                   edgecolors="#fcfcfb", linewidths=0.3, label=label.replace("_", " "))
    other = ~np.any([m for _, m in groups], axis=0) if groups else np.ones(len(years), bool)
    if other.any():
        ax.scatter(indeg[other] + 1, scores[other], s=10, color="#b5b4ad", label="other / unknown")
    rho = ev.spearman(scores, indeg)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("In-degree + 1 (log scale)", color=INK)
    ax.set_ylabel(f"PageRank, β = {REFERENCE_BETA} (log scale)", color=INK)
    ax.set_title(f"{title}\nSpearman ρ = {rho:.3f}", loc="left", color=INK, fontsize=11)
    ax.legend(title="Publication year", frameon=False, fontsize=8, title_fontsize=8,
              markerscale=1.6, loc="upper left")
    style_axes(ax)
    save(fig, path)


def plot_topk_overlap(curves: dict, title: str, path: Path) -> None:
    panels = list(curves)
    fig, axes = plt.subplots(1, len(panels), figsize=(5.2 * len(panels), 4.0), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, panel in zip(axes, panels):
        for (beta, (ks, overlap)), color in zip(curves[panel].items(), (BLUE, ORANGE, AQUA)):
            ax.plot(ks, overlap, color=color, linewidth=2, marker="o", markersize=4,
                    label=f"β = {beta}")
        ax.set_xscale("log")
        ax.set_ylim(0, 1.02)
        ax.set_xlabel("K (log scale)", color=INK)
        ax.set_title(panel, loc="left", color=INK, fontsize=10)
        style_axes(ax)
    axes[0].set_ylabel("Top-K overlap with in-degree", color=INK)
    axes[0].legend(frameon=False, fontsize=9, loc="lower right")
    fig.suptitle(title, x=0.01, ha="left", color=INK, fontsize=11)
    fig.tight_layout()
    save(fig, path)


def plot_core_network(graph, scores, title, path, n_core: int = 60) -> None:
    core = ev.top_k(scores, min(n_core, graph.n_nodes))
    position = {node: i for i, node in enumerate(core)}
    rng = np.random.default_rng(SEED)
    years = graph.years[core]
    x = np.where(np.isnan(years), np.nanmin(years) - 1 if not np.all(np.isnan(years)) else 0, years)
    x = x + rng.uniform(-0.3, 0.3, len(core))
    y = scores[core]
    indeg = graph.in_degree()[core]
    fig, ax = plt.subplots(figsize=(7.2, 4.8))
    keep = np.isin(graph.src, core) & np.isin(graph.dst, core)
    for s, d in zip(graph.src[keep], graph.dst[keep]):
        i, j = position[s], position[d]
        ax.annotate("", xy=(x[j], y[j]), xytext=(x[i], y[i]),
                    arrowprops=dict(arrowstyle="-|>", color="#b5b4ad", lw=0.5, alpha=0.6,
                                    shrinkA=3, shrinkB=3, mutation_scale=6))
    sizes = 12 + 140 * indeg / max(indeg.max(), 1)
    ax.scatter(x, y, s=sizes, color=BLUE, edgecolors="#fcfcfb", linewidths=1, zorder=3)
    for i in range(min(5, len(core))):
        ax.annotate(f"#{i + 1}", (x[i], y[i]), xytext=(6, 2),
                    textcoords="offset points", fontsize=8, color=INK_2)
    ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
    ax.set_yscale("log")
    ax.set_xlabel("Publication year (jittered)", color=INK)
    ax.set_ylabel(f"PageRank, β = {REFERENCE_BETA} (log scale)", color=INK)
    ax.set_title(f"{title}\nTop {len(core)} papers by PageRank; arrows = citations among them, "
                 f"size = in-degree\n#1-#5 = PageRank rank (IDs in top_papers.csv)", loc="left", color=INK, fontsize=10)
    style_axes(ax)
    save(fig, path)


def plot_heldout_precision(rankings, outcome, title, path, cutoff) -> None:
    relevant = he.relevant_mask(outcome)
    ks = np.unique(np.geomspace(10, min(10000, len(outcome)), 16).astype(int))
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    for name, color in ((f"pagerank_beta_{REFERENCE_BETA}", BLUE), ("in_degree", ORANGE)):
        ax.plot(ks, [he.precision_at_k(rankings[name], relevant, k) for k in ks], color=color,
                linewidth=2, marker="o", markersize=4,
                label=f"PageRank (β = {REFERENCE_BETA})" if name != "in_degree" else "In-degree")
    ax.set_xscale("log")
    ax.set_ylim(0, 1.02)
    ax.set_xlabel(f"K (log scale), ranking at {cutoff}", color=INK)
    ax.set_ylabel(f"Precision@K: share in top {he.RELEVANT_SHARE:.0%}\nby {he.HELDOUT_YEARS[0]}–"
                  f"{he.HELDOUT_YEARS[1]} citations", color=INK)
    ax.set_title(title, loc="left", color=INK, fontsize=11)
    ax.legend(frameon=False, fontsize=9)
    style_axes(ax)
    save(fig, path)


# --------------------------------------------------------------------------- pipeline

def load(args) -> tuple[pd.DataFrame, pd.DataFrame, list[Path]]:
    if args.graph in FEASIBILITY_NAMES:
        name = FEASIBILITY_NAMES[args.graph]
        files = [cg.FEASIBILITY / f"{name}_nodes.csv", cg.FEASIBILITY / f"{name}_edges.csv"]
        return *cg.load_feasibility_graph(name), files
    if args.graph == "main_sample":
        files = [cg.PROCESSED / "papers.csv", cg.PROCESSED / "citation_edges.csv"]
        return *cg.load_sample_graph(), files
    return *cg.load_csv_graph(args.nodes, args.edges), [args.nodes, args.edges]


def run(args) -> dict:
    nodes, edges, files = load(args)
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    label = args.name or args.graph
    cutoffs = {"all": None, args.cutoff: args.cutoff}
    has_external = bool(nodes["is_external"].any())

    stats_rows, base_rows, damping_rows, construction_rows = [], [], [], []
    graphs, runs = {}, {}
    for variant, policy in variants(has_external).items():
        for cutoff_label, cutoff in cutoffs.items():
            graph = cg.build_graph(nodes, edges, replace(policy, cutoff=cutoff))
            graphs[variant, cutoff_label] = graph
            stats_rows.append({"graph": label, "variant": variant, "cutoff": cutoff_label,
                               **cg.graph_statistics(graph)})
            if args.stats_only:
                continue
            runs[variant, cutoff_label] = {b: pagerank(graph.src, graph.dst, graph.n_nodes, b, EPS)
                                           for b in BETAS}
            base_rows += baseline_rows(variant, cutoff_label, graph, runs[variant, cutoff_label])

    pd.DataFrame(stats_rows).to_csv(out / "graph_statistics.csv", index=False)
    reference = graphs["full", "all"]
    plot_degree_distribution(reference, f"Degree distribution: {label}", out / "degree_distribution.png")

    version, manifest = dataset_identity(args)
    heldout_path = None if args.stats_only else sibling(args, "heldout", "heldout_reference_edges.csv")
    papers_path = sibling(args, "papers", "papers.csv")
    extra = [p for p in (heldout_path, args.awards, papers_path) if p is not None]
    summary = {
        "graph": label, "note": NOTES.get(args.graph, ""),
        "dataset_version": version,
        "dataset_manifest": {rel(manifest): sha256(manifest)},
        "inputs": {rel(f): sha256(Path(f)) for f in [*files, *extra]},
        "edge_direction": "citing -> cited",
        "variants": {k: v.as_dict() for k, v in variants(has_external).items()},
        "cutoff": args.cutoff,
        "python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
    }
    if args.stats_only:
        (out / "run_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        return summary

    # Damping sensitivity: each beta against the reference beta, same graph.
    for (variant, cutoff_label), by_beta in runs.items():
        ref = by_beta[REFERENCE_BETA].scores
        for beta, res in by_beta.items():
            damping_rows.append({"variant": variant, "cutoff": cutoff_label, "beta": beta,
                                 "iterations": res.iterations, "l1_change": res.l1_change,
                                 "top_paper": graphs[variant, cutoff_label].node_ids[ev.top_k(res.scores, 1)[0]],
                                 **{f"vs_beta_{REFERENCE_BETA}_{k}": v
                                    for k, v in compare(res.scores, ref).items() if k != "n"}})

    # Construction sensitivity: each variant against "full", on shared nodes.
    for (variant, cutoff_label), by_beta in runs.items():
        if variant == "full":
            continue
        g, full = graphs[variant, cutoff_label], graphs["full", cutoff_label]
        full_index = pd.Series(np.arange(full.n_nodes), index=full.node_ids)
        shared = full_index.loc[g.node_ids].to_numpy()
        construction_rows.append({
            "variant": variant, "cutoff": cutoff_label, "beta": REFERENCE_BETA,
            "nodes_in_variant": g.n_nodes, "nodes_in_full": full.n_nodes,
            **{f"vs_full_{k}": v for k, v in compare(
                by_beta[REFERENCE_BETA].scores, runs["full", cutoff_label][REFERENCE_BETA].scores[shared]).items()},
        })

    pd.DataFrame(base_rows).to_csv(out / "baseline_rank_correlation.csv", index=False)
    pd.DataFrame(damping_rows).to_csv(out / "damping_sensitivity.csv", index=False)
    pd.DataFrame(construction_rows).to_csv(out / "construction_sensitivity.csv", index=False)

    # Scores and top papers on the reference graph (full, all edges).
    ref_runs = runs["full", "all"]
    indeg, outdeg = reference.in_degree(), reference.out_degree()
    pr_ref = ref_runs[REFERENCE_BETA].scores
    scores = pd.DataFrame({
        "paper_id": reference.node_ids, "year": reference.years, "is_external": reference.is_external,
        "in_degree": indeg, "out_degree": outdeg,
        **{f"pagerank_beta_{b}": ref_runs[b].scores for b in BETAS},
        "rank_pagerank": rank_desc(pr_ref), "rank_in_degree": rank_desc(indeg),
    })
    # Large graphs: gzip, so the file stays small enough for Git (pandas reads it directly).
    big = len(scores) > GZIP_ROWS
    scores.iloc[ev.top_k(pr_ref, len(pr_ref))].to_csv(
        out / ("pagerank_scores.csv.gz" if big else "pagerank_scores.csv"), index=False,
        compression={"method": "gzip", "mtime": 0} if big else None)

    meta = paper_metadata(papers_path)
    top_rows = []
    groups = [("all", np.ones(reference.n_nodes, bool), TOP_OVERALL)]
    groups += [(g, m, TOP_PER_YEAR) for g, m in year_groups(reference.years)]
    for group, mask, k in groups:
        idx = np.flatnonzero(mask)
        indeg_rank_in_group = rank_desc(indeg[idx])
        for rank, local in enumerate(ev.top_k(pr_ref[idx], min(k, len(idx))), start=1):
            i = idx[local]
            top_rows.append({"group": group, "rank_in_group": rank, "paper_id": reference.node_ids[i],
                             "year": reference.years[i], "pagerank": pr_ref[i], "in_degree": indeg[i],
                             "in_degree_rank_in_group": indeg_rank_in_group[local],
                             "openalex_url": f"https://openalex.org/{reference.node_ids[i]}"})
    top = pd.DataFrame(top_rows)
    if meta is not None:
        top = top.merge(meta, on="paper_id", how="left")
    top.to_csv(out / "top_papers.csv", index=False)

    if heldout_path is not None:
        summary["heldout"] = heldout(args, out, graphs, runs, heldout_path)

    # Figures.
    plot_pagerank_vs_indegree(reference, pr_ref, f"PageRank vs in-degree: {label}",
                              out / "pagerank_vs_indegree.png")
    ks = np.unique(np.geomspace(10, min(1000, reference.n_nodes), 12).astype(int))
    curves = {}
    for cutoff_label in cutoffs:
        g, by_beta = graphs["full", cutoff_label], runs["full", cutoff_label]
        name = "All edges (today's reference lists)" if cutoff_label == "all" else f"Snapshot at {cutoff_label}"
        curves[name] = {b: (ks, [ev.top_k_overlap(r.scores, g.in_degree(), k) for k in ks])
                        for b, r in by_beta.items()}
    plot_topk_overlap(curves, f"Top-K overlap of PageRank with in-degree: {label}", out / "topk_overlap.png")
    plot_core_network(reference, pr_ref, f"Citation network core: {label}", out / "citation_network_core.png")

    summary.update({
        "betas": list(BETAS), "reference_beta": REFERENCE_BETA, "eps_l1": EPS, "seed": SEED,
        "iterations": {f"{v}|{c}|{b}": r.iterations for (v, c), by_beta in runs.items()
                       for b, r in by_beta.items()},
        "top_k": list(TOP_K),
        "tie_break": "equal scores are ordered by node order in the graph (node file order)",
    })
    (out / "run_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def heldout(args, out: Path, graphs: dict, runs: dict, heldout_path: Path) -> dict:
    """Score the cutoff snapshot against held-out citations (never the "all" snapshot)."""
    edges = he.load_heldout_edges(heldout_path)
    eval_rows, award_out = [], []
    awards = he.load_awards(args.awards) if args.awards else None
    reference = None
    for (variant, cutoff_label), by_beta in runs.items():
        if cutoff_label != args.cutoff:
            continue
        g = graphs[variant, cutoff_label]
        outcome = he.future_citations(g.node_ids, edges)
        rankings = {f"pagerank_beta_{b}": r.scores for b, r in by_beta.items()}
        rankings["in_degree"] = g.in_degree().astype(float)
        groups = [("all", np.ones(g.n_nodes, bool))]
        groups += [(str(y), g.years == y) for y in range(cg.STUDY_YEARS[0], int(args.cutoff[:4]) + 1)]
        groups.append((f"{cg.STUDY_YEARS[0] + 1}-{args.cutoff[:4]}",
                       (g.years > cg.STUDY_YEARS[0]) & (g.years <= int(args.cutoff[:4]))))
        groups = [(lbl, m) for lbl, m in groups if m.sum() >= MIN_GROUP]
        eval_rows += [{"variant": variant, "cutoff": cutoff_label, **r}
                      for r in he.evaluate_rankings(rankings, outcome, groups)]
        if awards is not None:
            award_out += [{"variant": variant, "cutoff": cutoff_label, **r}
                          for r in he.award_rows(rankings, g.node_ids, awards, g.years)]
        if variant == "full":
            reference = (g, outcome, rankings)

    pd.DataFrame(eval_rows).to_csv(out / "heldout_evaluation.csv", index=False)
    if awards is not None:
        pd.DataFrame(award_out).to_csv(out / "award_precision.csv", index=False)
    g, outcome, rankings = reference
    boot = he.paired_bootstrap(rankings[f"pagerank_beta_{REFERENCE_BETA}"], rankings["in_degree"], outcome)
    boot.insert(0, "comparison", f"pagerank_beta_{REFERENCE_BETA} - in_degree")
    boot.to_csv(out / "heldout_bootstrap.csv", index=False)
    plot_heldout_precision(rankings, outcome, f"Held-out precision@K: {args.name or args.graph}",
                           out / "heldout_precision_at_k.png", args.cutoff)
    return {"outcome": "distinct citing works per node, published "
                       f"{he.HELDOUT_YEARS[0]}-{he.HELDOUT_YEARS[1]}",
            "eligible_nodes": int(g.n_nodes), "nodes_with_future_citation": int((outcome > 0).sum()),
            "summed_outcome": int(outcome.sum()), "relevant_share": he.RELEVANT_SHARE,
            "k_values": list(he.K_VALUES), "award_k": list(he.AWARD_K),
            "bootstrap": {"n": he.N_BOOTSTRAP, "seed": he.BOOTSTRAP_SEED},
            "protocol": "team/03_pagerank/evaluation_protocol.md"}


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--graph", choices=("topic_census", "main_sample", "pilot_one_hop", "custom"),
                   default="topic_census")
    p.add_argument("--name", help="results folder name (required for --graph custom)")
    p.add_argument("--nodes", type=Path, help="nodes CSV for --graph custom")
    p.add_argument("--edges", type=Path, help="edges CSV for --graph custom")
    p.add_argument("--cutoff", default="2023-12-31", help="snapshot date, YYYY-MM-DD")
    p.add_argument("--output-dir", type=Path)
    p.add_argument("--stats-only", action="store_true", help="graph statistics only, no ranking")
    p.add_argument("--heldout", type=Path, help="held-out citation edges (default for custom: "
                   "heldout_reference_edges.csv next to --nodes, if present)")
    p.add_argument("--papers", type=Path, help="papers.csv for titles (default for custom: "
                   "papers.csv next to --nodes, if present)")
    p.add_argument("--awards", type=Path, help="award list CSV (paper_id, award_set, ...)")
    args = p.parse_args(argv)

    if args.graph == "custom" and not (args.name and args.nodes and args.edges):
        p.error("--graph custom needs --name, --nodes and --edges")
    if args.graph == "main_sample":
        args.stats_only = True
    if args.graph == "pilot_one_hop":
        if args.output_dir is None or args.output_dir.resolve().is_relative_to(RESULTS.resolve()):
            p.error("pilot_one_hop is for code checks only: pass an --output-dir outside results/")
    args.output_dir = args.output_dir or RESULTS / (args.name or args.graph)

    summary = run(args)
    print(f"Saved results for {summary['graph']} to {args.output_dir}")


if __name__ == "__main__":
    main()
