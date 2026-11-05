"""Quality statistics and algorithm-suitability checks for the shared datasets.

Everything here describes the collected sample. None of it is a population-level
statement about AI research. No clustering, rule mining or ranking happens here:
the checks only report whether the data could support those methods.

Run from the repository root::

    python -m src.shared.data_validation                  # main dataset
    python -m src.shared.data_validation --dataset 5k
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from itertools import combinations
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.shared.preprocessing import (
    CITATION_EDGES_COLUMNS,
    CLUSTERING_COLUMNS,
    DATASETS,
    PAPER_TOPICS_COLUMNS,
    PAPERS_COLUMNS,
    SOURCE_KEYWORD,
    SOURCE_PRIMARY_TOPIC,
    SOURCE_TOPIC,
    STATUS_OK,
    parse_list,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
PROCESSED_DIR = REPO_ROOT / "data" / "processed"
METADATA_PATH = REPO_ROOT / "data" / "raw" / "openalex_main_metadata.json"
TABLES_DIR = REPO_ROOT / "results" / "tables"
FIGURES_DIR = REPO_ROOT / "results" / "figures"
RESULT_DIRS = {
    "pilot": REPO_ROOT / "results" / "pilot_700",
    "5k": REPO_ROOT / "results" / "sample_5k",
    "main": REPO_ROOT / "results",
}

DISCOVERY_YEARS = range(2019, 2024)
HOLDOUT_YEARS = range(2024, 2026)
TOP_N_LABELS = 15

# Gates for moving to the next stage, fixed before the expansion data was seen.
MAX_ABSTRACT_GAP_POINTS = 3.0
MIN_USABLE_SHARE_PCT = 70.0
MIN_FIT_P_VALUE = 0.001
MAX_REPEATED_ABSTRACT_PCT = 0.5
# Added after review of the 5,000-paper dataset, which had no references check.
MAX_REFERENCES_Z = 3.5
FIT_DRAWS = 2000
FIT_SEED = 331

_TOKEN = re.compile(r"[a-z][a-z0-9-]+")

SERIES_COLOR = "#2a78d6"
SURFACE = "#fcfcfb"
TEXT_PRIMARY = "#0b0b0b"
TEXT_SECONDARY = "#52514e"
GRID = "#e4e3df"
SAMPLE_NOTE = "Descriptive statistics of the collected sample, not population estimates."


def load_datasets(directory: Path = PROCESSED_DIR) -> dict[str, pd.DataFrame]:
    """Load the processed CSVs. Empty cells stay empty, not NaN."""
    def read(name: str) -> pd.DataFrame:
        return pd.read_csv(directory / f"{name}.csv", keep_default_na=False)

    return {
        "papers": read("papers"),
        "paper_topics": read("paper_topics"),
        "citation_edges": read("citation_edges"),
        "clustering_documents": read("clustering_documents"),
    }


def check_schema(datasets: dict[str, pd.DataFrame]) -> list[str]:
    """Return every schema or integrity problem. An empty list means valid."""
    problems: list[str] = []
    expected = {
        "papers": PAPERS_COLUMNS,
        "paper_topics": PAPER_TOPICS_COLUMNS,
        "citation_edges": CITATION_EDGES_COLUMNS,
        "clustering_documents": CLUSTERING_COLUMNS,
    }
    for name, columns in expected.items():
        missing = set(columns) - set(datasets[name].columns)
        if missing:
            problems.append(f"{name}: missing columns {sorted(missing)}")
    if problems:
        return problems

    papers = datasets["papers"]
    paper_ids = set(papers["paper_id"])
    if papers["paper_id"].duplicated().any():
        problems.append("papers: paper_id is not unique")
    if not papers["paper_id"].astype(str).str.fullmatch(r"W\d+").all():
        problems.append("papers: paper_id not in W<digits> format")

    topics = datasets["paper_topics"]
    if not set(topics["paper_id"]) <= paper_ids:
        problems.append("paper_topics: paper_id missing from papers")
    allowed = {SOURCE_KEYWORD, SOURCE_TOPIC, SOURCE_PRIMARY_TOPIC}
    if not set(topics["topic_source"]) <= allowed:
        problems.append("paper_topics: unknown topic_source value")
    if topics.duplicated(["paper_id", "topic", "topic_source"]).any():
        problems.append("paper_topics: repeated paper-label association")

    edges = datasets["citation_edges"]
    if not set(edges["citing_paper_id"]) <= paper_ids:
        problems.append("citation_edges: citing paper missing from papers")
    if edges.duplicated(["citing_paper_id", "cited_paper_id"]).any():
        problems.append("citation_edges: repeated edge")
    flagged = edges["cited_paper_id"].isin(paper_ids)
    if not (flagged == edges["cited_paper_in_sample"].astype(bool)).all():
        problems.append("citation_edges: cited_paper_in_sample is inconsistent")

    documents = datasets["clustering_documents"]
    if not set(documents["paper_id"]) <= paper_ids:
        problems.append("clustering_documents: paper_id missing from papers")
    if (documents["combined_text"].astype(str).str.strip() == "").any():
        problems.append("clustering_documents: empty combined_text")
    return problems


def _percent(part: int, whole: int) -> float:
    return round(100 * part / whole, 2) if whole else 0.0


def isolated_papers(paper_ids: set[str], edges: pd.DataFrame) -> set[str]:
    """Papers with no internal citation to or from another sample paper."""
    internal = edges[edges["cited_paper_in_sample"].astype(bool)]
    internal = internal[internal["citing_paper_id"] != internal["cited_paper_id"]]
    linked = set(internal["citing_paper_id"]) | set(internal["cited_paper_id"])
    return paper_ids - linked


def transactions(paper_topics: pd.DataFrame, sources: set[str]) -> dict[str, set[str]]:
    """Group labels by paper. This is a count input, not an Apriori run."""
    selected = paper_topics[paper_topics["topic_source"].isin(sources)]
    return selected.groupby("paper_id")["topic"].agg(set).to_dict()


def quality_metrics(datasets: dict[str, pd.DataFrame]) -> dict[str, Any]:
    """The required data-quality statistics."""
    papers = datasets["papers"]
    topics = datasets["paper_topics"]
    edges = datasets["citation_edges"]
    documents = datasets["clustering_documents"]
    total = len(papers)

    missing_abstract = int((papers["abstract"].astype(str).str.strip() == "").sum())
    no_keywords = int((papers["keywords"].map(parse_list).map(len) == 0).sum())
    keyword_counts = papers["keywords"].map(parse_list).map(len)
    topic_counts = papers["topics"].map(parse_list).map(len)
    words = documents["combined_text"].astype(str).str.split().str.len()
    internal = edges["cited_paper_in_sample"].astype(bool)
    paper_ids = set(papers["paper_id"])
    titles = papers["title"].astype(str).str.lower().str.replace(r"\W+", " ", regex=True)

    def label_top(sources: set[str]) -> dict[str, int]:
        selected = topics[topics["topic_source"].isin(sources)]
        counts = selected["topic"].value_counts().head(10)
        return {str(k): int(v) for k, v in counts.items()}

    return {
        "scope": SAMPLE_NOTE,
        "paper_count": total,
        "papers_per_year": {
            int(k): int(v) for k, v in papers["year"].value_counts().sort_index().items()
        },
        "duplicate_paper_ids": int(papers["paper_id"].duplicated().sum()),
        "repeated_normalized_titles": int(titles[titles.str.strip() != ""].duplicated().sum()),
        "missing_titles": int((papers["title"].astype(str).str.strip() == "").sum()),
        "missing_abstracts": missing_abstract,
        "missing_abstracts_pct": _percent(missing_abstract, total),
        "abstract_status_counts": {
            str(k): int(v) for k, v in papers["abstract_status"].value_counts().items()
        },
        "missing_keywords": no_keywords,
        "missing_keywords_pct": _percent(no_keywords, total),
        "document_length_words": {
            "basis": "combined_text of clustering-eligible documents",
            "mean": round(float(words.mean()), 1) if len(words) else 0.0,
            "median": float(words.median()) if len(words) else 0.0,
            "min": int(words.min()) if len(words) else 0,
            "max": int(words.max()) if len(words) else 0,
        },
        "labels_per_paper": {
            "keywords": {int(k): int(v) for k, v in keyword_counts.value_counts().sort_index().items()},
            "topics": {int(k): int(v) for k, v in topic_counts.value_counts().sort_index().items()},
        },
        "most_frequent_labels": {
            "keywords": label_top({SOURCE_KEYWORD}),
            "topics": label_top({SOURCE_TOPIC, SOURCE_PRIMARY_TOPIC}),
            "primary_topics": label_top({SOURCE_PRIMARY_TOPIC}),
        },
        "total_citation_references": len(edges),
        "internal_citation_edges": int(internal.sum()),
        "external_citation_references": int((~internal).sum()),
        "isolated_papers": len(isolated_papers(paper_ids, edges)),
        "clustering_eligible_documents": len(documents),
    }


def clustering_suitability(datasets: dict[str, pd.DataFrame]) -> dict[str, Any]:
    """Text-side checks for K-Means. Counts terms; builds no TF-IDF model."""
    papers = datasets["papers"]
    documents = datasets["clustering_documents"]
    frequency: Counter[str] = Counter()
    for text in documents["combined_text"]:
        frequency.update(set(_TOKEN.findall(str(text).lower())))
    count = len(documents)
    usable = {t: f for t, f in frequency.items() if 2 <= f <= 0.5 * count}
    filled = sum(usable.values())
    cells = count * len(usable)
    by_type = papers.groupby("publication_type")["clustering_eligible"]
    words = documents["combined_text"].astype(str).str.split().str.len()
    return {
        "usable_documents": count,
        "usable_share_pct": _percent(count, len(papers)),
        "usable_per_year": {
            int(k): int(v) for k, v in documents["year"].value_counts().sort_index().items()
        },
        "eligible_share_by_type_pct": {
            str(k): round(100 * float(v), 1) for k, v in by_type.mean().items()
        },
        "document_length_percentiles": {
            f"p{q}": float(words.quantile(q / 100)) for q in (5, 25, 50, 75, 95)
        },
        "vocabulary_all_terms": len(frequency),
        "vocabulary_df_at_least_2": sum(f >= 2 for f in frequency.values()),
        "vocabulary_df_at_least_5": sum(f >= 5 for f in frequency.values()),
        "matrix_terms_df_2_to_50pct": len(usable),
        "matrix_density_pct": round(100 * filled / cells, 3) if cells else 0.0,
        "note": "Terms counted before stop-word removal.",
    }


def label_variants(labels: set[str]) -> list[list[str]]:
    """Group labels differing only by case, hyphens or a plural ending."""
    groups: dict[str, set[str]] = {}
    for label in labels:
        words = label.lower().replace("-", " ").split()
        key = " ".join(w[:-1] if len(w) > 3 and w.endswith("s") else w for w in words)
        groups.setdefault(key, set()).add(label)
    return sorted(sorted(g) for g in groups.values() if len(g) > 1)


def _label_view(baskets: dict[str, set[str]]) -> dict[str, Any]:
    frequency = Counter(label for basket in baskets.values() for label in basket)
    pairs = Counter(
        pair for basket in baskets.values() for pair in combinations(sorted(basket), 2)
    )
    count = len(baskets)

    def pairs_at(share: float) -> int:
        # At least 2 papers: on small datasets a share can round down to one.
        return sum(v >= max(2, share * count) for v in pairs.values())

    return {
        "transactions": count,
        "transactions_with_2_plus_labels": sum(len(b) >= 2 for b in baskets.values()),
        "mean_labels_per_transaction": round(
            sum(map(len, baskets.values())) / count, 2
        ) if count else 0.0,
        "unique_labels": len(frequency),
        "labels_seen_once": sum(v == 1 for v in frequency.values()),
        "labels_seen_once_pct": _percent(
            sum(v == 1 for v in frequency.values()), len(frequency)
        ),
        "labels_in_at_least_1pct_of_papers": sum(v >= 0.01 * count for v in frequency.values()),
        "labels_in_at_least_2pct_of_papers": sum(v >= 0.02 * count for v in frequency.values()),
        "labels_in_at_least_5pct_of_papers": sum(v >= 0.05 * count for v in frequency.values()),
        "label_pairs_in_at_least_5_papers": sum(v >= 5 for v in pairs.values()),
        "label_pairs_in_at_least_10_papers": sum(v >= 10 for v in pairs.values()),
        "label_pairs_in_at_least_0_1pct_of_papers": pairs_at(0.001),
        "label_pairs_in_at_least_0_5pct_of_papers": pairs_at(0.005),
        "label_pairs_in_at_least_1pct_of_papers": pairs_at(0.01),
    }


def apriori_suitability(datasets: dict[str, pd.DataFrame]) -> dict[str, Any]:
    """Transaction-side checks for Apriori. Counts only; mines no rules."""
    topics = datasets["paper_topics"]
    keyword_baskets = transactions(topics, {SOURCE_KEYWORD})
    topic_baskets = transactions(topics, {SOURCE_TOPIC, SOURCE_PRIMARY_TOPIC})
    years = topics.drop_duplicates("paper_id").set_index("paper_id")["year"]

    def period(baskets: dict[str, set[str]], span: range) -> dict[str, Any]:
        subset = {p: b for p, b in baskets.items() if years[p] in span}
        return _label_view(subset)

    variants = label_variants(set(topics.loc[topics["topic_source"] == SOURCE_KEYWORD, "topic"]))
    discovery = {k for k, b in keyword_baskets.items() if years[k] in DISCOVERY_YEARS}
    holdout = {k for k, b in keyword_baskets.items() if years[k] in HOLDOUT_YEARS}
    discovery_labels = {x for k in discovery for x in keyword_baskets[k]}
    holdout_labels = {x for k in holdout for x in keyword_baskets[k]}
    return {
        "keywords": _label_view(keyword_baskets),
        "topics": _label_view(topic_baskets),
        "keywords_discovery_2019_2023": period(keyword_baskets, DISCOVERY_YEARS),
        "keywords_holdout_2024_2025": period(keyword_baskets, HOLDOUT_YEARS),
        "topics_discovery_2019_2023": period(topic_baskets, DISCOVERY_YEARS),
        "topics_holdout_2024_2025": period(topic_baskets, HOLDOUT_YEARS),
        "keyword_labels_shared_by_both_periods": len(discovery_labels & holdout_labels),
        "keyword_variant_groups": len(variants),
        "keyword_variant_examples": variants[:15],
    }


def largest_component(edges: pd.DataFrame) -> int:
    """Size of the largest weakly connected component (union-find)."""
    parent: dict[str, str] = {}

    def find(node: str) -> str:
        parent.setdefault(node, node)
        while parent[node] != node:
            parent[node] = parent[parent[node]]
            node = parent[node]
        return node

    for citing, cited in zip(edges["citing_paper_id"], edges["cited_paper_id"]):
        parent[find(citing)] = find(cited)
    sizes = Counter(find(node) for node in list(parent))
    return max(sizes.values(), default=0)


def pagerank_suitability(
    datasets: dict[str, pd.DataFrame], metadata: dict[str, Any] | None = None
) -> dict[str, Any]:
    """Graph-side checks for PageRank. Measures structure; computes no ranks."""
    papers = datasets["papers"]
    edges = datasets["citation_edges"]
    paper_ids = set(papers["paper_id"])
    count = len(papers)
    internal_mask = edges["cited_paper_in_sample"].astype(bool)
    internal = edges[internal_mask]
    external = edges[~internal_mask]
    in_degree = external["cited_paper_id"].value_counts()
    possible = count * (count - 1)
    with_references = int((papers["referenced_works_count"] > 0).sum())

    result: dict[str, Any] = {
        "records_with_references": with_references,
        "records_with_references_pct": _percent(with_references, count),
        "records_without_references": count - with_references,
        "references_per_paper_mean": round(float(papers["referenced_works_count"].mean()), 1),
        "references_per_citing_paper_median": float(
            papers.loc[papers["referenced_works_count"] > 0, "referenced_works_count"].median()
        ) if with_references else 0.0,
        "internal_edges": len(internal),
        "isolated_nodes": len(isolated_papers(paper_ids, edges)),
        "isolated_nodes_pct": _percent(len(isolated_papers(paper_ids, edges)), count),
        "internal_graph_density": len(internal) / possible if possible else 0.0,
        "largest_internal_component": largest_component(internal),
        "distinct_external_works": int(external["cited_paper_id"].nunique()),
        "external_works_cited_by_2_plus_sample_papers": int((in_degree >= 2).sum()),
        "external_works_cited_by_5_plus_sample_papers": int((in_degree >= 5).sum()),
        "max_sample_citations_to_one_external_work": int(in_degree.max()) if len(in_degree) else 0,
        "graph_with_external_nodes": {
            "nodes": len(paper_ids | set(edges["cited_paper_id"])),
            "edges": len(edges),
        },
    }
    if metadata:
        population = sum(s["population_matching_filter"] for s in metadata["per_year"])
        fraction = count / population
        result["population_matching_definition"] = population
        result["sample_fraction_of_population"] = fraction
        result["upper_bound_expected_internal_edges"] = round(len(edges) * fraction, 1)
    return result


def _styled_axes(ax: plt.Axes, title: str, xlabel: str, ylabel: str) -> None:
    ax.set_facecolor(SURFACE)
    ax.set_title(title, loc="left", fontsize=12, color=TEXT_PRIMARY, pad=10)
    ax.set_xlabel(xlabel, color=TEXT_SECONDARY, fontsize=9)
    ax.set_ylabel(ylabel, color=TEXT_SECONDARY, fontsize=9)
    ax.tick_params(colors=TEXT_SECONDARY, labelsize=8, length=0)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.set_axisbelow(True)


def _finish(fig: plt.Figure, path: Path, note: str = SAMPLE_NOTE) -> None:
    fig.patch.set_facecolor(SURFACE)
    fig.text(0.01, 0.01, note, fontsize=7.5, color=TEXT_SECONDARY)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(path, dpi=160, facecolor=SURFACE)
    plt.close(fig)


def _histogram(values: pd.Series, title: str, xlabel: str, path: Path, bins: Any = 25) -> None:
    fig, ax = plt.subplots(figsize=(7, 3.8))
    ax.hist(values, bins=bins, color=SERIES_COLOR, edgecolor=SURFACE, linewidth=1)
    ax.grid(axis="y", color=GRID, linewidth=0.7)
    _styled_axes(ax, title, xlabel, "Papers")
    median = float(values.median())
    ax.axvline(median, color=TEXT_PRIMARY, linewidth=1, linestyle="--")
    ax.text(
        median, ax.get_ylim()[1], f" median {median:.0f}", fontsize=8,
        color=TEXT_PRIMARY, va="top",
    )
    _finish(fig, path)


def _ranked_bars(ax: plt.Axes, counts: pd.Series, title: str) -> None:
    ordered = counts.sort_values()
    ax.barh(ordered.index, ordered.values, color=SERIES_COLOR, height=0.68)
    for position, value in enumerate(ordered.values):
        ax.text(value, position, f" {value}", va="center", fontsize=7.5, color=TEXT_SECONDARY)
    _styled_axes(ax, title, "Papers in sample", "")
    ax.tick_params(axis="y", labelsize=7.5, labelcolor=TEXT_PRIMARY)
    ax.xaxis.set_visible(False)
    ax.spines["bottom"].set_visible(False)


def write_figures(
    datasets: dict[str, pd.DataFrame],
    metadata: dict[str, Any] | None,
    directory: Path = FIGURES_DIR,
) -> list[Path]:
    """Render descriptive figures and return their paths."""
    directory.mkdir(parents=True, exist_ok=True)
    papers = datasets["papers"]
    topics = datasets["paper_topics"]
    paths = {
        name: directory / f"{name}.png"
        for name in (
            "population_by_year",
            "document_length_distribution",
            "keywords_per_paper",
            "top_labels",
            "field_availability",
            "references_per_paper",
        )
    }

    if metadata:
        stats = pd.DataFrame(metadata["per_year"])
        fig, ax = plt.subplots(figsize=(7, 3.8))
        bars = ax.bar(stats["year"].astype(str), stats["population_matching_filter"],
                      color=SERIES_COLOR, width=0.62)
        ax.bar_label(bars, labels=[f"{v / 1000:.0f}k" for v in stats["population_matching_filter"]],
                     fontsize=8, color=TEXT_SECONDARY, padding=2)
        ax.grid(axis="y", color=GRID, linewidth=0.7)
        _styled_axes(ax, "OpenAlex works matching the AI definition, by year",
                     "Publication year", "Works in OpenAlex")
        ax.yaxis.set_major_formatter(lambda v, _: f"{v / 1000:.0f}k")
        _finish(fig, paths["population_by_year"],
                "API counts on the collection date. Sampling quotas are equal per year by "
                "design. Indexing and labelling effects apply.")

    _histogram(
        datasets["clustering_documents"]["combined_text"].astype(str).str.split().str.len(),
        "Length of clustering-eligible documents", "Words in title and abstract",
        paths["document_length_distribution"],
    )

    keyword_counts = papers["keywords"].map(parse_list).map(len)
    per_count = keyword_counts.value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(7, 3.8))
    ax.bar(per_count.index, per_count.values, color=SERIES_COLOR, width=0.72)
    ax.grid(axis="y", color=GRID, linewidth=0.7)
    _styled_axes(ax, "OpenAlex keywords per paper", "Keywords on a paper", "Papers")
    _finish(fig, paths["keywords_per_paper"],
            f"{SAMPLE_NOTE} Every paper has exactly 3 OpenAlex topics, so topics are not shown.")

    keywords = topics.loc[topics["topic_source"] == SOURCE_KEYWORD, "topic"].value_counts()
    primary = topics.loc[topics["topic_source"] == SOURCE_PRIMARY_TOPIC, "topic"].value_counts()
    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    _ranked_bars(axes[0], keywords.head(TOP_N_LABELS), "Most frequent keywords")
    _ranked_bars(axes[1], primary.head(TOP_N_LABELS), "Most frequent primary topics")
    _finish(fig, paths["top_labels"])

    total = len(papers)
    availability = pd.Series(
        {
            "References": int((papers["referenced_works_count"] > 0).sum()),
            "Usable abstract": int((papers["abstract_status"] == STATUS_OK).sum()),
            "Any abstract": int((papers["abstract"].astype(str).str.strip() != "").sum()),
            "Keywords": int((papers["keywords"].map(parse_list).map(len) > 0).sum()),
            "Topics": int((papers["topics"].map(parse_list).map(len) > 0).sum()),
            "Title": int((papers["title"].astype(str).str.strip() != "").sum()),
        }
    ).sort_values()
    fig, ax = plt.subplots(figsize=(7, 3.4))
    ax.barh(availability.index, 100 * availability.values / total, color=SERIES_COLOR, height=0.62)
    for position, value in enumerate(availability.values):
        ax.text(100 * value / total, position, f" {100 * value / total:.1f}%", va="center",
                fontsize=8, color=TEXT_SECONDARY)
    ax.set_xlim(0, 112)
    _styled_axes(ax, "Field availability across the sample", "Share of papers (%)", "")
    ax.tick_params(axis="y", labelcolor=TEXT_PRIMARY)
    _finish(fig, paths["field_availability"])

    _histogram(
        papers["referenced_works_count"],
        "References per paper", "Referenced works listed by OpenAlex",
        paths["references_per_paper"],
        bins=range(0, int(papers["referenced_works_count"].quantile(0.99)) + 6, 5),
    )
    return [path for path in paths.values() if path.exists()]


def write_tables(datasets: dict[str, pd.DataFrame], directory: Path = TABLES_DIR) -> None:
    """Save the tabular summaries."""
    directory.mkdir(parents=True, exist_ok=True)
    papers = datasets["papers"]
    topics = datasets["paper_topics"]
    edges = datasets["citation_edges"]

    papers["year"].value_counts().sort_index().rename_axis("year").rename("papers").to_csv(
        directory / "papers_per_year.csv"
    )
    pd.crosstab(papers["year"], papers["abstract_status"]).to_csv(
        directory / "abstract_status_by_year.csv"
    )
    pd.crosstab(papers["publication_type"], papers["abstract_status"]).to_csv(
        directory / "abstract_status_by_type.csv"
    )
    counts = (
        topics.groupby(["topic_source", "topic"]).size().rename("papers").reset_index()
        .sort_values(["topic_source", "papers", "topic"], ascending=[True, False, True])
    )
    counts.to_csv(directory / "label_frequencies.csv", index=False)
    per_paper = topics.groupby(["paper_id", "topic_source"]).size().rename("labels").reset_index()
    per_paper.groupby(["topic_source", "labels"]).size().rename("papers").reset_index().to_csv(
        directory / "labels_per_paper.csv", index=False
    )
    external = edges[~edges["cited_paper_in_sample"].astype(bool)]
    external["cited_paper_id"].value_counts().rename_axis("cited_paper_id").rename(
        "citations_from_sample"
    ).head(50).to_csv(directory / "most_referenced_external_works.csv")


def temporal_suitability(datasets: dict[str, pd.DataFrame]) -> dict[str, Any]:
    """How much per-year detail the sample can carry. Runs no trend analysis."""
    papers = datasets["papers"]
    topics = datasets["paper_topics"]
    per_year = papers.groupby("year").size()
    smallest = int(per_year.min())
    primary = topics[topics["topic_source"] == SOURCE_PRIMARY_TOPIC]
    cells = primary.groupby(["topic", "year"]).size().unstack(fill_value=0)
    keywords = topics[topics["topic_source"] == SOURCE_KEYWORD]
    keyword_cells = keywords.groupby(["topic", "year"]).size().unstack(fill_value=0)
    label_counts = papers["keywords"].map(parse_list).map(len)
    return {
        "smallest_year_papers": smallest,
        "margin_of_error_95pct_points": {
            "for_a_50pct_share": round(196 * (0.25 / smallest) ** 0.5, 2),
            "for_a_5pct_share": round(196 * (0.0475 / smallest) ** 0.5, 2),
            "for_a_1pct_share": round(196 * (0.0099 / smallest) ** 0.5, 2),
        },
        "primary_topics_with_10_plus_papers_every_year": int((cells >= 10).all(axis=1).sum()),
        "primary_topics_with_30_plus_papers_every_year": int((cells >= 30).all(axis=1).sum()),
        "keywords_with_10_plus_papers_every_year": int((keyword_cells >= 10).all(axis=1).sum()),
        "keywords_per_paper_by_year": {
            int(k): round(float(v), 2) for k, v in label_counts.groupby(papers["year"]).mean().items()
        },
    }


def definition_conformance(papers: pd.DataFrame, metadata: dict[str, Any]) -> dict[str, Any]:
    """Check every paper against the recorded definition and quotas."""
    definition = metadata["definition"]
    quotas = {row["year"]: row["target"] for row in metadata["per_year"]}
    counts = papers["year"].value_counts().to_dict()
    return {
        "papers_outside_topic_list": int(
            (~papers["primary_topic_id"].isin(definition["included_topic_ids"])).sum()
        ),
        "papers_outside_years": int((~papers["year"].isin(list(quotas))).sum()),
        "papers_with_other_type": int(
            (~papers["publication_type"].isin(definition["publication_types"])).sum()
        ),
        "papers_with_other_language": int((papers["language"] != definition["language"]).sum()),
        "years_off_quota": {
            int(year): int(counts.get(year, 0))
            for year, quota in quotas.items()
            if counts.get(year, 0) != quota
        },
    }


def text_repeats(papers: pd.DataFrame) -> dict[str, Any]:
    """Find one abstract under several IDs: boilerplate, or the same work twice."""
    usable = papers[papers["abstract_status"] == STATUS_OK]
    normal = usable["abstract"].astype(str).str.lower().str.replace(r"\W+", " ", regex=True)
    sizes = normal.str.strip().value_counts()
    repeated = sizes[sizes > 1]
    titles = papers["title"].astype(str).str.lower().str.replace(r"\W+", " ", regex=True).str.strip()
    title_sizes = titles[titles != ""].value_counts()
    title_sizes = title_sizes[title_sizes > 1]
    return {
        "repeated_abstract_groups": len(repeated),
        "papers_in_repeated_abstract_groups": int(repeated.sum()),
        "papers_in_repeated_abstract_groups_pct": _percent(int(repeated.sum()), len(papers)),
        "repeated_title_groups": len(title_sizes),
        "papers_in_repeated_title_groups": int(title_sizes.sum()),
        "most_repeated_titles": {str(k): int(v) for k, v in title_sizes.head(8).items()},
        "repeated_abstract_examples": [text[:90] for text in repeated.index[:6]],
    }


def _distribution_fit(
    observed: pd.Series, population: pd.Series, rng: np.random.Generator
) -> dict[str, float]:
    """Compare a sample to population shares by total variation distance.

    The p-value is simulated: the share of random samples of the same size,
    drawn from the population shares, that differ from them at least as much.
    """
    shares = population / population.sum()
    size = int(observed.sum())
    aligned = observed.reindex(shares.index, fill_value=0)
    distance = 0.5 * float((aligned / size - shares).abs().sum())
    outside = int(observed.sum() - aligned.sum())
    simulated = rng.multinomial(size, shares.to_numpy(), FIT_DRAWS) / size
    null = 0.5 * np.abs(simulated - shares.to_numpy()).sum(axis=1)
    return {
        "tvd": round(distance, 4),
        "null_tvd_median": round(float(np.median(null)), 4),
        # Unrounded: rounding must not be able to turn a fail into a pass.
        "p_value": float((1 + (null >= distance).sum()) / (FIT_DRAWS + 1)),
        "sample_records_outside_population_groups": outside,
    }


def representativeness(papers: pd.DataFrame, tables_dir: Path = TABLES_DIR) -> pd.DataFrame:
    """Compare each year of the sample with OpenAlex population counts.

    This is the test of the assumption that OpenAlex sampling behaves like a
    uniform random draw.
    """
    rng = np.random.default_rng(FIT_SEED)
    by_year = pd.read_csv(tables_dir / "population_by_year.csv").set_index("year")
    topics = pd.read_csv(tables_dir / "population_by_topic_year.csv")
    types = pd.read_csv(tables_dir / "population_by_type_year.csv")
    rows = []
    for year, group in papers.groupby("year"):
        size = len(group)
        topic_fit = _distribution_fit(
            group["primary_topic_id"].value_counts(),
            topics[topics["year"] == year].set_index("topic_id")["population"],
            rng,
        )
        type_fit = _distribution_fit(
            group["publication_type"].value_counts(),
            types[types["year"] == year].set_index("type")["population"],
            rng,
        )
        abstract = float((group["abstract_status"] != "missing").mean())
        references = float((group["referenced_works_count"] > 0).mean())
        share = float(by_year.loc[year, "references_share"])
        rows.append(
            {
                "year": int(year),
                "papers": size,
                "topic_tvd": topic_fit["tvd"],
                "topic_null_tvd_median": topic_fit["null_tvd_median"],
                "topic_fit_p": topic_fit["p_value"],
                "type_tvd": type_fit["tvd"],
                "type_fit_p": type_fit["p_value"],
                "abstract_share_sample": round(abstract, 4),
                "abstract_share_population": by_year.loc[year, "abstract_share"],
                "abstract_gap_points": round(
                    100 * (abstract - by_year.loc[year, "abstract_share"]), 2
                ),
                "references_share_sample": round(references, 4),
                "references_share_population": by_year.loc[year, "references_share"],
                "references_gap_points": round(
                    100 * (references - by_year.loc[year, "references_share"]), 2
                ),
                "references_z": round((references - share) / (share * (1 - share) / size) ** 0.5, 2),
            }
        )
    return pd.DataFrame(rows)


def stage_gates(
    papers: pd.DataFrame,
    problems: list[str],
    conformance: dict[str, Any],
    fit: pd.DataFrame,
    repeats: dict[str, Any],
    usable_pct: float,
) -> list[dict[str, Any]]:
    """Pass or fail checks that decide whether the next stage may run."""
    outside = (
        conformance["papers_outside_topic_list"]
        + conformance["papers_outside_years"]
        + conformance["papers_with_other_type"]
        + conformance["papers_with_other_language"]
    )
    worst_gap = float(fit["abstract_gap_points"].abs().max())
    worst_p = float(fit[["topic_fit_p", "type_fit_p"]].min().min())
    worst_z = float(fit["references_z"].abs().max())
    gates = [
        ("schema valid", not problems, len(problems), "0 problems"),
        ("unique paper IDs", not papers["paper_id"].duplicated().any(),
         int(papers["paper_id"].duplicated().sum()), "0 duplicates"),
        ("yearly quotas met", not conformance["years_off_quota"],
         len(conformance["years_off_quota"]), "0 years off quota"),
        ("definition respected", outside == 0, outside, "0 papers outside it"),
        ("abstract gap to population", worst_gap <= MAX_ABSTRACT_GAP_POINTS, worst_gap,
         f"at most {MAX_ABSTRACT_GAP_POINTS} points in every year"),
        ("sample fits population", worst_p >= MIN_FIT_P_VALUE, worst_p,
         f"topic and type p at least {MIN_FIT_P_VALUE} in every year"),
        ("references match population", worst_z <= MAX_REFERENCES_Z, worst_z,
         f"within {MAX_REFERENCES_Z} standard errors in every year (added after the 5k review)"),
        ("usable text", usable_pct >= MIN_USABLE_SHARE_PCT, usable_pct,
         f"at least {MIN_USABLE_SHARE_PCT}%"),
        ("repeated abstracts",
         repeats["papers_in_repeated_abstract_groups_pct"] <= MAX_REPEATED_ABSTRACT_PCT,
         repeats["papers_in_repeated_abstract_groups_pct"],
         f"at most {MAX_REPEATED_ABSTRACT_PCT}% of papers"),
    ]
    return [
        {"gate": name, "passed": bool(ok), "value": value, "rule": rule}
        for name, ok, value, rule in gates
    ]


def write_sample_population_table(papers: pd.DataFrame, directory: Path, tables_dir: Path) -> None:
    """Topic shares per year, side by side with the population."""
    population = pd.read_csv(tables_dir / "population_by_topic_year.csv")
    counts = papers.groupby(["year", "primary_topic_id"]).size().rename("sample_papers")
    table = population.merge(
        counts.reset_index(), how="left",
        left_on=["year", "topic_id"], right_on=["year", "primary_topic_id"],
    ).drop(columns="primary_topic_id")
    table["sample_papers"] = table["sample_papers"].fillna(0).astype(int)
    totals = table.groupby("year")
    table["population_share"] = (table["population"] / totals["population"].transform("sum")).round(5)
    table["sample_share"] = (table["sample_papers"] / totals["sample_papers"].transform("sum")).round(5)
    table.to_csv(directory / "topic_sample_vs_population.csv", index=False, lineterminator="\n")


def run_dataset_validation(name: str = "main") -> dict[str, Any]:
    """Validate a dataset version, including the gates for the next stage."""
    if name == "pilot":
        raise ValueError("The pilot's results are frozen in results/pilot_700/.")
    spec = DATASETS[name]
    root = RESULT_DIRS[name]
    tables_dir, figures_dir = root / "tables", root / "figures"
    results = run_validation(spec.output_dir, spec.metadata_path, tables_dir, figures_dir)
    datasets = load_datasets(spec.output_dir)
    results["suitability"]["temporal"] = temporal_suitability(datasets)
    (tables_dir / "suitability_metrics.json").write_text(
        json.dumps(results["suitability"], indent=2, ensure_ascii=False), encoding="utf-8"
    )

    papers = datasets["papers"]
    metadata = json.loads(spec.metadata_path.read_text(encoding="utf-8"))
    conformance = definition_conformance(papers, metadata)
    repeats = text_repeats(papers)
    fit = representativeness(papers)
    fit.to_csv(tables_dir / "representativeness_by_year.csv", index=False, lineterminator="\n")
    write_sample_population_table(papers, tables_dir, TABLES_DIR)
    gates = stage_gates(
        papers,
        results["quality"]["schema_problems"],
        conformance,
        fit,
        repeats,
        results["suitability"]["kmeans"]["usable_share_pct"],
    )
    checks = {"conformance": conformance, "text_repeats": repeats, "gates": gates}
    (tables_dir / "stage_gates.json").write_text(
        json.dumps(checks, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    results["checks"] = checks
    return results


def run_validation(
    processed_dir: Path = PROCESSED_DIR,
    metadata_path: Path = METADATA_PATH,
    tables_dir: Path = TABLES_DIR,
    figures_dir: Path = FIGURES_DIR,
) -> dict[str, Any]:
    """Run every check and write tables, figures and JSON summaries."""
    datasets = load_datasets(processed_dir)
    problems = check_schema(datasets)
    metadata = (
        json.loads(metadata_path.read_text(encoding="utf-8")) if metadata_path.exists() else None
    )
    summary = {"schema_problems": problems, **quality_metrics(datasets)}
    suitability = {
        "scope": SAMPLE_NOTE,
        "kmeans": clustering_suitability(datasets),
        "apriori": apriori_suitability(datasets),
        "pagerank": pagerank_suitability(datasets, metadata),
    }
    tables_dir.mkdir(parents=True, exist_ok=True)
    (tables_dir / "data_quality_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (tables_dir / "suitability_metrics.json").write_text(
        json.dumps(suitability, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    write_tables(datasets, tables_dir)
    write_figures(datasets, metadata, figures_dir)
    return {"quality": summary, "suitability": suitability}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Validate the shared processed datasets")
    parser.add_argument("--dataset", choices=("5k", "main"), default="main")
    args = parser.parse_args(argv)
    results = run_dataset_validation(args.dataset)
    print(json.dumps(results, indent=2, ensure_ascii=False))
    gates = results.get("checks", {}).get("gates", [])
    failed = results["quality"]["schema_problems"] or [g for g in gates if not g["passed"]]
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
