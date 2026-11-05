"""Compare the 700, 5,000 and 20,000-paper datasets, and verify a local copy.

Run from the repository root::

    python -m src.shared.dataset_comparison              # write the comparison
    python -m src.shared.dataset_comparison --verify     # check files by hash
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd

from src.shared.data_validation import (
    FIGURES_DIR,
    GRID,
    SURFACE,
    TABLES_DIR,
    TEXT_PRIMARY,
    TEXT_SECONDARY,
    _styled_axes,
    apriori_suitability,
    clustering_suitability,
    largest_component,
    load_datasets,
    quality_metrics,
    temporal_suitability,
)
from src.shared.dataset_collection import definition_fingerprint
from src.shared.preprocessing import DATASETS, PROCESSED_DIR, file_sha256

VERSIONS = {"pilot_700": "pilot", "sample_5k": "5k", "main_20k": "main"}
# Categorical slots 1-6 of the project palette, in order, validated on SURFACE.
AREA_COLORS = {
    "Machine Learning": "#2a78d6",
    "Natural Language Processing": "#eb6834",
    "Large Language Models": "#1baf7a",
    "Computer Vision": "#eda100",
    "Robotics": "#e87ba4",
    "AI Agents": "#008300",
}


def describe(directory: Path) -> dict[str, Any]:
    """Every compared measure for one dataset folder. Trains no model."""
    data = load_datasets(directory)
    quality = quality_metrics(data)
    kmeans = clustering_suitability(data)
    apriori = apriori_suitability(data)
    temporal = temporal_suitability(data)
    edges = data["citation_edges"]
    internal = edges[edges["cited_paper_in_sample"].astype(bool)]
    count = quality["paper_count"]
    keywords, topics = apriori["keywords"], apriori["topics"]
    return {
        "papers": count,
        "papers_per_year": min(quality["papers_per_year"].values()),
        "duplicate_ids": quality["duplicate_paper_ids"],
        "missing_abstracts_pct": quality["missing_abstracts_pct"],
        "missing_keywords_pct": quality["missing_keywords_pct"],
        "usable_documents": kmeans["usable_documents"],
        "usable_share_pct": kmeans["usable_share_pct"],
        "smallest_usable_year": min(kmeans["usable_per_year"].values()),
        "median_document_words": quality["document_length_words"]["median"],
        "terms_in_2_or_more_documents": kmeans["vocabulary_df_at_least_2"],
        "terms_in_5_or_more_documents": kmeans["vocabulary_df_at_least_5"],
        "matrix_density_pct": kmeans["matrix_density_pct"],
        "unique_keywords": keywords["unique_labels"],
        "keywords_seen_once_pct": keywords["labels_seen_once_pct"],
        "keyword_pairs_in_5_plus_papers": keywords["label_pairs_in_at_least_5_papers"],
        "keyword_pairs_in_0_1pct_of_papers": keywords["label_pairs_in_at_least_0_1pct_of_papers"],
        "unique_topics": topics["unique_labels"],
        "topic_pairs_in_5_plus_papers": topics["label_pairs_in_at_least_5_papers"],
        "topic_pairs_in_0_5pct_of_papers": topics["label_pairs_in_at_least_0_5pct_of_papers"],
        "topic_pairs_in_1pct_of_papers": topics["label_pairs_in_at_least_1pct_of_papers"],
        "holdout_topic_pairs_in_5_plus_papers": apriori["topics_holdout_2024_2025"][
            "label_pairs_in_at_least_5_papers"
        ],
        "holdout_keyword_pairs_in_5_plus_papers": apriori["keywords_holdout_2024_2025"][
            "label_pairs_in_at_least_5_papers"
        ],
        "primary_topics_30_plus_papers_every_year": temporal[
            "primary_topics_with_30_plus_papers_every_year"
        ],
        "keywords_10_plus_papers_every_year": temporal["keywords_with_10_plus_papers_every_year"],
        "margin_of_error_50pct_share_points": temporal["margin_of_error_95pct_points"][
            "for_a_50pct_share"
        ],
        "citation_references": quality["total_citation_references"],
        "internal_citation_edges": quality["internal_citation_edges"],
        "isolated_papers_pct": round(100 * quality["isolated_papers"] / count, 2),
        "largest_internal_component": largest_component(internal),
        "csv_megabytes": round(
            sum((directory / f"{name}.csv").stat().st_size for name in data) / 1_000_000, 1
        ),
    }


def write_comparison() -> pd.DataFrame:
    table = pd.DataFrame({name: describe(DATASETS[key].output_dir) for name, key in VERSIONS.items()})
    table.index.name = "measure"
    table.to_csv(TABLES_DIR / "dataset_comparison.csv", lineterminator="\n")
    return table


def write_reach_figure() -> Path:
    """Share of each area's phrase matches that the fixed definition reaches."""
    reach = pd.read_csv(TABLES_DIR / "ai_definition_reach_by_year.csv")
    fig, ax = plt.subplots(figsize=(8.2, 4.4))
    ends = reach[reach["year"] == reach["year"].max()].sort_values("reach")
    placed: dict[str, float] = {}
    last = -1.0
    for area, value in zip(ends["area"], 100 * ends["reach"]):
        last = max(value, last + 3.2)
        placed[area] = last
    for area, color in AREA_COLORS.items():
        group = reach[reach["area"] == area]
        ax.plot(group["year"], 100 * group["reach"], color=color, linewidth=2,
                marker="o", markersize=4.5, label=area)
        ax.text(group["year"].max() + 0.12, placed[area], area, fontsize=8,
                color=TEXT_PRIMARY, va="center")
    ax.grid(axis="y", color=GRID, linewidth=0.7)
    ax.set_xlim(reach["year"].min() - 0.2, reach["year"].max() + 1.75)
    ax.set_ylim(0, 80)
    ax.set_xticks(sorted(reach["year"].unique()))
    _styled_axes(ax, "The fixed AI definition reaches less of most areas each year",
                 "Publication year", "Phrase matches inside the definition (%)")
    ax.set_title(ax.get_title(loc="left"), loc="left", fontsize=12, color=TEXT_PRIMARY, pad=40)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncols=3, frameon=False, fontsize=7.5,
              labelcolor=TEXT_SECONDARY, handlelength=1.6, columnspacing=1.2)
    fig.patch.set_facecolor(SURFACE)
    fig.text(0.01, 0.01,
             "Phrase searches also match applied work, so this is a relative measure, "
             "not recall. Early large language model counts are very small.",
             fontsize=7.5, color=TEXT_SECONDARY)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    path = FIGURES_DIR / "definition_reach_by_year.png"
    fig.savefig(path, dpi=160, facecolor=SURFACE)
    plt.close(fig)
    return path


def verify_manifest(directory: Path = PROCESSED_DIR) -> list[str]:
    """Return every file that differs from the dataset manifest."""
    manifest = json.loads((directory / "dataset_manifest.json").read_text(encoding="utf-8"))
    problems = []
    if manifest["definition_fingerprint"] != definition_fingerprint():
        problems.append("AI definition in the code differs from the one used to collect")
    for name, entry in manifest["files"].items():
        path = directory / name
        if not path.exists():
            problems.append(f"{name}: missing")
        elif file_sha256(path) != entry["sha256"]:
            problems.append(f"{name}: hash differs")
    return problems


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Compare or verify dataset versions")
    parser.add_argument("--verify", action="store_true", help="check files against the manifest")
    args = parser.parse_args(argv)
    if args.verify:
        problems = verify_manifest()
        print("\n".join(problems) or "All dataset files match the manifest.")
        return 1 if problems else 0
    print(write_comparison().to_string())
    print(write_reach_figure())
    return 0


if __name__ == "__main__":
    sys.exit(main())
