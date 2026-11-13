"""Report figures, drawn only from the saved result tables.

Every figure has a CSV next to it in ``results/tables`` so its numbers can be
checked. Colours follow a validated colour-blind-aware categorical order;
more than three series are never distinguished by colour alone.
"""

from __future__ import annotations

import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

SERIES = ["#2a78d6", "#eb6834", "#1baf7a"]
INK, INK_2, MUTED = "#0b0b0b", "#52514e", "#898781"
GRID, AXIS, SURFACE, NEUTRAL = "#e1e0d9", "#c3c2b7", "#ffffff", "#c3c2b7"
DIVERGING_LOW, DIVERGING_HIGH = "#2a78d6", "#e34948"
BLUES = LinearSegmentedColormap.from_list(
    "atlas_blues", ["#f4f8fd", "#cde2fb", "#86b6ef", "#3987e5", "#256abf", "#184f95", "#0d366b"])
REPRESENTATION_NAMES = {
    "title_abstract_tfidf": "Title + abstract, TF-IDF",
    "title_tfidf": "Title only, TF-IDF",
    "title_abstract_counts": "Title + abstract, raw counts",
}
REPRESENTATION_COLORS = {
    "title_abstract_tfidf": SERIES[0],
    "title_tfidf": SERIES[1],
    "title_abstract_counts": SERIES[2],
}
DPI = 200


def _representation_color(name: str, index: int) -> str:
    return REPRESENTATION_COLORS.get(name, SERIES[index % len(SERIES)])


def _style() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Segoe UI", "DejaVu Sans", "Arial", "sans-serif"],
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "axes.edgecolor": AXIS,
        "axes.labelcolor": INK_2,
        "axes.titlecolor": INK,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.6,
        "xtick.color": INK_2,
        "ytick.color": INK_2,
        "legend.frameon": False,
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
        "savefig.facecolor": SURFACE,
    })


def _save(fig: plt.Figure, path: Path, note: str | None = None) -> Path:
    if note:
        fig.text(0.01, -0.01, note, fontsize=8, color=MUTED, ha="left", va="top", wrap=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    return path


def cluster_names(summary: pd.DataFrame, max_length: int = 38) -> dict[int, str]:
    """``C3 Suggested label`` (or the term label when no reviewed label exists)."""
    names = {}
    for row in summary.itertuples():
        text = row.suggested_label if isinstance(row.suggested_label, str) and row.suggested_label else row.term_label
        text = text if len(text) <= max_length else text[: max_length - 1] + "…"
        names[int(row.cluster_id)] = f"C{row.cluster_id} {text}"
    return names


def plot_eligibility(eligibility: pd.DataFrame, path: Path) -> Path:
    """Figure 1: clustering-eligible versus non-eligible papers per year."""
    _style()
    fig, ax = plt.subplots(figsize=(7.5, 4))
    years = np.arange(len(eligibility))
    ax.set_xticks(years, eligibility["year"].astype(str))
    ax.bar(years, eligibility["eligible"], color=SERIES[0], width=0.62, label="Usable title + abstract (clustered)")
    ax.bar(years, eligibility["not_eligible"], bottom=eligibility["eligible"], color=NEUTRAL, width=0.62,
           label="No usable abstract (not clustered)", edgecolor=SURFACE, linewidth=1.5)
    for x, row in zip(years, eligibility.itertuples()):
        ax.text(x, row.eligible / 2, f"{row.eligible:,}\n({row.eligible_share:.0%})", ha="center", va="center",
                color="white", fontsize=8.5)
    ax.set_ylabel("Sampled papers")
    ax.set_xlabel("Publication year")
    ax.set_ylim(0, eligibility["sampled"].max() * 1.12)
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.0), fontsize=8.5)
    ax.set_title("Clustering-eligible documents per year (2,858 sampled papers per year)", pad=12)
    return _save(fig, path, "Equal yearly samples by design: bar heights do not show publication growth.")


def plot_k_selection(summary: pd.DataFrame, decision: dict, max_k: int, path: Path) -> Path:
    """Figure 2: validation silhouette (all representations) and inertia (selected)."""
    _style()
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.2))
    for index, (rep, part) in enumerate(summary.groupby("representation", sort=False)):
        part = part.sort_values("k")
        left.errorbar(part["k"], part["silhouette_val_mean"], yerr=part["silhouette_val_sd"],
                      color=_representation_color(rep, index),
                      marker="o", markersize=5, linewidth=2, capsize=3, label=REPRESENTATION_NAMES.get(rep, rep))
    baseline = summary.groupby("k")["silhouette_val_permuted_baseline"].mean()
    left.plot(baseline.index, baseline.values, color=MUTED, linewidth=1.2, marker="s", markersize=3,
              label="Size-matched random labels (baseline)")
    left.axhline(0, color=AXIS, linewidth=0.8)
    for ax in (left, right):
        ax.axvspan(max_k + 0.5, summary["k"].max() + 1, color="#f0efec", zorder=0)
        ax.axvline(decision["selected_k"], color=INK_2, linewidth=1)
        ax.set_xlabel("Number of clusters K")
        ax.set_xticks(sorted(summary["k"].unique()))
    left.text(max_k + 1, left.get_ylim()[1] * 0.97, "K > 20: beyond\nreview limit", fontsize=8, color=MUTED, va="top")
    left.set_ylabel("Cosine silhouette, validation 2023")
    left.set_title("Validation silhouette by K (mean ± SD over seeds)")
    left.legend(fontsize=8, loc="lower right")
    chosen = summary[summary["representation"] == decision["representation"]].sort_values("k")
    right.plot(chosen["k"], chosen["val_inertia_per_doc_mean"], color=SERIES[0], marker="o", linewidth=2,
               label="Validation 2023")
    right.plot(chosen["k"], chosen["train_inertia_per_doc_mean"], color=SERIES[1], marker="o", linewidth=2,
               label="Training 2019-2022")
    right.set_ylabel("Inertia per document (mean squared distance)")
    right.set_title(f"Inertia, {REPRESENTATION_NAMES.get(decision['representation'])} (axis not from 0)")
    right.legend(fontsize=8, loc="upper right")
    low, high = right.get_ylim()
    right.text(decision["selected_k"] + 0.4, low + 0.05 * (high - low), f"selected K = {decision['selected_k']}",
               fontsize=8.5, color=INK_2)
    return _save(fig, path, "Silhouettes live in different feature spaces and are compared within, not across, "
                            "representations. Inertia falls as K grows by construction.")


def plot_stability(summary: pd.DataFrame, decision: dict, min_ari: float, path: Path) -> Path:
    """Figure 3: seed ARI per representation, and seed vs resample ARI for the selected one."""
    _style()
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    for index, (rep, part) in enumerate(summary.groupby("representation", sort=False)):
        part = part.sort_values("k")
        left.errorbar(part["k"], part["seed_ari_mean"], yerr=part["seed_ari_sd"], color=_representation_color(rep, index),
                      marker="o",
                      markersize=5, linewidth=2, capsize=3, label=REPRESENTATION_NAMES.get(rep, rep))
    chosen = summary[summary["representation"] == decision["representation"]].sort_values("k")
    right.errorbar(chosen["k"], chosen["seed_ari_mean"], yerr=chosen["seed_ari_sd"], color=SERIES[0], marker="o",
                   linewidth=2, capsize=3, label="Different seeds, same data")
    if chosen["resample_ari_mean"].notna().any():
        right.errorbar(chosen["k"], chosen["resample_ari_mean"], yerr=chosen["resample_ari_sd"], color=SERIES[1],
                       marker="o", linewidth=2, capsize=3, label="Same seed, 80% training resamples")
    for ax in (left, right):
        ax.axhline(min_ari, color=MUTED, linewidth=1, label=f"Admissibility threshold ({min_ari})")
        ax.axvline(decision["selected_k"], color=INK_2, linewidth=1)
        ax.set_xticks(sorted(summary["k"].unique()))
        ax.set_xlabel("Number of clusters K")
        ax.set_ylim(0, 1)
        ax.legend(fontsize=8, loc="lower right")
    left.set_ylabel("Adjusted Rand Index (validation 2023)")
    left.set_title("Seed stability by representation")
    right.set_title(f"Seed vs resample stability, {REPRESENTATION_NAMES.get(decision['representation'])}")
    return _save(fig, path, "ARI compares partitions of the same 2023 documents; 1 = identical, 0 = chance. "
                            "Error bars: SD over run pairs.")


def plot_cluster_sizes(summary: pd.DataFrame, path: Path) -> Path:
    """Figure 4: number of papers per final cluster (all years)."""
    _style()
    names = cluster_names(summary)
    data = summary.sort_values("cluster_id", ascending=False)
    fig, ax = plt.subplots(figsize=(8, 0.38 * len(data) + 1.4))
    ax.barh([names[c] for c in data["cluster_id"]], data["paper_count"], color=SERIES[0], height=0.65)
    for y, row in enumerate(data.itertuples()):
        ax.text(row.paper_count + data["paper_count"].max() * 0.01, y, f"{row.paper_count:,} ({row.share_of_eligible:.1%})",
                va="center", fontsize=8.5, color=INK_2)
    ax.set_xlim(0, data["paper_count"].max() * 1.22)
    ax.set_xlabel("Papers assigned (2019-2025, text-eligible documents)")
    ax.grid(axis="y", visible=False)
    ax.set_title(f"Cluster sizes, final model (K = {len(data)}, n = {data['paper_count'].sum():,})")
    return _save(fig, path, "Cluster IDs are ordered by development-period size. Labels are draft interpretations "
                            "requiring human review.")


def plot_top_terms(terms: pd.DataFrame, summary: pd.DataFrame, path: Path, n_terms: int = 8) -> Path:
    """Figure 5: highest-weight centroid terms, one small panel per cluster."""
    _style()
    names = cluster_names(summary, max_length=34)
    clusters = sorted(terms["cluster_id"].unique())
    columns = 4 if len(clusters) > 9 else 3
    rows = math.ceil(len(clusters) / columns)
    fig, axes = plt.subplots(rows, columns, figsize=(3.6 * columns, 2.25 * rows), squeeze=False)
    top = terms[terms["rank"] <= n_terms]
    max_weight = top["centroid_weight"].max()
    for ax, cluster_id in zip(axes.ravel(), clusters):
        part = top[top["cluster_id"] == cluster_id].sort_values("rank", ascending=False)
        ax.barh(part["term"], part["centroid_weight"], color=SERIES[0], height=0.7)
        ax.set_xlim(0, max_weight * 1.05)
        ax.set_title(names[cluster_id], fontsize=9, loc="left")
        ax.tick_params(axis="y", labelsize=8)
        ax.tick_params(axis="x", labelsize=7)
        ax.grid(axis="y", visible=False)
    for ax in axes.ravel()[len(clusters):]:
        ax.set_visible(False)
    fig.suptitle("Top centroid terms per cluster (mean TF-IDF weight in centroid)", fontweight="bold", y=1.0)
    fig.tight_layout()
    return _save(fig, path)


def plot_share_heatmap(yearly: pd.DataFrame, summary: pd.DataFrame, heldout_start: int, path: Path) -> Path:
    """Figure 6: within-year percentage of eligible documents in each cluster."""
    _style()
    names = cluster_names(summary)
    pivot = yearly.pivot(index="cluster_id", columns="year", values="within_year_share") * 100
    fig, ax = plt.subplots(figsize=(8.5, 0.42 * len(pivot) + 1.8))
    image = ax.imshow(pivot.to_numpy(), cmap=BLUES, aspect="auto", vmin=0)
    ax.grid(False)
    ax.set_xticks(range(pivot.shape[1]), [str(y) for y in pivot.columns])
    ax.set_yticks(range(pivot.shape[0]), [names[c] for c in pivot.index], fontsize=8.5)
    threshold = np.nanmax(pivot.to_numpy()) * 0.55
    for (row, col), value in np.ndenumerate(pivot.to_numpy()):
        ax.text(col, row, f"{value:.1f}", ha="center", va="center", fontsize=7.5,
                color="white" if value > threshold else INK)
    boundary = list(pivot.columns).index(heldout_start) - 0.5 if heldout_start in pivot.columns else None
    if boundary is not None:
        ax.axvline(boundary, color=INK, linewidth=1.5)
        ax.text(boundary + 0.1, -0.75, "held-out →", fontsize=8, color=INK_2, va="bottom")
    for spine in ax.spines.values():
        spine.set_visible(False)
    bar = fig.colorbar(image, ax=ax, fraction=0.03, pad=0.02)
    bar.set_label("% of that year's clustered documents")
    bar.outline.set_visible(False)
    ax.set_title("Within-year share of each cluster, 2019-2025 (same frozen model for all years)", pad=16)
    return _save(fig, path, "Shares of the text-eligible sampled corpus; each column sums to 100%. "
                            "Not a measure of publication growth.")


def plot_share_change(change: pd.DataFrame, summary: pd.DataFrame, path: Path) -> Path:
    """Figure 7: held-out minus development share with 95% intervals."""
    _style()
    names = cluster_names(summary)
    data = change.sort_values("heldout_minus_development_pp")
    colors = data["direction"].map({"higher in 2024-2025": DIVERGING_HIGH, "lower in 2024-2025": DIVERGING_LOW}).fillna(MUTED)
    fig, ax = plt.subplots(figsize=(8, 0.4 * len(data) + 1.6))
    y = np.arange(len(data))
    ax.hlines(y, data["difference_ci_low_pp"], data["difference_ci_high_pp"], color=colors, linewidth=2)
    ax.scatter(data["heldout_minus_development_pp"], y, color=colors, s=45, zorder=3, edgecolor=SURFACE, linewidth=1.5)
    ax.axvline(0, color=INK_2, linewidth=1)
    ax.set_yticks(y, [names[c] for c in data["cluster_id"]], fontsize=8.5)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Share in 2024-2025 minus share in 2019-2023 (percentage points)")
    ax.set_title("Change in cluster share: held-out (2024-2025) vs development (2019-2023)")
    handles = [plt.Line2D([], [], color=c, marker="o", linewidth=2, label=text) for c, text in (
        (DIVERGING_HIGH, "Higher in 2024-2025 (95% CI excludes 0)"),
        (DIVERGING_LOW, "Lower in 2024-2025 (95% CI excludes 0)"),
        (MUTED, "No clear difference"))]
    ax.legend(handles=handles, fontsize=8, loc="lower right")
    return _save(fig, path, "Descriptive comparison of sample composition; 95% normal-approximation intervals, "
                            "not adjusted for multiple comparisons.")


def plot_generalization(by_year: pd.DataFrame, heldout_start: int, path: Path) -> Path:
    """Figure 8: fit of the frozen model to each year (similarity, vocabulary drift)."""
    _style()
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 3.9))
    years = by_year["year"]
    left.errorbar(years, by_year["mean_cosine_similarity"], yerr=1.96 * by_year["sem_cosine_similarity"],
                  color=SERIES[0], marker="o", linewidth=2, capsize=3)
    left.set_ylabel("Mean cosine similarity to assigned centroid")
    left.set_title("Similarity to assigned centroid (axis not from 0)")
    right.plot(years, 100 * by_year["oov_rate"], color=SERIES[0], marker="o", linewidth=2)
    right.set_ylabel("% of word tokens outside the model vocabulary")
    right.set_title("Vocabulary drift relative to the 2019-2023 vocabulary")
    right.set_ylim(0, None)
    for ax in (left, right):
        ax.axvspan(heldout_start - 0.5, years.max() + 0.5, color="#f0efec", zorder=0)
        ax.text(heldout_start - 0.4, ax.get_ylim()[0], "held-out", fontsize=8, color=MUTED, va="bottom")
        ax.set_xticks(years)
        ax.set_xlabel("Publication year")
    return _save(fig, path, "Development years were used to fit the model, so their similarity is in-sample; "
                            "error bars are 95% intervals of the mean.")
