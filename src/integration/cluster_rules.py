"""Compare historical Apriori topic rules across frozen K-Means text clusters."""

from __future__ import annotations

import argparse
import json
import math
import platform
import subprocess
from importlib.metadata import version
from pathlib import Path

import matplotlib
import pandas as pd
from scipy.stats import fisher_exact

from src.shared.preprocessing import file_sha256, normalize_work_id

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
INPUTS = {
    "papers": "data/processed/papers.csv",
    "topics": "data/processed/paper_topics.csv",
    "dataset": "data/processed/dataset_manifest.json",
    "documents": "data/processed/clustering_documents.csv",
    "assignments": "team/01_clustering/results/tables/paper_clusters.csv",
    "model": "team/01_clustering/results/models/model_card.json",
    "labels": "team/01_clustering/config/cluster_labels.json",
    "representatives": "team/01_clustering/results/tables/cluster_representative_papers.csv",
    "apriori": "team/02_association_rules/results/run_summary.json",
    "rules": "team/02_association_rules/results/association_rules.csv",
}
CONFIG = {
    "historical_years": [2019, 2023],
    "heldout_years": [2024, 2025],
    "min_antecedents_per_group": 30,
    "min_historical_confidence_gap": 0.10,
    "max_example_clusters": 6,
    "alpha": 0.05,
}


def read_csv(path: Path, columns: list[str] | None = None) -> pd.DataFrame:
    return pd.read_csv(path, usecols=columns, keep_default_na=False)


def canonical_ids(table: pd.DataFrame, *, unique: bool) -> pd.DataFrame:
    ids = table["paper_id"].map(normalize_work_id)
    if ids.isna().any() or (unique and ids.duplicated().any()):
        raise ValueError("Invalid or duplicate normalized paper_id")
    return table.assign(paper_id=ids)


def join_inputs(
    papers: pd.DataFrame, topics: pd.DataFrame, assignments: pd.DataFrame
) -> tuple[pd.DataFrame, dict]:
    papers = canonical_ids(papers, unique=True)
    assignments = canonical_ids(assignments, unique=True)
    topics = canonical_ids(topics, unique=False)
    if not papers["year"].between(2019, 2025).all():
        raise ValueError("Paper outside the declared analysis years")
    years = papers.set_index("paper_id")["year"]
    for rows in (topics, assignments):
        if not rows["paper_id"].map(years).eq(rows["year"]).all():
            raise ValueError(
                "Dependent table contains unknown IDs or conflicting years"
            )
    expected_split = assignments["year"].map(
        lambda year: "development" if year <= 2023 else "held_out"
    )
    expected_role = assignments["year"].map(
        lambda year: (
            "train" if year < 2023 else "validation" if year == 2023 else "held_out"
        )
    )
    if not (
        expected_split.eq(assignments["dataset_split"]).all()
        and expected_role.eq(assignments["selection_role"]).all()
    ):
        raise ValueError(
            "Frozen K-Means split or selection role disagrees with the protocol"
        )
    topics = topics[topics["topic_source"].isin({"topic", "primary_topic"})].copy()
    topics["topic"] = topics["topic"].str.strip()
    topics = topics[topics["topic"].ne("")]
    grouped = topics.groupby("paper_id")["topic"].agg(frozenset)
    joined = papers.merge(
        assignments[["paper_id", "cluster_id"]],
        on="paper_id",
        validate="one_to_one",
        how="left",
    )
    joined["cluster_id"] = joined["cluster_id"].astype("Int64")
    joined["transaction"] = (
        joined["paper_id"]
        .map(grouped)
        .map(lambda value: value if isinstance(value, frozenset) else frozenset())
    )
    return joined, {
        "papers": len(joined),
        "apriori_transactions_including_empty": len(joined),
        "nonempty_topic_transactions": len(grouped),
        "cluster_assignments": len(assignments),
        "unassigned_papers": int(joined["cluster_id"].isna().sum()),
        "duplicate_topic_rows_collapsed": len(topics)
        - len(topics.drop_duplicates(["paper_id", "topic"])),
        "duplicate_paper_ids": 0,
        "duplicate_assignment_ids": 0,
        "unknown_dependent_ids": 0,
        "year_mismatches": 0,
        "split_mismatches": 0,
    }


def parse_rule(value: str) -> frozenset[str]:
    items = [part.strip() for part in value.split(" | ")]
    if not all(items) or len(set(items)) != len(items):
        raise ValueError(f"Invalid Apriori rule side: {value!r}")
    return frozenset(items)


def wilson(success: int, total: int) -> tuple[float | None, float | None]:
    if not total:
        return None, None
    z = 1.95996398454
    p = success / total
    middle = (p + z * z / (2 * total)) / (1 + z * z / total)
    half = (
        z
        * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total))
        / (1 + z * z / total)
    )
    return max(0.0, min(p, middle - half)), min(1.0, max(p, middle + half))


def metrics(n: int, a: int, b: int, ab: int) -> dict:
    low, high = wilson(ab, a)
    return {
        "n": n,
        "n_a": a,
        "n_b": b,
        "n_ab": ab,
        "support": ab / n if n else None,
        "confidence": ab / a if a else None,
        "lift": (ab * n) / (a * b) if a and b else None,
        "confidence_ci_low": low,
        "confidence_ci_high": high,
    }


def measure(
    frame: pd.DataFrame,
    group: str,
    cluster_id: int | None,
    a: pd.Series,
    b: pd.Series,
    kwargs: dict,
) -> dict:
    aa, bb = a.loc[frame.index], b.loc[frame.index]
    return {
        **kwargs,
        "group": group,
        "cluster_id": cluster_id,
        **metrics(len(frame), int(aa.sum()), int(bb.sum()), int((aa & bb).sum())),
    }


def evaluate(
    joined: pd.DataFrame, rules: pd.DataFrame, clusters: list[int]
) -> pd.DataFrame:
    rows = []
    rules = rules.sort_values(["antecedent", "consequent"])
    canonical_rules = set()
    for rule in rules.itertuples(index=False):
        lhs, rhs = parse_rule(rule.antecedent), parse_rule(rule.consequent)
        if lhs & rhs or (lhs, rhs) in canonical_rules:
            raise ValueError("Duplicate rule or antecedent/consequent overlap")
        canonical_rules.add((lhs, rhs))
        a = joined["transaction"].map(lhs.issubset)
        b = joined["transaction"].map(rhs.issubset)
        for period, years in (
            ("historical", CONFIG["historical_years"]),
            ("heldout", CONFIG["heldout_years"]),
        ):
            full = joined[joined["year"].between(*years)]
            eligible = full[full["cluster_id"].notna()]
            key = {
                "antecedent": rule.antecedent,
                "consequent": rule.consequent,
                "period": period,
            }
            global_result = measure(full, "all", None, a, b, key)
            eligible_result = measure(eligible, "eligible", None, a, b, key)
            if period == "historical":
                for field in ("count", "support", "confidence", "lift"):
                    actual = global_result["n_ab" if field == "count" else field]
                    if actual is None or not math.isclose(
                        actual, getattr(rule, field), rel_tol=1e-8
                    ):
                        raise ValueError(
                            f"Historical Apriori rule disagrees at {field}: {key}"
                        )
            rows.extend((global_result, eligible_result))
            for cluster in clusters:
                inside = eligible[eligible["cluster_id"].eq(cluster)]
                row = measure(inside, "cluster", cluster, a, b, key)
                rest = metrics(
                    *(
                        eligible_result[field] - row[field]
                        for field in ("n", "n_a", "n_b", "n_ab")
                    )
                )
                row.update({f"rest_{k}": v for k, v in rest.items()})
                row["confidence_gap"] = (
                    row["confidence"] - rest["confidence"]
                    if row["n_a"] and rest["n_a"]
                    else None
                )
                row["eligible_support_ratio"] = (
                    row["support"] / eligible_result["support"]
                    if row["n"] and eligible_result["support"]
                    else None
                )
                row["eligible_confidence"] = eligible_result["confidence"]
                row["all_confidence"] = global_result["confidence"]
                rows.append(row)
    return pd.DataFrame(rows).astype({"cluster_id": "Int64"})


def holm(values: list[float]) -> list[float]:
    adjusted = [1.0] * len(values)
    maximum = 0.0
    for rank, idx in enumerate(sorted(range(len(values)), key=values.__getitem__)):
        maximum = max(maximum, (len(values) - rank) * values[idx])
        adjusted[idx] = min(1.0, maximum)
    return adjusted


def nominate(history: pd.DataFrame, config: dict) -> pd.DataFrame:
    supported = history[
        history["n_a"].ge(config["min_antecedents_per_group"])
        & history["rest_n_a"].ge(config["min_antecedents_per_group"])
        & history["confidence_gap"].ge(config["min_historical_confidence_gap"])
    ]
    return supported.sort_values(
        ["confidence_gap", "n_a", "cluster_id", "antecedent", "consequent"],
        ascending=[False, False, True, True, True],
    )


def comparisons(results: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    keys = ["antecedent", "consequent", "cluster_id"]
    cluster_rows = results[results["group"].eq("cluster")]
    historical = cluster_rows[cluster_rows["period"].eq("historical")]
    nominations = nominate(historical, CONFIG)[keys]
    heldout = cluster_rows[cluster_rows["period"].eq("heldout")]
    paired = historical.drop(columns=["period", "group"]).merge(
        heldout.drop(columns=["period", "group"]),
        on=keys,
        validate="one_to_one",
        suffixes=("_historical", "_heldout"),
    )
    paired = paired.merge(
        nominations.assign(nominated_historical=True),
        on=keys,
        how="left",
        validate="one_to_one",
    )
    paired["nominated_historical"] = paired["nominated_historical"].eq(True)
    threshold = CONFIG["min_antecedents_per_group"]
    paired["adequate_heldout"] = paired["n_a_heldout"].ge(threshold) & paired[
        "rest_n_a_heldout"
    ].ge(threshold)
    tested = paired["nominated_historical"] & paired["adequate_heldout"]
    p_values = []
    for row in paired[paired["nominated_historical"]].itertuples():
        a, ab, rest_a, rest_ab = (
            row.n_a_heldout,
            row.n_ab_heldout,
            row.rest_n_a_heldout,
            row.rest_n_ab_heldout,
        )
        p_values.append(
            fisher_exact(
                [[ab, a - ab], [rest_ab, rest_a - rest_ab]], alternative="greater"
            ).pvalue
            if row.adequate_heldout
            else 1.0
        )
    paired.loc[paired["nominated_historical"], "p_heldout_holm"] = holm(p_values)
    paired["persisted_positive_holm"] = tested & paired["p_heldout_holm"].lt(
        CONFIG["alpha"]
    )
    order = nominations.drop_duplicates("cluster_id").head(
        CONFIG["max_example_clusters"]
    )
    examples = order.merge(paired, on=keys, validate="one_to_one")
    return paired, examples


def plot_comparisons(examples: pd.DataFrame, path: Path) -> None:
    if examples.empty:
        return
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "svg.hashsalt": "atlas-cluster-rules",
            "pdf.fonttype": 42,
        }
    )
    fig, axes = plt.subplots(
        len(examples), 1, figsize=(9.5, 1.55 * len(examples) + 1.4), squeeze=False
    )
    for (ax,), row in zip(axes, examples.itertuples()):
        ax.set_title(
            f"C{row.cluster_id}   {row.antecedent}  →  {row.consequent}",
            loc="left",
            fontsize=9,
            pad=5,
        )
        for period, y in [("historical", 2), ("heldout", 1)]:
            for prefix, offset, color, marker in [
                ("", 0.13, "#145889", "o"),
                ("rest_", -0.13, "#95501B", "s"),
            ]:
                value = getattr(row, f"{prefix}confidence_{period}")
                if pd.notna(value):
                    low = getattr(row, f"{prefix}confidence_ci_low_{period}")
                    high = getattr(row, f"{prefix}confidence_ci_high_{period}")
                    ax.errorbar(
                        value,
                        y + offset,
                        xerr=[[value - low], [high - value]],
                        fmt=marker,
                        color=color,
                        capsize=2.5,
                        markersize=4,
                    )
        ax.set(
            xlim=(0, 1.02),
            ylim=(0.6, 2.4),
            yticks=[1, 2],
            yticklabels=["2024–25", "2019–23"],
        )
        ax.grid(axis="x", color="#dde5ec")
        ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    axes[-1, 0].set_xlabel("Confidence and 95% Wilson interval")
    handles = [
        plt.Line2D([], [], color="#145889", marker="o", label="Within cluster"),
        plt.Line2D(
            [], [], color="#95501B", marker="s", label="Other text-eligible papers"
        ),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=2, frameon=False)
    fig.tight_layout(rect=(0, 0.055, 1, 1))
    fig.savefig(path, dpi=240, bbox_inches="tight")
    fig.savefig(
        path.with_suffix(".pdf"), bbox_inches="tight", metadata={"CreationDate": None}
    )
    plt.close(fig)


def run(root: Path, output: Path) -> dict:
    paths = {name: root / rel for name, rel in INPUTS.items()}
    meta = {
        name: json.loads(paths[name].read_text(encoding="utf-8"))
        for name in ("dataset", "model", "labels", "apriori")
    }
    sha = {name: file_sha256(path) for name, path in paths.items()}
    if (
        meta["apriori"]["label_source"] != "topics"
        or meta["apriori"]["source_dataset_version"] != "atlas-v1.0-20k"
        or meta["model"]["dataset_version"] != "atlas-v1.0-20k"
        or meta["dataset"]["version"] != "atlas-v1.0-20k"
        or meta["model"]["fitted_on_years"] != "development (2019-2023)"
        or meta["model"]["representation"] != "title_abstract_tfidf"
        or meta["model"]["k"] != 20
        or meta["labels"]["model_fingerprint"] != meta["model"]["model_fingerprint"]
    ):
        raise ValueError("Incompatible dataset, model, or Apriori label source")
    for name in ("papers", "topics"):
        if sha[name] != meta["apriori"]["input_sha256"][paths[name].name]:
            raise ValueError(f"Apriori input hash does not match: {name}")
    papers = read_csv(paths["papers"], ["paper_id", "year"])
    topics = read_csv(paths["topics"], ["paper_id", "year", "topic", "topic_source"])
    assignments = read_csv(paths["assignments"])
    eligible = canonical_ids(
        read_csv(paths["documents"], ["paper_id", "year"]), unique=True
    )
    assignment_years = (
        canonical_ids(assignments, unique=True)
        .set_index("paper_id")["year"]
        .sort_index()
    )
    if not assignment_years.equals(eligible.set_index("paper_id")["year"].sort_index()):
        raise ValueError(
            "Frozen assignments and clustering document IDs/years disagree"
        )
    joined, overlap = join_inputs(papers, topics, assignments)
    overlap["by_year"] = [
        {
            "year": int(year),
            "all_transactions": len(group),
            "assigned": int(group["cluster_id"].count()),
            "nonempty_transactions": int(group["transaction"].map(bool).sum()),
        }
        for year, group in joined.groupby("year")
    ]
    expected = list(range(meta["model"]["k"]))
    if sorted(joined["cluster_id"].dropna().unique()) != expected:
        raise ValueError("Assignment cluster IDs disagree with the model")
    rules = read_csv(paths["rules"])
    if len(rules) != meta["apriori"]["n_rules"]:
        raise ValueError("Rule count disagrees with the discovery summary")
    results = evaluate(joined, rules, expected)
    paired, examples = comparisons(results)
    labels = {int(k): v for k, v in meta["labels"]["labels"].items()}
    reps = read_csv(paths["representatives"])
    reps = reps[
        reps["role"].eq("representative") & reps["dataset_split"].eq("development")
    ].sort_values("rank")
    examples.insert(3, "draft_cluster_label", examples["cluster_id"].map(labels))
    examples.insert(
        4,
        "historical_representative_titles",
        examples["cluster_id"].map(
            reps.groupby("cluster_id")["title"].agg(
                lambda titles: " | ".join(titles.head(2))
            )
        ),
    )
    summary = {
        "dataset_version": "atlas-v1.0-20k",
        "frozen_model": meta["model"]["model_fingerprint"],
        "rules": len(rules),
        "cluster_rule_combinations": len(paired),
        "historical_nominations": int(paired["nominated_historical"].sum()),
        "heldout_tested": int(
            (paired["nominated_historical"] & paired["adequate_heldout"]).sum()
        ),
        "heldout_persisted_holm": int(paired["persisted_positive_holm"].sum()),
        "examples": len(examples),
        "base_git_revision": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=root, text=True
        ).strip(),
        "input_sha256": {INPUTS[name]: value for name, value in sha.items()},
        "code_sha256": file_sha256(Path(__file__)),
        "environment": {
            name: version(name) for name in ("numpy", "pandas", "matplotlib", "scipy")
        },
        "python": platform.python_version(),
    }
    output.mkdir(parents=True, exist_ok=True)
    for name, data in [
        ("overlap", overlap),
        ("reproduction", summary),
        ("config", CONFIG),
    ]:
        (output / f"{name}.json").write_text(
            json.dumps(data, indent=2) + "\n", encoding="utf-8", newline="\n"
        )
    for name, table in [
        ("cluster_rule_metrics", results),
        ("temporal_comparison", paired),
        ("top_findings", examples),
    ]:
        table.to_csv(
            output / f"{name}.csv",
            index=False,
            lineterminator="\n",
            float_format="%.12g",
        )
    plot_comparisons(examples, output / "rule_confidence.png")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "integrated")
    args = parser.parse_args()
    print(json.dumps(run(ROOT, args.output), indent=2))
