"""Reproducible Apriori analysis for AI Research Atlas (team member 2).

Reads shared processed CSVs without modifying them. No external Apriori package is
required. All thresholds are selected from the discovery split only.

Usage (from repository root):
    python team/02_association_rules/src/apriori_pipeline.py --dataset pilot_700
    python team/02_association_rules/src/apriori_pipeline.py --dataset main
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from itertools import combinations
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[3]
WORKSPACE = Path(__file__).resolve().parents[1]
DISCOVERY_YEARS = (2019, 2020, 2021, 2022, 2023)
HOLDOUT_YEARS = (2024, 2025)


@dataclass(frozen=True)
class Config:
    label_source: str = "topics"
    min_support: float = 0.005
    min_confidence: float = 0.4
    min_lift: float = 1.0
    max_size: int = 3
    support_values: tuple[float, ...] = (0.0025, 0.005, 0.01)
    n_baselines: int = 3
    swaps_per_label: float = 2.0
    seed: int = 42


@dataclass(frozen=True)
class Paper:
    paper_id: str
    year: int
    labels: frozenset[str]


def validate_config(cfg: Config) -> None:
    if cfg.label_source not in {"topics", "keywords"}:
        raise ValueError("label_source must be 'topics' or 'keywords'")
    if not (0 < cfg.min_support <= 1):
        raise ValueError("min_support must be in (0,1]")
    if not (0 <= cfg.min_confidence <= 1):
        raise ValueError("min_confidence must be in [0,1]")
    if not (cfg.min_lift >= 0):
        raise ValueError("min_lift must be >= 0")
    if cfg.max_size < 2:
        raise ValueError("max_size must be >= 2")
    if cfg.n_baselines < 0 or cfg.swaps_per_label < 0:
        raise ValueError("baseline count / swaps must be non-negative")
    if not cfg.support_values or any(x <= 0 or x > 1 for x in cfg.support_values):
        raise ValueError("support values must be in (0,1]")


def load_papers(data_dir: Path, label_source: str) -> list[Paper]:
    """Use all papers as support denominator, including zero-keyword papers."""
    papers_path = data_dir / "papers.csv"
    topics_path = data_dir / "paper_topics.csv"
    for path in (papers_path, topics_path):
        if not path.is_file():
            raise FileNotFoundError(
                f"Missing {path}. The source-code ZIP only includes pilot_700. "
                "For the 20k run, install atlas-v1.0-20k.zip first."
            )
    paper_df = pd.read_csv(papers_path, usecols=["paper_id", "year"],
                           dtype={"paper_id": str}, keep_default_na=False)
    label_df = pd.read_csv(topics_path, usecols=["paper_id", "year", "topic", "topic_source"],
                           dtype={"paper_id": str, "topic": str, "topic_source": str},
                           keep_default_na=False)
    if paper_df["paper_id"].duplicated().any():
        raise ValueError("Duplicate paper_id in papers.csv")
    allowed = {"topic", "primary_topic"} if label_source == "topics" else {"keyword"}
    label_df = label_df[label_df["topic_source"].isin(allowed)]
    label_df = label_df[label_df["topic"].str.strip().ne("")]
    labels_by_paper: dict[str, set[str]] = defaultdict(set)
    for paper_id, label in label_df[["paper_id", "topic"]].itertuples(index=False, name=None):
        labels_by_paper[paper_id].add(label.strip())
    missing_ids = set(labels_by_paper) - set(paper_df["paper_id"])
    if missing_ids:
        raise ValueError(f"paper_topics.csv has unknown paper IDs: {len(missing_ids)}")
    return [Paper(str(pid), int(year), frozenset(labels_by_paper.get(str(pid), ())))
            for pid, year in paper_df[["paper_id", "year"]].itertuples(index=False, name=None)]


def mine_frequent_itemsets(transactions: list[frozenset[str]], min_support: float,
                           max_size: int = 3) -> dict[tuple[str, ...], int]:
    """Apriori with downward-closure pruning and observed-transaction counting.

    Each size-k candidate must have ALL of its (k-1) subsets frequent.
    Returns exact counts; percentages use every transaction in the input.
    """
    n = len(transactions)
    if n == 0:
        return {}
    min_count = max(1, math.ceil(min_support * n - 1e-10))
    singletons = Counter(label for tr in transactions for label in tr)
    prev = {(label,): count for label, count in singletons.items() if count >= min_count}
    all_frequent = dict(prev)
    for k in range(2, max_size + 1):
        if not prev:
            break
        prev_keys = set(prev)
        allowed_labels = {label for itemset in prev for label in itemset}
        candidate_counts: Counter[tuple[str, ...]] = Counter()
        for tr in transactions:
            filtered = sorted(tr & allowed_labels)
            if len(filtered) < k:
                continue
            for cand in combinations(filtered, k):
                if all(sub in prev_keys for sub in combinations(cand, k - 1)):
                    candidate_counts[cand] += 1
        prev = {cand: c for cand, c in candidate_counts.items() if c >= min_count}
        all_frequent.update(prev)
    return all_frequent


def generate_rules(counts: dict[tuple[str, ...], int], n: int,
                   min_confidence: float, min_lift: float) -> list[dict]:
    rules = []
    if n == 0:
        return rules
    for itemset, count in counts.items():
        if len(itemset) < 2:
            continue
        for a_size in range(1, len(itemset)):
            for antecedent in combinations(itemset, a_size):
                consequent = tuple(i for i in itemset if i not in antecedent)
                a_count = counts.get(antecedent, 0)
                b_count = counts.get(consequent, 0)
                if not a_count or not b_count:
                    continue
                support = count / n
                confidence = count / a_count
                consequent_support = b_count / n
                lift = confidence / consequent_support
                if confidence + 1e-12 < min_confidence or lift + 1e-12 < min_lift:
                    continue
                rules.append({
                    "antecedent": " | ".join(antecedent),
                    "consequent": " | ".join(consequent),
                    "antecedent_items": antecedent,
                    "consequent_items": consequent,
                    "count": int(count),
                    "support": support,
                    "confidence": confidence,
                    "lift": lift,
                })
    rules.sort(key=lambda x: (-x["lift"], -x["confidence"], -x["support"],
                              x["antecedent"], x["consequent"]))
    return rules


def evaluate_rule(transactions: list[frozenset[str]], antecedent: tuple[str, ...],
                  consequent: tuple[str, ...]) -> dict[str, float | int]:
    n = len(transactions)
    a = frozenset(antecedent)
    b = frozenset(consequent)
    ab = a | b
    count_a = sum(a <= tr for tr in transactions)
    count_b = sum(b <= tr for tr in transactions)
    count_ab = sum(ab <= tr for tr in transactions)
    support = count_ab / n if n else 0.0
    confidence = count_ab / count_a if count_a else 0.0
    lift = confidence / (count_b / n) if n and count_b else 0.0
    return {"n_papers": n, "count": count_ab, "support": support,
            "confidence": confidence, "lift": lift}


def randomize_transactions(transactions: list[frozenset[str]], seed: int,
                           swaps_per_label: float = 2.0) -> list[frozenset[str]]:
    """Bipartite double-edge swaps preserve label frequency and paper sizes.

    Swap a unique label from each of two papers only if absent from the other.
    """
    rng = random.Random(seed)
    arr = [set(tr) for tr in transactions]
    if len(arr) < 2:
        return [frozenset(tr) for tr in arr]
    n_swaps = int(sum(len(x) for x in arr) * swaps_per_label)
    for _ in range(n_swaps):
        i, j = rng.sample(range(len(arr)), 2)
        left = arr[i] - arr[j]
        right = arr[j] - arr[i]
        if not left or not right:
            continue
        x = rng.choice(sorted(left))
        y = rng.choice(sorted(right))
        arr[i].remove(x)
        arr[i].add(y)
        arr[j].remove(y)
        arr[j].add(x)
    return [frozenset(tr) for tr in arr]


def csv_safe_rule(rule: dict) -> dict:
    return {key: value for key, value in rule.items()
            if key not in {"antecedent_items", "consequent_items"}}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def save_csv(rows: list[dict], columns: list[str], path: Path) -> None:
    pd.DataFrame(rows, columns=columns).to_csv(path, index=False, encoding="utf-8-sig")


def make_plots(out_dir: Path, rules: list[dict], sensitivity: list[dict],
               validation: list[dict], yearly: list[dict]) -> None:
    plt.rcParams.update({"figure.dpi": 140, "font.size": 9})
    # Scatter
    fig, ax = plt.subplots(figsize=(7.2, 5.0))
    if rules:
        sc = ax.scatter([r["support"] for r in rules], [r["confidence"] for r in rules],
                        c=[r["lift"] for r in rules], cmap="viridis", alpha=0.75, s=29)
        fig.colorbar(sc, ax=ax, label="Lift")
    else:
        ax.text(0.5, 0.5, "No rules at selected thresholds", ha="center", va="center", transform=ax.transAxes)
    ax.set(xlabel="Discovery support (fraction of papers)", ylabel="Confidence",
           title="Apriori rules: support vs. confidence")
    fig.tight_layout(); fig.savefig(out_dir / "support_confidence_scatter.png"); plt.close(fig)

    # Sensitivity
    fig, ax = plt.subplots(figsize=(7.0, 4.6))
    x = [r["min_support"] * 100 for r in sensitivity]
    ax.plot(x, [r["n_frequent_itemsets"] for r in sensitivity], "o-", label="Frequent itemsets")
    ax.plot(x, [r["n_rules"] for r in sensitivity], "s-", label="Rules")
    ax.set(xlabel="Minimum support (%)", ylabel="Count",
           title="Minimum-support sensitivity (discovery only)")
    ax.legend(); ax.grid(alpha=0.2)
    fig.tight_layout(); fig.savefig(out_dir / "min_support_sensitivity.png"); plt.close(fig)

    # Rule persistence: best supported 12 rules (easy to compare rates, not counts)
    fig, ax = plt.subplots(figsize=(10.5, 5.4))
    selected = sorted(validation, key=lambda r: (-r["discovery_support"], -r["discovery_lift"]))[:12]
    if selected:
        y = np.arange(len(selected))
        ax.barh(y - .2, [r["discovery_support"] * 100 for r in selected], height=.38, label="2019–2023")
        ax.barh(y + .2, [r["heldout_support"] * 100 for r in selected], height=.38, label="2024–2025")
        ax.set_yticks(y, [f"{r['antecedent']} → {r['consequent']}"[:72] for r in selected])
        ax.invert_yaxis(); ax.legend()
    else:
        ax.text(.5, .5, "No discovery rules", ha="center", transform=ax.transAxes)
    ax.set(xlabel="Support (% of papers per period)", title="Discovery vs. held-out rule support")
    fig.tight_layout(); fig.savefig(out_dir / "rule_persistence.png"); plt.close(fig)

    # Legible two-column directed network (no additional graph dependency).
    # An itemset can appear on both sides because rules are directional.
    import textwrap
    fig, ax = plt.subplots(figsize=(14.0, 8.8))
    top = sorted(rules, key=lambda r: (-r["support"], -r["lift"]))[:12]
    left = sorted({r["antecedent"] for r in top})
    right = sorted({r["consequent"] for r in top})
    if top:
        coords_left = {name: .94 - (i + .5) * .87 / len(left) for i, name in enumerate(left)}
        coords_right = {name: .94 - (i + .5) * .87 / len(right) for i, name in enumerate(right)}
        for rule in top:
            ay, by = coords_left[rule["antecedent"]], coords_right[rule["consequent"]]
            ax.annotate("", xy=(1.0, by), xytext=(0.0, ay),
                        arrowprops=dict(arrowstyle="->", color="#7d8694", alpha=.4,
                                        lw=1.2, shrinkA=10, shrinkB=10))
        for name, y in coords_left.items():
            ax.scatter(0, y, s=125, c="#8dc7cf", edgecolors="#397a87", zorder=3)
            ax.text(-.07, y, textwrap.fill(name, 37), ha="right", va="center", fontsize=8)
        for name, y in coords_right.items():
            ax.scatter(1, y, s=125, c="#afc3f2", edgecolors="#647db3", zorder=3)
            ax.text(1.07, y, textwrap.fill(name, 37), ha="left", va="center", fontsize=8)
        ax.text(-.06, 1.0, "ANTECEDENT", fontsize=10, weight="bold", ha="right")
        ax.text(1.06, 1.0, "CONSEQUENT", fontsize=10, weight="bold", ha="left")
    else:
        ax.text(.5, .5, "No rules", transform=ax.transAxes, ha="center")
    ax.set_xlim(-.75, 1.75); ax.set_ylim(0, 1.04)
    ax.set_title("Top discovered association rules (direction: left → right)", fontsize=13)
    ax.set_axis_off(); fig.tight_layout(); fig.savefig(out_dir / "rule_network.png"); plt.close(fig)

    # Year-by-year paper shares; never use year-wise absolute counts to claim growth.
    fig, ax = plt.subplots(figsize=(8.4, 4.8))
    ids = list(dict.fromkeys(r["rule"] for r in yearly))[:5]
    for name in ids:
        group = [r for r in yearly if r["rule"] == name]
        ax.plot([r["year"] for r in group], [100 * r["support"] for r in group], "o-", label=name[:54])
    if ids:
        ax.legend(fontsize=7, loc="best")
    else:
        ax.text(.5, .5, "No rules", transform=ax.transAxes, ha="center")
    ax.set(xlabel="Publication year", ylabel="Rule support (% within year)",
           title="Within-year association shares (not publication growth)")
    ax.axvline(2023.5, color="gray", linestyle="--", alpha=.5)
    ax.grid(alpha=.2)
    fig.tight_layout(); fig.savefig(out_dir / "yearly_rule_support.png"); plt.close(fig)


def run_pipeline(data_dir: Path, out_dir: Path, cfg: Config, dataset_name: str) -> dict:
    validate_config(cfg)
    out_dir.mkdir(parents=True, exist_ok=True)
    papers = load_papers(data_dir, cfg.label_source)
    discovery = [p.labels for p in papers if p.year in DISCOVERY_YEARS]
    heldout = [p.labels for p in papers if p.year in HOLDOUT_YEARS]
    if not discovery or not heldout:
        raise ValueError("Dataset must contain both 2019–2023 and 2024–2025 papers")
    n_discovery = len(discovery)
    print(f"Dataset={dataset_name}; source={cfg.label_source}; discovery={n_discovery}; heldout={len(heldout)}")
    counts = mine_frequent_itemsets(discovery, cfg.min_support, cfg.max_size)
    rules = generate_rules(counts, n_discovery, cfg.min_confidence, cfg.min_lift)
    itemset_rows = [{"size": len(items), "itemset": " | ".join(items), "count": count,
                     "support": count / n_discovery} for items, count in counts.items()]
    itemset_rows.sort(key=lambda r: (r["size"], -r["count"], r["itemset"]))
    save_csv(itemset_rows, ["size", "itemset", "count", "support"], out_dir / "frequent_itemsets.csv")
    save_csv([csv_safe_rule(r) for r in rules],
             ["antecedent", "consequent", "count", "support", "confidence", "lift"],
             out_dir / "association_rules.csv")

    sensitivity = []
    for threshold in sorted(set(cfg.support_values) | {cfg.min_support}):
        freq = mine_frequent_itemsets(discovery, threshold, cfg.max_size)
        found_rules = generate_rules(freq, n_discovery, cfg.min_confidence, cfg.min_lift)
        sensitivity.append({"min_support": threshold,
                            "min_count": math.ceil(threshold * n_discovery - 1e-10),
                            "n_frequent_itemsets": len(freq),
                            "n_frequent_pairs": sum(len(x) == 2 for x in freq),
                            "n_frequent_triplets": sum(len(x) == 3 for x in freq),
                            "n_rules": len(found_rules)})
    save_csv(sensitivity, list(sensitivity[0]), out_dir / "min_support_sensitivity.csv")

    validation = []
    for r in rules:
        held = evaluate_rule(heldout, r["antecedent_items"], r["consequent_items"])
        persistence = (held["support"] + 1e-12 >= cfg.min_support
                       and held["confidence"] + 1e-12 >= cfg.min_confidence
                       and held["lift"] + 1e-12 >= cfg.min_lift)
        validation.append({
            "antecedent": r["antecedent"], "consequent": r["consequent"],
            "discovery_count": r["count"], "discovery_support": r["support"],
            "discovery_confidence": r["confidence"], "discovery_lift": r["lift"],
            "heldout_count": held["count"], "heldout_support": held["support"],
            "heldout_confidence": held["confidence"], "heldout_lift": held["lift"],
            "persistent": bool(persistence),
        })
    validation_columns = ["antecedent", "consequent", "discovery_count", "discovery_support",
                          "discovery_confidence", "discovery_lift", "heldout_count",
                          "heldout_support", "heldout_confidence", "heldout_lift", "persistent"]
    save_csv(validation, validation_columns, out_dir / "temporal_rule_validation.csv")

    # Baseline: preserve both every paper's size and each label's marginal count.
    baseline_rows = []
    for idx in range(cfg.n_baselines):
        baseline_seed = cfg.seed + idx
        permuted = randomize_transactions(discovery, baseline_seed, cfg.swaps_per_label)
        null_counts = mine_frequent_itemsets(permuted, cfg.min_support, cfg.max_size)
        null_rules = generate_rules(null_counts, n_discovery, cfg.min_confidence, cfg.min_lift)
        baseline_rows.append({"run": idx + 1, "seed": baseline_seed, "kind": "randomized",
                              "n_frequent_itemsets": len(null_counts), "n_rules": len(null_rules)})
    baseline_rows.insert(0, {"run": 0, "seed": cfg.seed, "kind": "observed",
                             "n_frequent_itemsets": len(counts), "n_rules": len(rules)})
    save_csv(baseline_rows, ["run", "seed", "kind", "n_frequent_itemsets", "n_rules"],
             out_dir / "baseline_comparison.csv")

    grouped_by_year = {year: [p.labels for p in papers if p.year == year] for year in range(2019, 2026)}
    yearly_rows = []
    top_rules = sorted(rules, key=lambda r: (-r["support"], -r["lift"]))[:5]
    for r in top_rules:
        name = f"{r['antecedent']} -> {r['consequent']}"
        for year, group in grouped_by_year.items():
            metric = evaluate_rule(group, r["antecedent_items"], r["consequent_items"])
            yearly_rows.append({"rule": name, "year": year, **metric})
    save_csv(yearly_rows, ["rule", "year", "n_papers", "count", "support", "confidence", "lift"],
             out_dir / "yearly_rule_trends.csv")

    make_plots(out_dir, rules, sensitivity, validation, yearly_rows)
    n_persistent = sum(r["persistent"] for r in validation)
    manifest_path = REPO_ROOT / "data" / "processed" / "dataset_manifest.json"
    manifest_version = json.loads(manifest_path.read_text()).get("version", "unknown") if manifest_path.exists() else "unknown"
    summary = {
        "dataset": dataset_name, "source_dataset_version": manifest_version,
        "label_source": cfg.label_source,
        "n_papers": len(papers), "n_discovery": len(discovery), "n_heldout": len(heldout),
        "n_frequent_itemsets": len(counts), "n_rules": len(rules),
        "n_persistent_rules": n_persistent,
        "persistence_rate": n_persistent / len(rules) if rules else None,
        "n_baselines": cfg.n_baselines,
        "baseline_mean_rules": float(np.mean([r["n_rules"] for r in baseline_rows[1:]])) if cfg.n_baselines else None,
        "config": asdict(cfg),
        "input_sha256": {p.name: sha256(data_dir / p.name) for p in (Path("papers.csv"), Path("paper_topics.csv"))},
        "limitations": [
            "Only the chosen label source is used. Topics and keywords are not mixed.",
            "OpenAlex assigns current labels to historical papers; classification is not historical ground truth.",
            "Yearly sample sizes are fixed; raw counts do not establish field growth.",
            "Topics have exactly three labels per paper, limiting topic itemsets to size three.",
            "Thresholds must be chosen using discovery data only; held-out is evaluation only.",
        ],
    }
    (out_dir / "run_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Frequent itemsets={len(counts)}; rules={len(rules)}; persistent={n_persistent}/{len(rules)}")
    print(f"All outputs: {out_dir}")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Apriori and temporal validation")
    parser.add_argument("--dataset", choices=("main", "sample_5k", "pilot_700"), default="main")
    parser.add_argument("--label-source", choices=("topics", "keywords"), default="topics")
    parser.add_argument("--min-support", type=float, default=None)
    parser.add_argument("--min-confidence", type=float, default=0.4)
    parser.add_argument("--min-lift", type=float, default=1.0)
    parser.add_argument("--max-size", type=int, default=3)
    parser.add_argument("--support-values", type=str, default=None,
                        help="Comma-separated values, e.g. 0.0025,0.005,0.01")
    parser.add_argument("--n-baselines", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args()
    if args.label_source == "topics":
        default_support, default_grid = .005, (.0025, .005, .01)
    else:
        default_support, default_grid = .001, (.0005, .001, .002)
    support = args.min_support if args.min_support is not None else default_support
    grid = tuple(float(x.strip()) for x in args.support_values.split(",")) if args.support_values else default_grid
    cfg = Config(label_source=args.label_source, min_support=support,
                 min_confidence=args.min_confidence, min_lift=args.min_lift,
                 max_size=args.max_size, support_values=grid,
                 n_baselines=args.n_baselines, seed=args.seed)
    data_dir = REPO_ROOT / "data" / "processed"
    if args.dataset != "main":
        data_dir = data_dir / args.dataset
    out_dir = args.output_dir
    if out_dir is None:
        out_dir = WORKSPACE / "results"
        if args.dataset != "main":
            out_dir = out_dir / args.dataset
        if args.label_source == "keywords":
            out_dir = out_dir / "keywords"
    run_pipeline(data_dir, out_dir, cfg, args.dataset)


if __name__ == "__main__":
    main()
