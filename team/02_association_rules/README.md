# Team Member 2: Apriori and Trend Analysis

**Branch:** `feature/apriori`

## Responsibilities

- Keyword and topic preparation
- Transaction dataset construction
- Apriori, frequent itemsets and association rules
- Temporal trend analysis
- Evaluation with Support, Confidence, Lift and baselines

**Algorithm status:** planned only. No Apriori code exists yet.

## Input

`data/processed/paper_topics.csv`, with one row per paper-label pair. Use `paper_id` to link to `data/processed/papers.csv`.

The main dataset has 190,472 rows.

| `topic_source` | Meaning |
|---|---|
| `primary_topic` | The paper's main OpenAlex topic |
| `topic` | Its other OpenAlex topics |
| `keyword` | OpenAlex keywords |

## Building transactions

Each transaction is the set of labels for one paper.

```python
import pandas as pd

labels = pd.read_csv("data/processed/paper_topics.csv", keep_default_na=False)
topics = labels[labels["topic_source"].isin(["topic", "primary_topic"])]
transactions = topics.groupby("paper_id")["topic"].agg(set)
```

Keep keywords and topics apart unless you have a stated reason to combine them. They are different systems. A keyword and a topic with identical text are still separate labels.

## Planned association mining

1. Choose and justify a label source.
2. Find frequent itemsets with Apriori.
3. Generate rules, with Support, Confidence and Lift.
4. Repeat across a range of minimum support values.

## Temporal evaluation

| Period | Years | Role |
|---|---|---|
| Discovery | 2019–2023 | Mine rules and tune thresholds |
| Held-out | 2024–2025 | Evaluate only, with no tuning |

**Baseline:** permute labels across papers while keeping each label's frequency, then mine again to see how many rules appear by chance.

## Expected outputs

Save to `results/` in this workspace.

**Tables:** `frequent_itemsets.csv`, `association_rules.csv`, `min_support_sensitivity.csv`, `temporal_rule_validation.csv`, `baseline_comparison.csv`

**Figures:** `support_confidence_scatter.png`, `rule_network.png`, `min_support_sensitivity.png`, `rule_persistence.png`

## Connection to the shared pipeline

Label extraction lives in `src/shared/preprocessing.py`. Build transactions in this workspace's `src/`, and do not edit labels in the shared data. If you normalize labels, keep the mapping in this workspace and document it.

## Watch out for

Full details are in `docs/dataset_suitability.md`.

- **Keywords need low support.** 63.6% appear only once. 145 keyword pairs reach 0.1% support (20 papers), and none reaches 0.5%.
- **Topics are stronger.** 104 topic pairs reach 0.5% support, and that count held steady as the dataset grew.
- **Every paper has exactly 3 topics.** Topic-only itemsets cannot exceed size 3, and a pair may reflect the classifier as much as real overlap.
- **Keyword counts rise over time,** from 6.18 per paper in 2019 to 7.03 in 2025, so raw support is not comparable across years.
- **Labels are current.** A 2019 paper's label was assigned recently, which limits claims about what changed when.
- **Counts by year are fixed at 2,858.** Topic shares within a year are usable, with a margin of about ±0.4 points at a 1% share. Paper counts cannot show growth.
- **For growth, use the population tables** in `results/tables/`, such as `population_by_topic_year.csv`. They count every matching work, so they have no sampling error. `docs/data_collection.md` explains which source answers which question.
- **The discovery period is 2.5 times larger than the held-out period,** so compare rates, not counts.
