# Preliminary Experiment Protocol

This is a plan for later phases. It contains no results, and every value below is a starting point the owner may change with a stated reason. Each method has its own experiment and evaluation.

## Shared rules

- **Use the shared datasets.** Do not build separate preprocessing. Propose changes to `src/shared/`.
- **Fix random seeds** and record them with every result.
- **Separate sample statistics from population claims.** Equal per-year sampling cannot show growth. Use the population tables for growth and `sampling_weight` for estimates across years. `docs/data_collection.md` lists which source answers which question.
- **Report reach with trends.** The fixed definition reaches less of most areas each year, so a trend inside the dataset can understate spread into other fields. See `docs/ai_definition_review.md`.
- **Use one dataset version.** State the version from `dataset_manifest.json` with every result.
- **Beware of present-day metadata.** OpenAlex topics and keywords are assigned by current systems, including to old papers. Coverage also changes as the index is updated. A label on a 2019 paper does not prove that term was in use in 2019, and a pattern can reflect classification changes as well as research change.
- **Avoid temporal leakage.** Nothing from after a cutoff may be used to make a prediction or ranking for that cutoff. This includes `cited_by_count`, which is today's total and not the count available in 2023.
- **Decide before looking.** Set thresholds and evaluation measures before seeing held-out results.

## K-Means

**Question:** How are AI papers organized into groups of similar papers?

**Input:** `clustering_documents.csv`

| Step | Plan |
|---|---|
| Representation | TF-IDF on `combined_text`, with stop-word removal and document-frequency limits |
| K values | A wide range on the main dataset. The pilot range of 4 to 20 is a lower bound, given 60 allow-listed topics. |
| Initialization | Several seeded runs per K |

**Evaluation:**

| Measure | Purpose |
|---|---|
| Silhouette Score | Compare cluster separation across K |
| Stability | Adjusted Rand Index across seeds and resamples |
| Interpretability | Top terms and sample papers per cluster, reviewed by a person |
| Agreement with OpenAlex topics | Context only, since topics are not ground truth |

**Controlled comparisons:** random cluster assignment as a baseline, TF-IDF against raw counts, and title and abstract against title only.

Silhouette scores on sparse text are usually low, so they are for comparing settings and should not be reported as proof of quality. Choose K using several measures together.

## Apriori

**Question:** Which research topics appear together, and how does that change over time?

**Input:** `paper_topics.csv`, with transactions built per `paper_id`

| Step | Plan |
|---|---|
| Label source | Compare topics and keywords, and state the choice. Do not mix them silently. |
| Mining | Frequent itemsets, then association rules |
| Measures | Support, Confidence and Lift |
| Sensitivity | Repeat across a range of minimum support values |

**Temporal validation:**

| Period | Years | Role |
|---|---|---|
| Discovery | 2019–2023 | Mine itemsets and rules, and tune thresholds |
| Held-out | 2024–2025 | Evaluate only, with no tuning |

For each rule found in the discovery period, measure whether its Support, Confidence and Lift persist in the held-out period, and report the share of rules that do.

**Baseline:** randomly permute labels across papers while keeping each label's frequency, then mine again. This shows how many rules appear by chance.

Report held-out results even where they are weak. Because every paper has exactly 3 topics, and keyword counts rise by year, plain support is not comparable across periods without adjustment. See `docs/dataset_suitability.md`.

## PageRank

**Question:** Which papers are structurally influential in the citation network?

**Input:** a separate citation-focused collection. The sample's `citation_edges.csv` cannot support PageRank, with 83.4% of papers isolated. Options and measurements are in `docs/citation_feasibility.md`.

| Step | Plan |
|---|---|
| Graph | Directed `citing -> cited`, with a stated policy on external nodes, self-citations and dangling nodes |
| Scores | PageRank, using the standard damping factor of 0.85 as the reference |
| Snapshot | Build each graph as of a cutoff, using only edges whose citing paper was published by then |

**Evaluation:**

| Measure | Plan |
|---|---|
| Baseline | Historical in-degree at the same cutoff, counted from dated edges |
| Rank correlation | Spearman and Kendall between PageRank and the baseline |
| Top-K | Overlap with the baseline, and precision against independent relevance criteria |
| Sensitivity | Damping factors such as 0.5, 0.85 and 0.95, and alternative graph constructions |

**Avoiding leakage:** to rank papers as of 2023, use only citations from papers published by 2023. Citations from 2024–2025 can then serve as a later outcome to compare against. Do not use the current `cited_by_count` as a 2023 value. OpenAlex's `counts_by_year` field may help and should be checked first, as it has not been collected. A graph cut at a date is a reconstruction from today's reference lists, not what was observable then, and must be described that way.

**Independent relevance criteria:** define these before looking at the ranking, and do not derive them from citation counts alone. Options include test-of-time or best-paper awards from major venues. Lists like these cover only part of the field, so they measure precision better than recall.

**Known bias:** older papers have had more time to collect citations, and recent papers are disadvantaged. Compare papers within publication-year groups as well as overall.

## Integration

Each workspace produces its own results. A later phase may combine them, for example by using K-Means clusters to describe rule patterns or influential papers. Shared outputs go in `results/integrated/`.
