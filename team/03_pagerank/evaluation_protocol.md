# PageRank evaluation protocol (pre-registered)

Written 2026-11-21, before any PageRank or in-degree ranking was computed on the NLP citation dataset. The commit that adds this file is the evidence of that order. At the time of writing, only structural graph statistics had been run (node and edge counts, components, degrees; no scores and no ranked lists).

Any change made after rankings have been seen is recorded at the end of this file under "Deviations", with the date and the reason.

## Data

- Dataset `atlas-nlp-citation-v1.0` (GitHub release `data-nlp-citation-v1.0`), installed with `python -m src.nlp_citation.release install` and checked with `python -m src.nlp_citation.dataset verify`. Every reported result states this version and the input hashes from `dataset_manifest.json`. The pipeline writes both into `run_summary.json`.
- Scope: English articles, conference papers, preprints, reviews and book chapters from 2019–2025 in 11 OpenAlex NLP topics (`docs/nlp_citation/README.md`). Results describe this network only, not all of AI.

## Graphs

| Name | Files | Use |
|---|---|---|
| **Reference (B)** | `historical_nodes.csv`, `historical_edges.csv` | All reported rankings and the held-out evaluation |
| Chronology variant (A) | `nodes.csv`, `edges.csv`, cut by the pipeline at 2023-12-31 | Sensitivity only |

- Edges point `citing -> cited` (lecture 11, pp. 13–16).
- B is Member 1's strict snapshot. Both publication dates are known and on or before 2023-12-31, and the cited work is not dated after the citing work. Structural check: 254,867 nodes and 1,706,030 edges.
- A uses our own cutoff rule (`citation_graph.build_graph`). It keeps time-inverted edges (cited work dated later than the citing work, mostly preprint dating). Structural check: 254,867 nodes and 1,766,606 edges.
- The difference between A and B (60,576 edges) is the chronology sensitivity.
- Both graphs are reconstructions from today's reference lists and today's topic labels, not what was observable at the end of 2023.
- Dangling nodes stay in the graph; their PageRank mass is re-inserted evenly (lecture 11, p. 40). Self-loops and duplicate edges are removed. There are no external nodes: works outside the 11 topics or published before 2019 are not in the dataset.

## Scores

- PageRank by power iteration on the sparse matrix M, following lecture 11 (p. 40; β on p. 32). Damping β = 0.85 is the reference; 0.5 and 0.95 are sensitivity runs. Convergence: L1 change below 1e-10.
- Baseline: in-degree in the same graph, i.e. the number of citations received from works published by the cutoff.
- Ties are broken by node order (the order of the node file), with the same rule for every ranking (`evaluation.top_k`).
- `present_day_cited_by_count` is never used as a feature. It is today's total and would leak future citations.

## Outcome

- For each node of graph B: the number of distinct citing works published in 2024–2025 that cite it, from `heldout_reference_edges.csv`.
- Nodes with no such citation get 0. This is a left join on the complete node set, so every one of the 254,867 nodes is evaluated.
- Self-citations and duplicate pairs are not counted.
- The outcome is used only for evaluation. It is never an input to a score.

## Measures

Each measure is computed for each ranking: PageRank at the three β values, and in-degree.

| Measure | Definition |
|---|---|
| Spearman ρ | Rank correlation of score with outcome (average ranks for ties) |
| Kendall τ-b | As above, tie-corrected |
| Precision@K | Share of the top K that is *relevant*. Relevant = the top 1% of nodes by outcome, including nodes tied with the last one, and never a node with outcome 0 |
| NDCG@K | Discounted cumulative gain of the top K, with outcome as gain, divided by the ideal value |

- **K values:** 10, 100 and 1,000.
- **Groups:**
  - all nodes
  - each publication year 2019, 2020, 2021, 2022 and 2023 on its own, because older papers have had longer to be cited (`docs/experiment_protocol.md`, "Known bias")
  - 2020–2023 together. This is the sensitivity to the 2019 left boundary: works from 2019 lose their citations to pre-2019 work, which is not in the dataset.
- The relevant set is recomputed within each group. Groups with fewer than 10 nodes are skipped.

**Primary comparison:** PageRank (β = 0.85) against in-degree on graph B, all nodes, by Spearman ρ and NDCG@100.

- Uncertainty is estimated by a paired bootstrap over nodes: 1,000 resamples, seed 42. Each resample recomputes the difference between PageRank and in-degree.
- The bootstrap reports the point difference, the 2.5% and 97.5% percentiles, and the share of resamples where the difference is above 0.
- The same measures are also reported for the other variants (no time-inverted edges, largest component), for completeness.

## Award check (independent of citation counts)

- The award list and its fixed inclusion rule are in [relevance_criteria.md](relevance_criteria.md). Matched IDs are in [relevance/relevance_awards.csv](relevance/relevance_awards.csv).
- For each award set (primary, secondary) and each ranking, on graph B:
  - the number of award papers in the graph
  - hits in the top 100 and the top 1,000
  - the median ordinal rank
  - the median rank percentile within the paper's own publication year
- Award papers missing from the dataset are reported as such, not dropped silently.
- With 37 matched primary papers this is a coarse check. It measures precision better than recall.

## Outputs (`team/03_pagerank/results/nlp_census_2023/`)

| File | Content |
|---|---|
| `heldout_evaluation.csv` | Every measure, per variant, group and ranking |
| `heldout_bootstrap.csv` | Paired bootstrap of the primary comparison |
| `award_precision.csv` | Award check |
| `heldout_precision_at_k.png` | Precision@K for K from 10 to 10,000, PageRank (β = 0.85) vs in-degree |

These sit alongside the existing outputs: `graph_statistics.csv`, `pagerank_scores.csv`, `top_papers.csv` (with titles), `baseline_rank_correlation.csv`, `damping_sensitivity.csv` and the figures.

Run A writes to `results/nlp_census/`. Its "all" snapshot uses edges from 2024–2025 and is reported as structure only, never evaluated against the outcome.

## Interpretation rules, fixed now

- "PageRank predicts later citations better than in-degree" is claimed only if the bootstrap 95% interval for the Spearman difference excludes 0 **and** the NDCG@100 difference has the same sign. Otherwise the result is reported as no clear difference.
- A result is reported overall and within years. If the two disagree, both are shown and the within-year result is discussed first.
- Rankings describe structural prominence within this NLP network. They are not quality judgements.

## Known limitations

- Reference coverage falls for recent works.
- 2024–2025 citations are incomplete at collection time (2026-11-19).
- Today's topic labels define the network.
- Preprints and published versions are separate nodes.
- Award lists cover only some venues and categories.

## Deviations

None so far.
