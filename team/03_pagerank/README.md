# Team Member 3: Citation Network and PageRank

**Branch:** `kaunghko`

## Responsibilities

- Citation data extraction and graph construction
- PageRank and identifying influential papers
- Comparison with citation-based baselines
- Graph and ranking evaluation

**Algorithm status:** final results computed on the NLP citation dataset `atlas-nlp-citation-v1.0` (2026-11-21).

## Current status

| Part | Status |
|---|---|
| Graph builder (`src/citation_graph.py`) | Done. Rules for external nodes, cutoff snapshots, self-citations, time-inverted edges |
| PageRank (`src/pagerank.py`) | Done. Lecture 11, page 40 algorithm |
| Pipeline, evaluation and figures (`src/pagerank_pipeline.py`, `src/evaluation.py`) | Done. All tables and figures |
| Held-out and award evaluation (`src/heldout_evaluation.py`, `src/match_awards.py`) | Done. Pre-registered in [evaluation_protocol.md](evaluation_protocol.md) and [relevance_criteria.md](relevance_criteria.md) before any ranking was run |
| Tests (`tests/`) | 33 tests, synthetic data only |
| Development run (`results/topic_census/`) | Done. One small community; not final findings |
| Main-sample check (`results/main_sample/`) | Done. Confirms 2,628 internal edges and 83.4% isolated papers |
| Citation-focused collection | **Done** by Team Member 1: release `data-nlp-citation-v1.0` |
| **Final results** | **Done**: `results/nlp_census_2023/` (reference) and `results/nlp_census/` (sensitivity) |

How to run everything: [HOW_TO_RUN.md](HOW_TO_RUN.md).

## Data

The random 20k sample cannot support PageRank: only 2,628 of its 471,104 references link two sampled papers, and 83.4% of papers are isolated. Team Member 1 therefore collected a census of 11 NLP topics, 2019–2025: `atlas-nlp-citation-v1.0` (see `docs/nlp_citation/`).

| Graph | Nodes | Edges | Isolated | Dangling |
|---|---:|---:|---:|---:|
| Full graph (`nodes.csv`, `edges.csv`) | 465,175 | 4,855,398 | 15.0% | 25.1% |
| **B: strict snapshot at 2023-12-31** (`historical_*.csv`), reference | 254,867 | 1,706,030 | 19.7% | 34.0% |
| A: full graph cut at 2023-12-31 by our rule (keeps time-inverted edges) | 254,867 | 1,766,606 | 19.1% | 32.5% |

The 2,246,232 citations from 2024–2025 works to graph B's papers (`heldout_reference_edges.csv`) are used only as a later outcome.

## Main results (`results/nlp_census_2023/`, β = 0.85)

All rankings use only edges up to 2023-12-31. Evaluation follows the pre-registered protocol.

- **Most influential papers:** BERT ranks first by both PageRank and in-degree. PageRank's top 20 is dominated by 2019 pre-training papers (RoBERTa, XLNet, T5, GPT-3, BART, Sentence-BERT). It also lifts some papers with few citations: *Strategies for Structuring Story Generation* is 3rd with 171 citations (in-degree rank 949). One paper with only 42 citations ranks 18th because it is one of just 3 in-graph references of MT-DNN (5th).
- **Agreement with in-degree:** Spearman 0.969 and Kendall 0.878 overall, but only 5 of the top 10 and 42 of the top 100 are shared.
- **Predicting 2024–2025 citations: in-degree beats PageRank** overall and in every publication year 2019–2023.
  - Spearman 0.505 vs 0.577; Precision@100 0.66 vs 1.00; NDCG@100 0.42 vs 0.72.
  - Paired bootstrap, PageRank minus in-degree (1,000 resamples, seed 42): Spearman −0.072 (95% CI −0.073 to −0.071), NDCG@100 −0.30 (−0.43 to −0.21).
  - By the pre-registered rule, PageRank does **not** predict later citations better.
- **Award papers:** 37 of the 39 best-paper awards are in the graph.

  | | Median overall rank | Median within-year percentile | In top 1,000 |
  |---|---:|---:|---:|
  | PageRank | 28,480 | top 4.5% | 7 |
  | In-degree | 16,085 | top 4.0% | 7 |

  Both place award papers high within their year; neither separates them well overall.
- **Sensitivity:**
  - Damping barely matters (Spearman ≥ 0.9997 between β values).
  - Chronology handling, A vs B ([chronology_sensitivity.csv](results/nlp_census_2023/chronology_sensitivity.csv)), leaves the whole ranking stable (Spearman 0.986). However, it changes half of PageRank's top 10 at β = 0.85 and 8 of 10 at β = 0.95, while in-degree's top 10 is unchanged.
  - Excluding 2019 papers (the left-boundary check) gives the same conclusion (Spearman 0.526 vs 0.580).

**Interpretation:** the later outcome is itself a citation count, so it favours in-degree. PageRank measures something different: prominence passed along citation chains, which favours older papers and papers cited by influential works with short reference lists. These rankings describe structural prominence in this NLP network, not paper quality.

## Citation graph rules

- Edges point from the citing paper to the cited paper.
- Graph B is the reference. Graph A, and the variants without time-inverted edges and with only the largest component, are sensitivity checks.
- Dangling nodes are kept and their leaked mass is re-inserted (lecture 11, p. 40).
- There are no external nodes: works outside the 11 topics or published before 2019 are not in the dataset.
- Only paper self-loops can be detected (no author data).

## Historical evaluation limitations

- **`cited_by_count` / `present_day_cited_by_count` is today's total.** It is never used as a 2023 value; that would leak future information.
- **Older papers have had longer to be cited,** so results are also given within publication years.
- **Topic labels are current,** which affects which papers enter the network.
- **References are incomplete,** especially for recent works, and 2024–2025 citations were still accumulating at collection (2026-11-19).
- **A graph cut at a date is a reconstruction** from today's reference lists filtered by date, never what was known in 2023.
- **The 2019 boundary:** citations to pre-2019 work (e.g. the Transformer) are outside the network.
- **Preprints and published versions** are separate nodes (for example, Transformer-XL appears twice in the top 20).

## Outputs

Each results folder contains:
- **Tables:** `graph_statistics.csv`, `pagerank_scores.csv[.gz]`, `top_papers.csv` (with titles), `baseline_rank_correlation.csv`, `damping_sensitivity.csv`, `construction_sensitivity.csv`, `heldout_evaluation.csv`, `heldout_bootstrap.csv`, `award_precision.csv`, plus `chronology_sensitivity.csv` in `nlp_census_2023/`.
- **Figures:** `degree_distribution.png`, `citation_network_core.png`, `pagerank_vs_indegree.png`, `topk_overlap.png`, `heldout_precision_at_k.png`.

`nlp_census/` is graph A. Its `pagerank_scores`, `top_papers` and core figure use the all-edges graph (including 2024–2025 citations) and are structural only. Its held-out evaluation uses the 2023 cutoff.

## AI assistance disclosure (this workspace)

| Files | AI assistance |
|---|---|
| `src/*.py` | Code drafted by AI (Claude Code), reviewed and run by Team Member 3 |
| `tests/` | Tests drafted by AI |
| `evaluation_protocol.md`, `relevance_criteria.md`, `relevance/award_sources.csv` | Drafted by AI (award list compiled from web sources listed per row), reviewed by Team Member 3 before any ranking was run |
| `HOW_TO_RUN.md`, this README | Documentation drafted by AI |
| `results/` | Generated by running the code above |
