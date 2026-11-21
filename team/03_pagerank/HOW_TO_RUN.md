# How to Run the PageRank Analysis (Team Member 3)

The code is in `team/03_pagerank/src/`. It only reads the shared data and writes to `team/03_pagerank/results/`. It never changes files in `data/`.

## 1. Prepare the Python environment

From the repository root (Python 3.11 or newer; tested on 3.12):

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

PageRank, Spearman and Kendall's tau-b are written with numpy and pandas. scipy (already in `requirements.txt`) is used only to count connected components quickly on large graphs.

## 2. Install the dataset

The citation graphs come with the dataset release, not with Git. Download `atlas-v1.0-20k.zip` from the `data-v1.0-20k` release on GitHub, then:

```bash
python -m src.shared.dataset_archive install path/to/atlas-v1.0-20k.zip
python -m src.shared.dataset_comparison --verify
```

This adds `data/processed/citation_feasibility/` (the two development graphs) next to the main dataset.

**Final data: NLP citation dataset.** Download `atlas-nlp-citation-v1.0.zip` and its `.zip.sha256` from the `data-nlp-citation-v1.0` release (758 MB), then:

```bash
gh release download data-nlp-citation-v1.0 -D dist/      # or download both assets by hand into dist/
python -m src.nlp_citation.release install dist/atlas-nlp-citation-v1.0.zip
python -m src.nlp_citation.dataset verify
```

This installs `data/processed/atlas-nlp-citation-v1.0/` (about 1.7 GB).

## 3. Run the tests

```bash
python -m pytest team/03_pagerank/tests -q
```

The tests use synthetic graphs only. They check PageRank against the worked examples in lecture 11 (pages 18 and 33) and against a dense Google-matrix reference, and check the rank measures against brute-force definitions.

## 4. Run the pipeline

```bash
# Development graph: Hate Speech and Cyberbullying Detection census
python team/03_pagerank/src/pagerank_pipeline.py --graph topic_census

# Random 20k sample: graph statistics only (too sparse for PageRank)
python team/03_pagerank/src/pagerank_pipeline.py --graph main_sample

# Pilot one-hop graph: code checking only, must write outside results/
python team/03_pagerank/src/pagerank_pipeline.py --graph pilot_one_hop --output-dir /tmp/pilot_check

# Any graph in the same node/edge schema
python team/03_pagerank/src/pagerank_pipeline.py --graph custom --name my_graph \
    --nodes path/to/nodes.csv --edges path/to/edges.csv
```

### Final runs on the NLP citation dataset

Run these in order. The award list must be matched before the rankings; its result is committed in `relevance/relevance_awards.csv`.

```bash
D=data/processed/atlas-nlp-citation-v1.0

# 0. Match the award list to paper IDs by title (no citation data is read)
python team/03_pagerank/src/match_awards.py

# 1. Reference: strict 2023 snapshot (graph B) + held-out and award evaluation (~2 min, 1.5 GB)
python team/03_pagerank/src/pagerank_pipeline.py --graph custom --name nlp_census_2023 \
    --nodes $D/historical_nodes.csv --edges $D/historical_edges.csv --cutoff 2023-12-31 \
    --awards team/03_pagerank/relevance/relevance_awards.csv

# 2. Sensitivity: full graph cut by our own rule (graph A) (~2.5 min, 2.3 GB)
python team/03_pagerank/src/pagerank_pipeline.py --graph custom --name nlp_census \
    --nodes $D/nodes.csv --edges $D/edges.csv --cutoff 2023-12-31 \
    --awards team/03_pagerank/relevance/relevance_awards.csv

# 3. Chronology sensitivity: compare the rankings of graphs A and B (~1 min)
python team/03_pagerank/src/chronology_sensitivity.py
```

For a custom graph, the pipeline finds three files next to `--nodes`, or takes them from flags:
- `dataset_manifest.json`, so the dataset version is recorded
- `papers.csv`, for titles in `top_papers.csv` (`--papers`)
- `heldout_reference_edges.csv`, for the held-out evaluation (`--heldout`)

The held-out evaluation always uses the cutoff snapshot, never the all-edges graph. The design is fixed in [evaluation_protocol.md](evaluation_protocol.md). Times were measured on a 16 GB Mac; no GPU or Colab is needed.

Options: `--cutoff YYYY-MM-DD` (default `2023-12-31`), `--stats-only`, `--heldout`, `--papers` and `--awards`.

Development runs take a few seconds; the NLP runs take about 2 minutes each. Output goes to `team/03_pagerank/results/<name>/`. Running again gives the same results.

## 5. Input schema for a new graph

| File | Columns |
|---|---|
| nodes | `paper_id`, `year`, `publication_date` (`YYYY-MM-DD`), optional `is_external` |
| edges | `citing_paper_id`, `cited_paper_id` (extra columns are ignored) |

Without `is_external`, a node counts as external when it was published outside 2019–2025.

## 6. Outputs

| File | Contents |
|---|---|
| `graph_statistics.csv` | Nodes, edges, density, isolated and dangling nodes, weak components, external nodes and time-inverted edges, for every graph variant and snapshot |
| `pagerank_scores.csv` | Every paper's in/out-degree, PageRank at β = 0.5, 0.85 and 0.95, and ranks (reference graph). Gzipped (`.csv.gz`) above 100,000 rows; `pd.read_csv` reads it directly |
| `top_papers.csv` | Top 20 overall and top 10 per publication-year group at β = 0.85, with in-degree rank for comparison (and title and topic when `papers.csv` is available) |
| `baseline_rank_correlation.csv` | PageRank against in-degree in the same snapshot: Spearman, Kendall tau-b, top-10/50/100 overlap, overall and per year group |
| `damping_sensitivity.csv` | Each β against β = 0.85, plus iterations to converge |
| `construction_sensitivity.csv` | Each graph variant against the full graph, on shared papers |
| `heldout_evaluation.csv` | PageRank and in-degree at the cutoff against 2024–2025 citations: Spearman, Kendall, Precision@K, NDCG@K, overall and per year |
| `heldout_bootstrap.csv` | Paired bootstrap of PageRank (β = 0.85) minus in-degree (1,000 resamples, seed 42) |
| `award_precision.csv` | Award papers' hits in the top 100/1,000, median rank and within-year percentile |
| `chronology_sensitivity.csv` | Graph B vs graph A rankings (`nlp_census_2023/` only) |
| `run_summary.json` | Dataset version, manifest and input file hashes, policies, β values, ε, seed, iterations, held-out summary |
| `degree_distribution.png` | In- and out-degree distributions (log-log) |
| `pagerank_vs_indegree.png` | PageRank against in-degree, coloured by publication year |
| `topk_overlap.png` | Top-K overlap with in-degree for each β, all edges and the cutoff snapshot |
| `citation_network_core.png` | Top 60 papers by PageRank and the citations among them |
| `heldout_precision_at_k.png` | Precision@K against the top 1% by 2024–2025 citations, PageRank vs in-degree |

`main_sample` writes only `graph_statistics.csv`, `degree_distribution.png` and `run_summary.json`.

## 7. Settings and graph rules

| Setting | Value | Source |
|---|---|---|
| Edge direction | citing → cited | Lecture 11, pages 13–16 |
| Damping β | 0.85 reference; 0.5 and 0.95 for sensitivity | Lecture 11, page 32; experiment protocol |
| Dead ends | Kept; leaked mass re-inserted as (1 − S)/N | Lecture 11, page 40 (removing them is "bad", page 31) |
| Stopping rule | L1 change < ε = 1e-10 | Lecture 11, page 17 |
| Cutoff snapshot | Edges whose citing paper is published by the cutoff, between papers published by then | Experiment protocol (no temporal leakage) |
| Self-citations | Paper self-loops dropped. Author self-citations cannot be detected (no author data). | — |
| Time-inverted edges | Kept in the full graph; dropped in the `no_time_inverted` variant | — |
| External nodes | Kept in the full graph; dropped in the `without_external` variant (when the graph has any) | — |
| Ties in top-K | Broken by node-file order, so results are deterministic | — |
| Random seed | 42 (only for jitter in the core-network figure) | — |

`cited_by_count` is never used: it is today's total, not a historical value.

A cutoff graph is rebuilt from today's reference lists filtered by date. It is not what anyone could observe on the cutoff date.
