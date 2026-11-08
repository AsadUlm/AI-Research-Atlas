# How to Run the PageRank Analysis (Team Member 3)

The code is in `team/03_pagerank/src/`. It only reads the shared data and writes to `team/03_pagerank/results/`. It never changes files in `data/`.

## 1. Prepare the Python environment

From the repository root (Python 3.11 or newer; tested on 3.12):

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

No extra libraries are needed. PageRank, Spearman and Kendall's tau-b are written with numpy and pandas only.

## 2. Install the dataset

The citation graphs come with the dataset release, not with Git. Download `atlas-v1.0-20k.zip` from the `data-v1.0-20k` release on GitHub, then:

```bash
python -m src.shared.dataset_archive install path/to/atlas-v1.0-20k.zip
python -m src.shared.dataset_comparison --verify
```

This adds `data/processed/citation_feasibility/` (the two development graphs) next to the main dataset.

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

# Any future graph in the same node/edge schema (e.g. an NLP census)
python team/03_pagerank/src/pagerank_pipeline.py --graph custom --name nlp_census \
    --nodes path/to/nodes.csv --edges path/to/edges.csv
```

Options: `--cutoff YYYY-MM-DD` (default `2023-12-31`) and `--stats-only`.

Each run takes a few seconds and writes to `team/03_pagerank/results/<graph>/`. Running it again gives identical files.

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
| `pagerank_scores.csv` | Every paper's in/out-degree, PageRank at β = 0.5, 0.85 and 0.95, and ranks (reference graph) |
| `top_papers.csv` | Top 20 overall and top 10 per publication-year group at β = 0.85, with in-degree rank for comparison |
| `baseline_rank_correlation.csv` | PageRank against in-degree in the same snapshot: Spearman, Kendall tau-b, top-10/50/100 overlap, overall and per year group |
| `damping_sensitivity.csv` | Each β against β = 0.85, plus iterations to converge |
| `construction_sensitivity.csv` | Each graph variant against the full graph, on shared papers |
| `run_summary.json` | Dataset version, input file hashes, policies, β values, ε, seed, iterations |
| `degree_distribution.png` | In- and out-degree distributions (log-log) |
| `pagerank_vs_indegree.png` | PageRank against in-degree, coloured by publication year |
| `topk_overlap.png` | Top-K overlap with in-degree for each β, all edges and the cutoff snapshot |
| `citation_network_core.png` | Top 60 papers by PageRank and the citations among them |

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
