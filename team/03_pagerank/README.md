# Team Member 3: Citation Network and PageRank

**Branch:** `feature/pagerank`

## Responsibilities

- Citation data extraction and graph construction
- PageRank and identifying influential papers
- Comparison with citation-based baselines
- Graph and ranking evaluation

**Algorithm status:** planned only. No PageRank code exists yet.

## Read this first

**The main dataset cannot support PageRank.** It has 471,104 references, but only 2,628 link two sample papers, and 83.4% of papers are isolated. Random sampling causes this, so more random sampling will not fix it. Your first task is to agree a citation-focused collection with Team Member 1.

`docs/citation_feasibility.md` has the measurements and options. The recommended first step is a census of one area, *NLP and Language Models*: about 2,554 credits, one day, and an estimated 1.6 million edges.

## Input

For building and testing code, two small graphs already exist in `data/processed/citation_feasibility/`, with both dates on every edge:

- `topic_census_T12262_*.csv`: 11,335 nodes and 57,499 edges, a complete community. Use this one for development.
- `pilot_one_hop_*.csv`: 15,203 nodes and 127,476 edges. Connected, but too biased to report rankings from.

The random sample's references are in `citation_edges.csv` and `papers.csv`:

```python
import pandas as pd

edges = pd.read_csv("data/processed/citation_edges.csv")
papers = pd.read_csv("data/processed/papers.csv", keep_default_na=False)
internal = edges[edges["cited_paper_in_sample"]]
```

## Citation graph requirements

- Keep the direction: an edge goes from the citing paper to the cited paper.
- State how you handle external nodes, self-citations and dangling nodes.
- Build graphs as of a cutoff date, using only edges whose citing paper was published by then.
- Report node count, edge count, density, components and isolated nodes for every graph.

External works in `citation_edges.csv` have no year or outgoing references, because only the sampled papers were fully collected.

Decide these before ranking: how to treat pre-2019 works, which receive many citations but sit outside a 2019–2025 graph; how to handle the 37.1% of census nodes with no outgoing edges; and what to do with the 0.8% of edges where the citing year is earlier than the cited year.

## Planned ranking experiments

- PageRank with a reference damping factor of 0.85
- Sensitivity to damping factors such as 0.5, 0.85 and 0.95
- Sensitivity to graph construction, such as with and without external nodes
- Top-K lists overall and within publication-year groups

## Evaluation

| Measure | Plan |
|---|---|
| Baseline | Historical in-degree at the same cutoff, from dated edges |
| Rank correlation | Spearman and Kendall |
| Top-K | Overlap with the baseline, and precision against independent relevance criteria |

Define relevance criteria before viewing the ranking, and do not base them only on citation counts. Award lists are one option.

## Historical evaluation limitations

- **`cited_by_count` is today's total.** Never use it as the count available in 2023. That would leak future information.
- **Older papers have had longer to be cited,** so compare within year groups as well as overall.
- **Topic labels are current,** which may affect which papers enter a historical graph.
- **OpenAlex references are incomplete.** 80.7% of 2019 works list references, against 64.4% of 2025 works. A missing list may reflect metadata, not an absence of references.
- **A graph cut at a date is a reconstruction.** It uses today's reference lists filtered by date, so never describe it as what was known in 2023.

## Expected outputs

Save to `results/` in this workspace.

**Tables:** `graph_statistics.csv`, `pagerank_scores.csv`, `top_papers.csv`, `baseline_rank_correlation.csv`, `damping_sensitivity.csv`

**Figures:** `degree_distribution.png`, `citation_network_core.png`, `pagerank_vs_indegree.png`, `topk_overlap.png`

## Connection to the shared pipeline

Citation extraction lives in `src/shared/preprocessing.py`. Build the graph in this workspace's `src/`. A larger collection should reuse `src/shared/citation_feasibility.py` and `src/shared/openalex_client.py`. Cursor pages are cached as they arrive, so an interrupted run can restart, but this has not been tested at census scale. `results/tables/most_referenced_external_works.csv` lists the works the sample cites most often.
