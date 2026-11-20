# Citation Graph Feasibility

Can a citation graph from OpenAlex support PageRank experiments? This bounded test measures that. **No PageRank was computed.** Results are in `results/tables/citation_feasibility.json`, and the code is `src/shared/citation_feasibility.py`.

## Result

| Graph | Verdict |
|---|---|
| Random 20,000-paper sample | Not suitable, and a larger random sample would not fix it |
| One-hop expansion from the pilot | Connected, but too biased for rankings |
| Closed census of one topic | **Works, with results limited to that community** |
| Census of a larger area or the whole definition | **Estimated to be feasible** on the free plan and a laptop. Not collected. |

## What was measured

| Measure | Random 20k sample | Pilot one-hop | Topic census (T12262) |
|---|---:|---:|---:|
| Nodes | 20,006 | 15,203 | 11,335 |
| Directed edges | 2,628 | 127,476 | 57,499 |
| Isolated nodes | 16,690 (83.4%) | 168 (1.1%) | 2,855 (25.2%) |
| Density | 0.0000066 | 0.00055 | 0.00045 |
| Mean outgoing edges per node | 0.13 | 8.38 | 5.07 |
| Weakly connected components | 17,529 | 179 | 2,889 |
| Largest component | 1,044 (5.2%) | 14,991 (98.6%) | 8,405 (74.2%) |
| Nodes with no outgoing edges | 17,840 (89.2%) | 3,641 (24.0%) | 4,203 (37.1%) |
| Largest in-degree | 161 | 1,478 | 632 |
| References inside the graph | 2,628 (0.6%) | 127,476 (21.5%) | 57,499 (24.4%) |
| References outside the graph | 468,476 | 465,379 | 178,155 |
| Edges where the citing year is earlier | 25 | 2,557 (2.0%) | 460 (0.8%) |
| Edges citing by 2023-12-31 | 1,610 | 120,725 | 29,517 |
| API credits | 0 | about 150 | about 114 |

**One-hop expansion** took the 700 pilot papers and fetched all 14,982 works they cite. The API returned all but 479 (3.2%). The topic census took every work in *Hate Speech and Cyberbullying Detection*, chosen as one coherent, recent community small enough for the budget.

## Why one-hop expansion is biased

It looks excellent on connectivity, but that comes from how the nodes were chosen. Works enter because a sampled paper cited them.

| Measure | One-hop neighbours | Random sample |
|---|---:|---:|
| Median `cited_by_count` | 128 | 3 |
| Mean `cited_by_count` | 1,153.8 | 16.9 |
| Inside the AI definition | 26.2% | 100% |
| Published before 2019 | 61.6% | 0% |

The graph is built from already-famous and older work, so a ranking would largely reflect that selection. It suits checking code, and it does not suit reporting influential papers.

The census has no such selection, because every work in the community enters. Its limit is scope: 75.6% of its references leave the graph, and results apply to that community alone.

## Estimated larger graphs

**These are estimates, not measurements.** Expected edges = works × references per work × share of references landing inside the node set. Reference rates come from the 700 pilot papers, and the intervals cover only their sampling error.

| Graph | Works | Credits | Expected edges (95% interval) | Edges per node | Sparse memory |
|---|---:|---:|---:|---:|---:|
| NLP and Language Models | 255,384 | 2,554 | 1.60M (1.33M–1.90M) | 6.3 | 15 MB |
| Computer Vision | 325,430 | 3,255 | 1.91M (1.59M–2.27M) | 5.9 | 18 MB |
| Machine Learning | 317,314 | 3,174 | 1.29M (0.94M–1.68M) | 4.1 | 13 MB |
| Robotics | 160,652 | 1,607 | 0.71M (0.56M–0.88M) | 4.4 | 7 MB |
| Whole definition | 1,151,498 | 11,515 | 7.58M (7.06M–8.21M) | 6.6 | 70 MB |

**The estimate passed an independent check.** The same reference rates predict 2,565 internal edges in the random 20k sample. The measured number is 2,628, a ratio of 1.02. The sample's edges played no part in the prediction.

About 28.8% of references are estimated to land inside the definition. The remaining 71% point outside it, mostly to older work or other fields.

**Computation is not the constraint.** Storing the whole-definition graph as a sparse matrix would take about 70 MB, assuming 8 bytes per edge and per node. Raw reference data would take about 1 GB, at the 873 bytes per work measured in the census. Budget is the constraint: the whole definition needs two calendar days, because a day allows about 9,000 credits above the client's safety floor.

## Recommendation

The estimate below used historical primary-topic counts. The [Phase 3 preflight](nlp_citation/README.md) measured 465,063 works when matching any of the 11 selected memberships, which exceeded the original Phase 3 collection cap. The cap was later lifted for free-quota collection, and the completed cursor traversal contains 465,175 distinct works.

**Run a census of one area,** with *NLP and Language Models* the best first choice. It fits in one day at about 2,554 credits, gives an estimated 1.6 million edges at 6.3 per node, and includes the language model literature. Add a second area later if the team wants a wider ranking.

Team decisions needed first:

- **Older works.** Most citations to foundational papers leave a 2019–2025 graph. Those works could be kept as extra nodes with no outgoing edges, using IDs already in the reference lists, but that changes the ranking method.
- **Isolated and dangling nodes.** Even the census has 25.2% isolated and 37.1% dangling nodes, partly because of incomplete references.
- **Edges against time.** Some edges point from an earlier year to a later one, often from preprint dating. They were counted and kept. A policy is needed before ranking.

## Dates and citation direction

All edges are stored as `citing_paper_id -> cited_paper_id`, with both publication dates.

**A graph cut at a date is a reconstruction.** "Edges citing by 2023-12-31" uses today's reference lists, filtered by publication date. It was not what anyone could have observed in 2023: reference lists, topics and index coverage all come from the present. Later indexing may have added papers that were unknown then.

Today's `cited_by_count` is never used as a historical value. It appears here only to measure selection bias.

**Recent references are incomplete.** 80.7% of 2019 works have references listed, against 64.4% of 2025 works, and 52.7% of sampled 2025 papers have no citations yet. Recent papers will be under-connected in both directions.

## Outputs

| Location | Contents | Tracked by Git |
|---|---|---|
| `results/tables/citation_feasibility.json` | All metrics, exact queries and API usage | Yes |
| `results/tables/citation_feasibility_graphs.csv` | Measured graph table | Yes |
| `results/tables/citation_feasibility_scaling.csv` | Estimated larger graphs | Yes |
| `data/processed/citation_feasibility/` | Nodes and edges for both test graphs | No |
| `data/raw/citation_feasibility/` | Unmodified API records | No |
