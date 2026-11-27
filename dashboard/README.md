# AI Research Atlas dashboard

Explore the saved K-Means, Apriori and PageRank results for Ajou University SCE331. The app runs locally from the project checkout.

## Setup and launch

From the repository root with Python 3.11 or later in an active virtual environment:

```bash
python -m pip install -r requirements.txt -r dashboard/requirements.txt
python -m streamlit run dashboard/app.py
```

For the project's Windows uv environment, the equivalent install command is `uv pip install --python .venv/Scripts/python.exe -r requirements.txt -r dashboard/requirements.txt`.

Open the local URL printed by Streamlit. The project theme and telemetry settings are in `.streamlit/config.toml`. The viewer reads local files and needs neither an OpenAlex key nor a training run.

## Data scopes

- **General AI sample (`atlas-v1.0-20k`).** A fixed quota of 2,858 works per year gives 20,006 papers from 2019–2025. Apriori uses one label transaction per paper. K-Means uses the 14,990 works with usable title and abstract text. The fixed annual sample count reflects collection design.
- **NLP citation census (`atlas-nlp-citation-v1.0`).** The full collection contains 465,175 indexed works across 11 selected OpenAlex topics. The evaluation compares PageRank and in-degree on the same strict graph of 254,867 historical works through December 2023. Links from 2024–2025 publications are reserved for evaluation.

## Reproduce the saved displays

Install missing datasets using the two versioned releases. Verify the downloaded ZIP and companion SHA-256 before installing.

```bash
python -m src.shared.dataset_archive install path/to/atlas-v1.0-20k.zip
python -m src.shared.dataset_comparison --verify
python -m src.nlp_citation.release install path/to/atlas-nlp-citation-v1.0.zip
python -m src.nlp_citation.dataset verify
```

| Section | Saved inputs |
|---|---|
| Research overview | K-Means model card and yearly denominators, Apriori topic summary, NLP manifest and coverage, strict held-out PageRank comparison |
| Research clusters | `team/01_clustering/results/` cluster summaries, yearly distributions, centroid terms, representative papers, selection grid and held-out evaluation |
| Topic associations | `team/02_association_rules/results/` topic and keyword run summaries and temporal rule validation |
| Citation influence | `team/03_pagerank/results/nlp_census_2023/` graph stats, top papers, compressed scores and held-out evaluation, plus the matching NLP manifest |
| Cross-method insights | `results/integrated/` reproduction, overlap and temporal comparison, the full clustering label table, and the published NLP overlap report |

After verification, launch the app from the same checkout with the matching saved outputs. It recreates the displayed charts, filters and summaries from these files. The chart and table controls read the committed algorithm artifacts directly.

Charts retain the saved study denominators and cutoff. Small inputs are cached by file modification time. The citation scatter reads the compressed score table in chunks and retains at most 1,600 points. Its sampling design is described below the chart. The full edge lists, raw abstracts and saved model arrays stay out of the viewer.

If a section reports a missing or incompatible artifact, install the correct dataset version or restore the saved result file. Keep the strict `nlp_census_2023` result directory for predictive comparisons. The full census has a separate set of descriptive rankings.

## Navigate and read the results

Choose a section in the sidebar. Each page opens with **What am I looking at?**, states a **Key finding**, and offers a collapsed **How was this calculated?** section with methods and limits. Chart captions and visible summaries carry the main interpretation. Widget help and chart hovers provide extra detail.

| Page | Question and controls |
|---|---|
| Research overview | How do the two collections support the three methods? The upper chart is the fixed sampling quota. The lower chart counts indexed NLP works on its own vertical scale. |
| Research clusters | How are eligible texts grouped, and how do their shares change? Select a cluster and optionally a comparator. Annual shares use eligible text counts for each year. The low silhouette indicates overlap, and cluster names are provisional. |
| Topic associations | Which labels occur together, and which rules persist? Switch between Topics and exploratory Keywords, filter the saved discovery rules, and inspect one rule across both periods. The cards describe the full run. |
| Citation influence | Which ranking aligns better with later citations? **Evaluation cohort** changes the metric comparison. **Ranking list** changes the saved papers you can browse below. The rank scatter describes a deliberately selected subset. |
| Cross-method insights | Is a topic rule more common inside a text cluster? Toggle Holm support and choose a cluster–rule pair. Read confidence fractions and the gap in percentage points together. |

### Terms for the demo

- **Silhouette** measures cluster separation. **Seed ARI** measures agreement across clusterings beyond chance.
- **Support** is the share of papers with both labels. **Confidence** is the share with B among papers with A. **Lift** compares confidence with B's overall frequency. **Persistence** means the original thresholds were met again on held-out papers.
- **In-degree** counts incoming citations. **PageRank** weighs citations using the network positions of the citing works. **Spearman** measures rank agreement. **Precision@100** gives the share of the top 100 in the later top 1%, including boundary ties. **NDCG@100** rewards placing papers with more later citations earlier.
- **Wilson intervals** describe uncertainty for individual confidence estimates. **Holm support** accounts for testing multiple candidates. Compare fractions alongside the intervals. For example, 11/11 in C14 is descriptive and carries more uncertainty than 67/67 in C13.

## Test locally

```bash
python -m pytest dashboard/tests -q
```

The UI tests use the saved artifacts and exercise all five sections, the cluster selection, rule filters, empty results, citation cohorts and the enrichment filter. They also check that page rendering avoids network access and K-Means fitting. Dashboard-specific libraries are Streamlit and Plotly. The verified environment used Streamlit 1.67.0 and Plotly 6.9.0.

## 85-second demo

| Time | Sequence |
|---|---|
| 0–15 s | Open **Research overview**. Point out the fixed annual general AI sample and the separate NLP citation census. |
| 15–32 s | Open **Research clusters**. Select C1, compare its annual share with another cluster and show representative papers. |
| 32–48 s | Open **Topic associations**. Keep Topics and enable **Persistent only**. Show the change from 78 to 58 rules and inspect one discovery/held-out pair of rows. |
| 48–69 s | Open **Citation influence**. Keep **Evaluation cohort** on all historical years. Point to the in-degree and PageRank comparison and explain the 2024–2025 outcome. |
| 69–85 s | Open **Cross-method insights**. Keep the Holm filter on. Show C1's 307/513 inside and 53/273 outside and point out the +40.4 percentage point gap. |

Use the repository's [integration method](../docs/integration/cluster_rules.md) and [PageRank protocol](../team/03_pagerank/evaluation_protocol.md) when explaining the scope and limitations.

Codex assisted with implementation and verification of this viewer. The underlying algorithm implementations and saved research artifacts come from the team workspaces.

