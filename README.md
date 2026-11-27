# AI Research Atlas

**Discovering Research Trends, Hidden Connections, and Influential Papers**

A three-person project for **Ajou University · SCE331 Data Mining**. AI Research Atlas studies OpenAlex publications from 2019–2025 using **K-Means** to group paper texts, **Apriori** to find co-occurring labels, and **PageRank** to analyze citation-network structure. Temporal evaluations measure how findings carry into later publications. A local Streamlit dashboard lets readers explore the saved results and their limitations.

## Quick start on Windows

From the repository root in PowerShell, use Python 3.11 or later. The project was tested on Python 3.12. Run the first line only when creating a new environment.

```powershell
uv venv .venv
uv pip install --python .venv/Scripts/python.exe -r requirements.txt -r dashboard/requirements.txt
```

[Install and verify the two datasets](#install-the-versioned-datasets), then launch from the same checkout so the app can find the saved result files.

```powershell
.\.venv\Scripts\python.exe -m streamlit run dashboard/app.py
```

Open the local URL printed by Streamlit, usually `http://localhost:8501`. If that port is occupied, choose another free port, for example `8507`.

```powershell
.\.venv\Scripts\python.exe -B -m streamlit run dashboard/app.py --server.port 8507 --server.address 127.0.0.1
```

If an existing uv environment reports `No module named pip`, use the `uv pip install --python ...` command above with that environment. For a virtual environment that already has pip, the equivalent is `.\.venv\Scripts\python.exe -m pip install -r requirements.txt -r dashboard/requirements.txt`.

## Interactive Research Dashboard

The app reads local datasets and saved research outputs. Normal viewing works offline, needs no OpenAlex API key, and uses existing scores, rules and assignments. Each page includes a plain-English introduction, a key finding and an expandable explanation of the calculation.

| Page | What to explore |
|---|---|
| **Research Overview** | General AI sample and NLP census statistics, annual coverage on separate scales, main findings and data provenance. |
| **Research Clusters** | Select and compare K-Means clusters by size and annual share. Inspect draft labels, TF-IDF terms, representative papers and model evaluation. |
| **Topic Associations** | Explore topic and keyword rules, filter by support, confidence and lift, and inspect discovery and held-out metrics for a selected rule. |
| **Citation Influence** | Compare PageRank with in-degree on the historical NLP graph. Select an evaluation cohort or browse a separate list of top papers and ranking differences. |
| **Cross-Method Insights** | Compare topic-rule confidence inside a cluster and among other eligible papers. Inspect historical and held-out fractions, Wilson intervals, Holm-adjusted tests and corpus overlap. |

![Research Overview in Streamlit showing both datasets, annual counts and the five-page sidebar](docs/assets/dashboard-overview.jpg)

See the [dashboard guide](dashboard/README.md) for required artifacts, troubleshooting and an 85-second demo route.

## Datasets and provenance

| Version | Scope and contents | Used for |
|---|---|---|
| **`atlas-v1.0-20k`** | **20,006 OpenAlex works**, 2,858 sampled each year from 2019–2025. Includes topic and keyword metadata and **14,990** papers with usable title and abstract text. | K-Means, Apriori and their integration |
| **`atlas-nlp-citation-v1.0`** | **465,175 unique works**, 11 selected NLP topics from 2019–2025, and **4,855,398** internal citation links. Includes a strict historical graph and held-out links. | PageRank and the in-degree baseline |

Equal annual quotas give each year the same sample size at collection. The AI sample's citation subgraph had only 2,628 internal edges and 83.4% isolated works, so the team collected a separate NLP corpus for network analysis. The census covers indexed works matching the NLP query. Report the two counts and annual profiles separately because the collection rules differ and the work IDs overlap. The flat AI curve reflects the sample quota. Use the population tables and sampling weights described in the collection guide for broader AI estimates. [Collection design](docs/data_collection.md), [citation feasibility](docs/citation_feasibility.md), [NLP scope](docs/nlp_citation/README.md).

### Install the versioned datasets

With access to the GitHub repository, download these Release assets and their companion files into `dist/` under the checkout. GitHub's automatic **Source code (zip)** contains a source checkout. Use the named assets below for the scientific data.

| Release | Files to download |
|---|---|
| [`data-v1.0-20k`](https://github.com/AsadUlm/AI-Research-Atlas/releases/tag/data-v1.0-20k) | `atlas-v1.0-20k.zip` and `atlas-v1.0-20k.zip.sha256` |
| [`data-nlp-citation-v1.0`](https://github.com/AsadUlm/AI-Research-Atlas/releases/tag/data-nlp-citation-v1.0) | `atlas-nlp-citation-v1.0.zip` and `atlas-nlp-citation-v1.0.zip.sha256` |

From the repository root, verify both downloads before running the installers.

```powershell
foreach ($archive in @("dist/atlas-v1.0-20k.zip", "dist/atlas-nlp-citation-v1.0.zip")) {
    $expected = ((Get-Content -LiteralPath "$archive.sha256" -Raw) -split '\s+')[0]
    $actual = (Get-FileHash -LiteralPath $archive -Algorithm SHA256).Hash
    if ($actual -ne $expected) {
        throw "SHA-256 mismatch for $archive"
    }
    Write-Output "Verified $archive"
}

.\.venv\Scripts\python.exe -m src.shared.dataset_archive install dist/atlas-v1.0-20k.zip
.\.venv\Scripts\python.exe -m src.shared.dataset_comparison --verify
.\.venv\Scripts\python.exe -m src.nlp_citation.release install dist/atlas-nlp-citation-v1.0.zip
.\.venv\Scripts\python.exe -m src.nlp_citation.dataset verify
```

The AI archive installs the main files under `data/processed/` and includes a 5,005-work subset, population tables and citation diagnostics. The NLP ZIP is about 758 MB and expands to about 1.7 GB. Its installer creates `data/processed/atlas-nlp-citation-v1.0/` and expects a new destination. If the datasets are already installed, run only the two verification commands. Use the frozen releases to reproduce this study. A new API draw can differ even with the same seed because OpenAlex changes over time. [AI data dictionary](docs/data_dictionary.md), [NLP data dictionary](docs/nlp_citation/data_dictionary.md), [release integrity](docs/release_integrity_atlas-v1.0-20k.md).

## Algorithms and methodology

| Method | Design |
|---|---|
| **K-Means** | Represents titles and abstracts with TF-IDF. Candidate settings were evaluated on 2023 data after training on 2019–2022. The final `K=20` model was fitted on 2019–2023 and applied to 2024–2025. Silhouette measures separation, ARI measures assignment stability and OpenAlex topic agreement provides context. Centroid terms and representative papers inform draft labels. [Workspace](team/01_clustering/README.md) |
| **Apriori** | Uses one transaction per paper, with separate runs for topics and keywords. Frequent itemsets generate directional rules scored by support, confidence and lift. Rules discovered in 2019–2023 were checked against the same thresholds in 2024–2025. [Workspace](team/02_association_rules/README.md), [run guide](team/02_association_rules/HOW_TO_RUN.md) |
| **PageRank** | Uses directed links from citing works to cited works. PageRank at `β=0.85` and in-degree rank the same strict graph through December 31, 2023. The outcome counts distinct citing works from 2024–2025. Spearman measures rank agreement, Precision@100 measures the share of the first 100 in the top 1% by later citations, including boundary ties, and NDCG@100 rewards placing works with more later citations earlier. [Workspace](team/03_pagerank/README.md), [evaluation protocol](team/03_pagerank/evaluation_protocol.md) |
| **K-Means × Apriori** | Joins frozen cluster assignments with topic transactions by OpenAlex ID. Held-out Fisher tests and Holm adjustment assess whether rule confidence is higher inside a cluster than among the remaining eligible texts. PageRank provides a complementary analysis of the separate NLP corpus. [Integration protocol and results](docs/integration/cluster_rules.md) |

## Main research findings

- **K-Means.** The 14,990 eligible texts produced **20 overlapping clusters**. Validation silhouette was **0.0161**, model-selection seed ARI was **0.534**, and held-out silhouette was **0.0146**. [Selection grid](team/01_clustering/results/tables/k_selection_summary.csv), [held-out evaluation](team/01_clustering/results/reports/heldout_evaluation.json).
- **Apriori.** Of **78 topic rules**, **58** persisted in 2024–2025. Of **47 exploratory keyword rules**, **19** persisted. Persistence means meeting the original thresholds again. [Topic run](team/02_association_rules/results/run_summary.json), [keyword run](team/02_association_rules/results/keywords/run_summary.json).
- **Integration.** The analysis matched **14,990** papers and screened **1,560** cluster–rule combinations. **50** met historical criteria, **18** had enough held-out observations to test, and **10** showed higher confidence inside the cluster after Holm adjustment. [Reproduction summary](results/integrated/reproduction.json).

The strict citation graph contains **254,867 works and 1,706,030 links**. Both rankings were evaluated on **2,246,232** links from 2024–2025 works to historical candidates. BERT ranks first by both historical scores. [Graph statistics](team/03_pagerank/results/nlp_census_2023/graph_statistics.csv), [top papers](team/03_pagerank/results/nlp_census_2023/top_papers.csv).

| Later-citation metric | PageRank (β = 0.85) | In-degree |
|---|---:|---:|
| Spearman ρ | 0.50508 | **0.57733** |
| Precision@100 | 0.66 | **1.00** |
| NDCG@100 | 0.41932 | **0.72119** |

**In-degree scored higher on all three metrics in this retrospective NLP evaluation.** The result applies to predicting later citation counts under this graph boundary and protocol. [Saved evaluation table](team/03_pagerank/results/nlp_census_2023/heldout_evaluation.csv).

## Reproduce and test

Install the frozen data and run the verifiers above to reproduce the dashboard displays from the saved artifacts. For the full test environment, install the [K-Means requirements](team/01_clustering/requirements.txt), which add scikit-learn.

```powershell
uv pip install --python .venv/Scripts/python.exe -r team/01_clustering/requirements.txt
.\.venv\Scripts\python.exe -m pytest dashboard/tests -q
.\.venv\Scripts\python.exe -m pytest -q
```

The research pipelines have separate run instructions. Some runs write result files to their configured output directories. [K-Means runs](team/01_clustering/README.md), [Apriori runs](team/02_association_rules/HOW_TO_RUN.md), [PageRank runs](team/03_pagerank/HOW_TO_RUN.md), [integration runs](docs/integration/cluster_rules.md#reproduce).

Collection metadata records queries, seeds and timestamps. An OpenAlex key is only needed for fresh collection. Keep local credentials in an ignored `.env` based on [`.env.example`](.env.example) or in the environment. Keep dataset ZIPs and raw API files outside Git history. [Collection and reproducibility](docs/data_collection.md), [maintainer release guide](docs/publishing_dataset_release.md).

## Project structure

```text
dashboard/                   Streamlit views, local artifact readers, tests and launch guide
.streamlit/                  Streamlit theme and server configuration
team/                        Team workspaces and experiments
  01_clustering/             K-Means code, experiments and interpretation
  02_association_rules/      Apriori code, topic and keyword results
  03_pagerank/               Citation graph, ranking code and temporal evaluation
src/                         Shared data pipelines and integration code
  shared/                    Collection, preprocessing, archives and validation
  nlp_citation/              NLP census collection, graph exports and release tooling
  integration/               K-Means × Apriori evaluation
data/                        Dataset manifests, pilot files and local dataset destinations
results/integrated/          Integration tables, reproduction metadata and figures
notebooks/                   Shared data preparation and validation notebooks
docs/                        Data definitions, protocols and release documentation
tests/                       Shared data and integration tests
```

## Scientific limitations

- **K-Means.** Clusters overlap, names are provisional, and text eligibility varies by year and publication type. Annual cluster shares describe eligible texts in the sample.
- **Apriori.** OpenAlex assigns current labels to historical papers. Related taxonomy labels and small keyword counts can yield high confidence or lift. Co-occurrence is descriptive evidence about labels and does not establish causation.
- **PageRank.** Publication dates approximate citation timing. The retrospective comparison depends on the graph boundary, publication age, and available references and classifications. The in-degree advantage is specific to this evaluation.
- **Integration.** The statistical join covers K-Means and Apriori within the AI sample. Overlap with the NLP census is documented separately. Estimates depend on text eligibility, label assignment and antecedent counts.

## Team contributions

| Member | Work | Workspace | Development branch |
|---|---|---|---|
| 1 | Data collection, preprocessing, K-Means and integration | [Clustering](team/01_clustering/) | `labilade` |
| 2 | Apriori and trend analysis | [Association rules](team/02_association_rules/) | `feature/apriori` |
| 3 | Citation network, PageRank and ranking evaluation | [PageRank](team/03_pagerank/) | `kaunghko` |

All members contribute to the report, analysis and presentation.

## References and AI assistance

The project uses bibliographic metadata from OpenAlex, which releases its data under CC0. The team documented its AI scope, dataset suitability checks and temporal evaluation design. [OpenAlex API](https://help.openalex.org/api/), [OpenAlex data licensing](https://openalex.org/transparency), [AI definition review](docs/ai_definition_review.md), [dataset suitability](docs/dataset_suitability.md), [shared experiment protocol](docs/experiment_protocol.md).

Claude Code and Codex assisted with data engineering, scientific validation, integration analysis, dashboard implementation and documentation. AI-assisted code and tests include shared infrastructure, notebooks and parts of the algorithm workspaces. Draft topic selections and cluster names require team review. The PageRank workspace records AI assistance with its evaluation protocol and award list, along with Team Member 3's review and execution. The team remains responsible for verifying and interpreting the work. Datasets came from OpenAlex, research figures and tables were produced by running the code, and synthetic test fixtures are identified as such. [K-Means disclosure](team/01_clustering/README.md#ai-assistance-disclosure), [PageRank disclosure](team/03_pagerank/README.md#ai-assistance-disclosure-this-workspace), [dashboard disclosure](dashboard/README.md).
