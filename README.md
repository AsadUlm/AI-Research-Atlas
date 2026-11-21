# AI Research Atlas

**Discovering Research Trends, Hidden Connections, and Influential Papers**

Ajou University, SCE331 Data Mining. A three-person team project studying AI publications from 2019 to 2025, using data from the OpenAlex API.

## Research questions

1. How are AI research areas organized into groups of similar papers?
2. Which AI research topics frequently appear together, and how do those connections change over time?
3. Which publications are structurally influential in AI citation networks?

| Method | Role |
|---|---|
| K-Means Clustering | Find groups of similar papers |
| Apriori Association Rule Mining | Find frequent combinations of research topics |
| PageRank | Rank influential papers in citation networks |

## Team

| Member | Work | Workspace | Branch |
|---|---|---|---|
| 1 | Data collection, preprocessing, K-Means, integration | `team/01_clustering/` | `labilade` |
| 2 | Apriori and trend analysis | `team/02_association_rules/` | `feature/apriori` |
| 3 | Citation network and PageRank | `team/03_pagerank/` | `kaunghko` |

All members contribute to the report, analysis and presentation.

## Current status

K-Means and Apriori have run on the frozen **`atlas-v1.0-20k`** sample. The Phase 3 integration reproduced the 78 historical topic rules and compared them across the 20 frozen text clusters. PageRank has run on the separate NLP citation census **`atlas-nlp-citation-v1.0`** (release `data-nlp-citation-v1.0`): 465,175 works and 4,855,398 internal citation edges, with a strict 2023 snapshot (254,867 works, 1,706,030 edges) and 2024–2025 citations as a later outcome. BERT ranks first. In-degree predicts 2024–2025 citations better than PageRank (Spearman 0.577 vs 0.505), following a protocol fixed before any ranking was run. See [team/03_pagerank/README.md](team/03_pagerank/README.md).

| Item | Pilot | 5k | Main |
|---|---:|---:|---:|
| Papers | 700 | 5,005 | 20,006 |
| Papers per year | 100 | 715 | 2,858 |
| Usable for clustering | 525 | 3,725 | 14,990 |
| Missing abstracts | 23.0% | 23.5% | 23.0% |
| Missing keywords | 0.00% | 0.16% | 0.13% |
| Citation references | 16,863 | 117,365 | 471,104 |
| Internal citation edges | 1 | 161 | 2,628 |

The main dataset supports K-Means, topic-based Apriori and temporal analysis, and keyword Apriori at low support. Its sparse internal citation graph motivates the separate topic-focused PageRank census. See [docs/dataset_suitability.md](docs/dataset_suitability.md) and [docs/citation_feasibility.md](docs/citation_feasibility.md).

## Repository structure

```text
├── data/
│   ├── raw/                 Unmodified API records and collection metadata
│   └── processed/           Main dataset, plus pilot_700/, sample_5k/, citation_feasibility/,
│                            atlas-nlp-citation-v1.0/ (NLP citation census, separate release)
├── src/shared/
│   ├── ai_definition.py        The documented definition of AI research
│   ├── openalex_client.py      API client and pilot collection
│   ├── dataset_collection.py   Staged, resumable collection
│   ├── definition_review.py    Definition measurements and population counts
│   ├── preprocessing.py        Builds the shared datasets
│   ├── data_validation.py      Quality statistics, gates and suitability checks
│   ├── dataset_comparison.py   Compares versions and verifies files by hash
│   ├── dataset_archive.py      Builds and installs the dataset archive
│   └── citation_feasibility.py Bounded citation graph test
├── src/nlp_citation/        Budgeted NLP collection, graph exports and release tooling
├── src/integration/         K-Means × Apriori evaluation
├── notebooks/               Shared data notebooks
├── team/                    One workspace per member
├── results/                 Dataset diagnostics and integrated/ experiment outputs
├── docs/                    Dataset and protocol documentation
└── tests/                   Automated tests
```

| Document | Contents |
|---|---|
| [docs/data_collection.md](docs/data_collection.md) | AI definition, sampling design, validation, reproducibility and API budget |
| [docs/data_dictionary.md](docs/data_dictionary.md) | Every dataset and column |
| [docs/ai_definition_review.md](docs/ai_definition_review.md) | Topic-by-topic review and recommended changes |
| [docs/dataset_suitability.md](docs/dataset_suitability.md) | Comparison of the datasets, and readiness for each method |
| [docs/citation_feasibility.md](docs/citation_feasibility.md) | Citation graph test and estimates |
| [docs/publishing_dataset_release.md](docs/publishing_dataset_release.md) | How maintainers publish the dataset archive |
| [docs/experiment_protocol.md](docs/experiment_protocol.md) | Original evaluation protocol |
| [NLP citation census and PageRank handoff](docs/nlp_citation/README.md) | Scope, API preflight, schemas, budget, and exact commands |
| [K-Means × Apriori integration](docs/integration/cluster_rules.md) | Methods, held-out results and limitations |
| [Original release integrity](docs/release_integrity_atlas-v1.0-20k.md) | Local and downloaded Release asset verification |

## Setup

Requires Python 3.11 or newer. Run all commands from the repository root.

```bash
python -m venv .venv
source .venv/Scripts/activate    # Windows Git Bash
# .venv\Scripts\Activate.ps1     # Windows PowerShell
# source .venv/bin/activate      # macOS or Linux
python -m pip install -r requirements.txt -r team/01_clustering/requirements.txt
```

The root requirements include SciPy for graph and rule analysis. The K-Means requirements add scikit-learn. Python 3.12.13 with NumPy 2.5.4, pandas 3.1.1, SciPy 1.18.1 and scikit-learn 1.9.1 was used for the Phase 3 run. The dependency ranges allow other compatible versions. Generated manifests record the versions used.

### OpenAlex API key

**You only need a key to collect data.** You can run preprocessing, validation and the tests without one.

```bash
cp .env.example .env
```

Replace the placeholder in `.env` with a key from your [OpenAlex settings](https://openalex.org/settings/api). `.env` is ignored by Git, and must never be committed or shared. In a cloud environment, set `OPENALEX_API_KEY` as an environment secret instead.

## Getting the dataset

Git holds the code, documentation, the 700-paper pilot and the dataset manifests. **The main dataset (`atlas-v1.0-20k`, 20,006 papers) is distributed as a GitHub Release asset**, because its CSVs total 99 MB.

1. Download `atlas-v1.0-20k.zip` and `atlas-v1.0-20k.zip.sha256` from the [data-v1.0-20k release](https://github.com/AsadUlm/AI-Research-Atlas/releases/tag/data-v1.0-20k) using repository access.
2. Check the download, from the folder that holds both files:

   ```bash
   sha256sum -c atlas-v1.0-20k.zip.sha256          # Linux, macOS, Git Bash
   # PowerShell: (Get-FileHash atlas-v1.0-20k.zip).Hash  -- compare with the .sha256 file
   ```

3. Install it into your clone, from the repository root:

   ```bash
   python -m src.shared.dataset_archive install path/to/atlas-v1.0-20k.zip
   ```

   The installer verifies the archive payload hashes before installing the files. Use the separate dataset verifier below to check the installed manifest.

4. Confirm at any time:

   ```bash
   python -m src.shared.dataset_comparison --verify
   ```

**Do not collect the data again.** OpenAlex's index changes, so a new collection returns different papers and your results would not match your teammates'. Everyone uses the same archive.

The archive holds the four main CSVs, a 5,005-paper subset in `data/processed/sample_5k/` for faster runs, two small citation test graphs, the population tables in `results/tables/`, and the data dictionary. It does not hold the raw API records (108 MB), which are only needed to rebuild the CSVs. Column definitions are in [docs/data_dictionary.md](docs/data_dictionary.md).

```python
import pandas as pd

papers = pd.read_csv("data/processed/papers.csv", keep_default_na=False)
```

Always use `keep_default_na=False`. Equal yearly sample sizes cannot show growth: use `results/tables/population_by_*.csv` for that, and `sampling_weight` for estimates across years.

Maintainers: [docs/publishing_dataset_release.md](docs/publishing_dataset_release.md).

### NLP citation dataset (for PageRank)

PageRank uses a separate dataset, **`atlas-nlp-citation-v1.0`**. It leaves `atlas-v1.0-20k` unchanged, and K-Means and Apriori do not need it.

1. Download `atlas-nlp-citation-v1.0.zip` (758 MB) and `atlas-nlp-citation-v1.0.zip.sha256` from the [data-nlp-citation-v1.0 release](https://github.com/AsadUlm/AI-Research-Atlas/releases/tag/data-nlp-citation-v1.0) into `dist/`.
2. Install and verify it, from the repository root:

   ```bash
   python -m src.nlp_citation.release install dist/atlas-nlp-citation-v1.0.zip
   python -m src.nlp_citation.dataset verify
   ```

The installer checks the ZIP and every file hash, then writes `data/processed/atlas-nlp-citation-v1.0/` (about 1.7 GB). Schema: [docs/nlp_citation/data_dictionary.md](docs/nlp_citation/data_dictionary.md).

## Run the components

Run from the repository root after installing the shared dataset (and, for PageRank, the NLP citation dataset). The integration reads the saved K-Means and Apriori outputs. The reproduction commands for those two owners regenerate their research outputs at their configured destinations.

```bash
python team/01_clustering/run_pipeline.py --mode full
python team/02_association_rules/src/apriori_pipeline.py --dataset main --label-source topics
python team/03_pagerank/src/pagerank_pipeline.py --graph custom --name nlp_census_2023 --nodes data/processed/atlas-nlp-citation-v1.0/historical_nodes.csv --edges data/processed/atlas-nlp-citation-v1.0/historical_edges.csv --awards team/03_pagerank/relevance/relevance_awards.csv
python -m src.integration.cluster_rules
python -m pytest -q
```

| Component | Results and guide |
|---|---|
| K-Means | [Member 1 results and run options](team/01_clustering/README.md) |
| Apriori | [Member 2 results and run options](team/02_association_rules/HOW_TO_RUN.md) |
| PageRank | [Member 3 results](team/03_pagerank/README.md) and [run options](team/03_pagerank/HOW_TO_RUN.md) |
| Integration | [Tables, diagnostics and figures](results/integrated/) |
| NLP citation dataset | [Release, schema and PageRank handoff](docs/nlp_citation/README.md) |

Use `python -m src.nlp_citation.collect dry-run` to view the planned separate NLP query without network calls. The collection and release guide documents the full census and local pilot commands.

## GitHub workflow

Work on the owning development branch and review changes through pull requests. Keep raw API caches, large derived datasets and secrets in ignored locations. Review each new version before publishing its versioned assets manually. Use the release companion to check the ZIP bytes and the internal manifest to verify dataset files before analysis.

## Reproducibility

- **The stored raw files are the reference.** Processed files rebuild from them byte for byte, and `dataset_manifest.json` records their hashes.
- **A seed alone does not reproduce a dataset.** Redrawing the pilot with its seed about four hours later returned only 87–92 of each year's 100 papers, because the OpenAlex index had changed.
- The metadata files record every filter, seed, draw, timestamp and API cost.
- Git tracks the pilot, the metadata and the manifests. The main dataset is too large for Git. See `docs/data_collection.md`.

## Known data limitations

- **Sample counts cannot show growth.** Each year has 2,858 papers by design. Use the population tables, or `sampling_weight` for estimates across years.
- **The AI definition is a team decision.** It leaves out applied AI, such as AI in healthcare, and matches on the primary topic only. Its reach falls over time for most areas.
- **Metadata is current, not historical.** Topics, keywords and `cited_by_count` reflect the collection date.
- **Text is missing unevenly.** 25% of papers have no usable abstract, and book chapters are affected most.
- **The sample's citation graph is too sparse for PageRank,** which is expected from random sampling. PageRank therefore uses the separate NLP citation census, so its results cover NLP only.
- **The shared Apriori transactions contain three unique topics each.** Related OpenAlex categories may explain some high-confidence rules.
- **Citation timing is approximated using publication dates.** The scoped graph omits external works and misses older or unindexed references.

## Data source

Data comes from [OpenAlex](https://openalex.org), an open index of scholarly works, used through its [API](https://help.openalex.org/api/). OpenAlex states that its data is released under CC0. Please confirm the current terms and citation guidance before publishing the report.

## AI assistance disclosure

Generative AI (Claude Code and Codex) assisted this project’s data infrastructure. All generated content requires human verification by the team, who remain responsible for the work.

| Files | AI assistance |
|---|---|
| `src/shared/*.py` | Code drafted by AI |
| `tests/` | Tests drafted by AI |
| `notebooks/` | Notebooks drafted by AI, then executed |
| `docs/`, this README and `team/*/README.md` | Documentation drafted by AI |
| `requirements.txt`, `.env.example`, `.gitignore` additions | Drafted by AI |
| AI topic allow-list in `src/shared/ai_definition.py` | Selected by AI, **requires team review** |
| `team/03_pagerank/src/`, `team/03_pagerank/tests/` | Code and tests drafted by AI (Claude Code), reviewed and run by Member 3 |
| `team/03_pagerank/evaluation_protocol.md`, `relevance_criteria.md`, `relevance/` | Drafted by AI; award list compiled from the web sources listed per row; reviewed by Member 3 before any ranking was run |
| `team/03_pagerank/results/` | Produced by running the code above on `atlas-nlp-citation-v1.0` |

Datasets came from the OpenAlex API and were not generated by AI. Figures and tables were produced by the code from that data. Test fixtures are synthetic and are labelled as such.
