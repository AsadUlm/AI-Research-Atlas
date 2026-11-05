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
| 1 | Data collection, preprocessing, K-Means, integration | `team/01_clustering/` | `feature/data-clustering` |
| 2 | Apriori and trend analysis | `team/02_association_rules/` | `feature/apriori` |
| 3 | Citation network and PageRank | `team/03_pagerank/` | `feature/pagerank` |

All members contribute to the report, analysis and presentation.

## Current status

**The data infrastructure is complete.** The main dataset is version `atlas-v1.0-20k`. No K-Means, Apriori or PageRank code exists yet.

| Item | Pilot | 5k | Main |
|---|---:|---:|---:|
| Papers | 700 | 5,005 | 20,006 |
| Papers per year | 100 | 715 | 2,858 |
| Usable for clustering | 525 | 3,725 | 14,990 |
| Missing abstracts | 23.0% | 23.5% | 23.0% |
| Missing keywords | 0.00% | 0.16% | 0.13% |
| Citation references | 16,863 | 117,365 | 471,104 |
| Internal citation edges | 1 | 161 | 2,628 |

The main dataset supports K-Means, topic-based Apriori and temporal analysis, and keyword Apriori at low support. It **cannot** support PageRank, which needs a separate citation-focused collection. See [docs/dataset_suitability.md](docs/dataset_suitability.md) and [docs/citation_feasibility.md](docs/citation_feasibility.md).

## Repository structure

```text
├── data/
│   ├── raw/                 Unmodified API records and collection metadata
│   └── processed/           Main dataset, plus pilot_700/, sample_5k/, citation_feasibility/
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
├── notebooks/               Shared data notebooks
├── team/                    One workspace per member
├── results/                 Main figures and tables, plus pilot_700/ and sample_5k/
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
| [docs/experiment_protocol.md](docs/experiment_protocol.md) | Planned evaluations |

## Setup

Requires Python 3.11 or newer. Run all commands from the repository root.

```bash
python -m venv .venv
source .venv/Scripts/activate    # Windows Git Bash
# .venv\Scripts\Activate.ps1     # Windows PowerShell
# source .venv/bin/activate      # macOS or Linux
pip install -r requirements.txt
```

### OpenAlex API key

**You only need a key to collect data.** You can run preprocessing, validation and the tests without one.

```bash
cp .env.example .env
```

Replace the placeholder in `.env` with a key from your [OpenAlex settings](https://openalex.org/settings/api). `.env` is ignored by Git, and must never be committed or shared. In a cloud environment, set `OPENALEX_API_KEY` as an environment secret instead.

## Getting the dataset

Git holds the code, documentation, the 700-paper pilot and the dataset manifests. **The main dataset (`atlas-v1.0-20k`, 20,006 papers) is distributed as a GitHub Release asset**, because its CSVs total 99 MB.

1. Download `atlas-v1.0-20k.zip` and `atlas-v1.0-20k.zip.sha256` from the repository's Releases page (tag `data-v1.0-20k`).
2. Check the download, from the folder that holds both files:

   ```bash
   sha256sum -c atlas-v1.0-20k.zip.sha256          # Linux, macOS, Git Bash
   # PowerShell: (Get-FileHash atlas-v1.0-20k.zip).Hash  -- compare with the .sha256 file
   ```

3. Install it into your clone, from the repository root:

   ```bash
   python -m src.shared.dataset_archive install path/to/atlas-v1.0-20k.zip
   ```

   This checks every file's hash before writing anything, then checks the result against `dataset_manifest.json`. Unzipping at the repository root also works.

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

## Running the pipeline

```bash
# 1. Check API access (free, needs a key)
python -m src.shared.openalex_client verify

# 2. Measure the AI definition and population counts (about 240 credits)
python -m src.shared.definition_review

# 3. Collect the expansion stages (about 240 credits; keeps existing data)
python -m src.shared.dataset_collection 5k
python -m src.shared.dataset_collection 20k

# 4. Build and validate the main dataset
python -m src.shared.preprocessing
python -m src.shared.data_validation

# 5. Compare versions, verify your files, rebuild the archive
python -m src.shared.dataset_comparison
python -m src.shared.dataset_comparison --verify
python -m src.shared.dataset_archive build

# 6. Run the tests
python -m pytest tests
```

Steps 1 to 3 need a key. **You should not need to run them:** collecting again returns different papers, so the team shares the stored raw files. Add `--dataset 5k` to the commands in step 4 to work on the smaller version.

The pilot in `data/processed/pilot_700/` is frozen, and the code refuses to rebuild it in place.

### Notebooks

Run these in order. Both are safe to re-run.

1. `notebooks/01_data_collection.ipynb`: verifies access and reviews the collection. It needs a key, but spends no credits.
2. `notebooks/02_data_preprocessing.ipynb`: rebuilds the main dataset, validates it and compares versions. It needs the raw files.

```bash
cd notebooks
python -m nbconvert --to notebook --execute --inplace 01_data_collection.ipynb
python -m nbconvert --to notebook --execute --inplace 02_data_preprocessing.ipynb
```

### Data validation

`python -m src.shared.data_validation` checks schemas, the definition, quotas and fit to OpenAlex population counts, and exits with an error if any gate fails. It writes tables to `results/tables/` and figures to `results/figures/`. The 5k dataset exits with an error because one gate narrowly failed. That result is kept on record, and the investigation is in `docs/data_collection.md`.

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
- **The sample's citation graph is too sparse for PageRank,** which is expected from random sampling.
- **Every paper has exactly 3 topics,** which limits topic co-occurrence analysis.

## Data source

Data comes from [OpenAlex](https://openalex.org), an open index of scholarly works, used through its [API](https://help.openalex.org/api/). OpenAlex states that its data is released under CC0. Please confirm the current terms and citation guidance before publishing the report.

## AI assistance disclosure

Generative AI (Claude Code) assisted this project's data infrastructure. All generated content requires human verification by the team, who remain responsible for the work.

| Files | AI assistance |
|---|---|
| `src/shared/*.py` | Code drafted by AI |
| `tests/` | Tests drafted by AI |
| `notebooks/` | Notebooks drafted by AI, then executed |
| `docs/`, this README and `team/*/README.md` | Documentation drafted by AI |
| `requirements.txt`, `.env.example`, `.gitignore` additions | Drafted by AI |
| AI topic allow-list in `src/shared/ai_definition.py` | Selected by AI, **requires team review** |

Datasets came from the OpenAlex API and were not generated by AI. Figures and tables were produced by the code from that data. Test fixtures are synthetic and are labelled as such.
