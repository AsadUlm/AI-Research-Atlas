# Team Member 1: Data Collection and K-Means Clustering

**Branch:** `feature/data-clustering`

## Responsibilities

- OpenAlex integration, data collection and shared preprocessing
- K-Means clustering and its evaluation
- Repository integration and coordination

**Algorithm status:** planned only. No clustering code exists yet.

## Input

`data/processed/clustering_documents.csv`, with 14,990 documents in the main dataset (`atlas-v1.0-20k`). Use `sample_5k/` for faster development runs.

```python
import pandas as pd

documents = pd.read_csv("data/processed/clustering_documents.csv", keep_default_na=False)
texts = documents["combined_text"]
```

These are the papers with a title and a usable abstract. To see what was left out and why, look at `abstract_status` in `papers.csv`. Column details are in `docs/data_dictionary.md`.

## Planned TF-IDF preprocessing

1. Lowercase and tokenize `combined_text`.
2. Remove stop words.
3. Set document-frequency limits. The main dataset has 23,757 terms that appear in at least 2 documents and at most half of them, and 12,803 in at least 5, before stop-word removal.
4. Normalize document vectors.

## Planned experiments

- K-Means across a wide range of K. The pilot range of 4 to 20 is a lower bound.
- Several seeded initializations per K
- Baselines and comparisons: random assignment, raw counts against TF-IDF, and title and abstract against title only

The main dataset can support research findings. Each year has about 2,000 usable documents, so clustering within one year or period is now possible.

## Evaluation

| Measure | Purpose |
|---|---|
| Silhouette Score | Compare settings across K |
| Cluster stability | Adjusted Rand Index across seeds and resamples |
| Interpretability | Top terms and sample papers, reviewed by a person |
| OpenAlex topic agreement | Context only, not ground truth |

## Expected outputs

Save to `results/` in this workspace.

**Tables:** `k_selection_metrics.csv`, `cluster_stability.csv`, `cluster_top_terms.csv`, `document_clusters.csv`

**Figures:** `silhouette_by_k.png`, `cluster_sizes.png`, `cluster_year_distribution.png`

## Connection to the shared pipeline

- Shared code lives in `src/shared/`. Experiment code goes in `src/` here, and notebooks in `notebooks/` here.
- Do not vectorize inside the shared pipeline.
- As repository coordinator, review changes to shared files, because they affect all three workspaces.

## Watch out for

- Book chapters are under-represented: 44.8% are eligible, against 89.4% of preprints.
- Each year contributes about equally, so pooled clusters over-represent early years. Use `sampling_weight` from `papers.csv` to estimate shares across years.
- Cluster sizes by year describe the sample and do not show research growth.
- A few long `ok` documents are not abstracts, such as a dataset changelog. Review documents over about 500 words.
- Some text has LaTeX. Tokens such as `mathcal` may need removing.
