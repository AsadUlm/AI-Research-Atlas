# Team Member 1: K-Means Clustering of AI Research

**Branch:** `labilade` · **Dataset:** `atlas-v1.0-20k` · **Status:** implemented, tested and run on the full dataset (see [Results](#results))

## 1. Objective

Group AI publications (2019–2025, OpenAlex) into research areas by textual similarity with K-Means, and study:

| | Question |
|---|---|
| RQ1 | Can papers be grouped into coherent research areas from title and abstract text? |
| RQ2 | How do K, the text representation and initialisation affect quality, stability and interpretability? |
| RQ3 | How does the distribution of the discovered clusters change from 2019 to 2025? |
| RQ4 | Do clusters learned from 2019–2023 give a meaningful, stable grouping of 2024–2025 papers? |

Clusters are groupings of similar texts, not established disciplines, and trends are descriptive, not forecasts.

## 2. Inputs (read-only)

| File | Use |
|---|---|
| `data/processed/clustering_documents.csv` | 14,990 papers with a usable title and abstract: the only model input |
| `data/processed/papers.csv` | Interpretation metadata (primary topic, publication type, eligibility, `sampling_weight`). Never a model input |
| `data/processed/dataset_manifest.json` | Version and SHA-256 hashes, checked at the start of every run |
| `results/tables/population_by_year.csv` | OpenAlex population counts, quoted for growth context only |

Nothing in `data/`, `src/shared/` or other team workspaces is modified. `src/shared/preprocessing.english_word_share` is imported read-only.

## 3. Environment and setup

Python 3.11+ (tested on 3.12.13). From the repository root:

```bash
python -m venv .venv
source .venv/Scripts/activate        # Git Bash;  .venv\Scripts\Activate.ps1 in PowerShell;  source .venv/bin/activate on macOS/Linux
python -m pip install -r requirements.txt -r team/01_clustering/requirements.txt
python -m src.shared.dataset_comparison --verify     # must print "All dataset files match the manifest."
```

`team/01_clustering/requirements.txt` adds **scikit-learn** and declares **SciPy**. The root requirements also install SciPy for Phase 3 graph and integration analyses. If the dataset is missing, install the release first: `python -m src.shared.dataset_archive install path/to/atlas-v1.0-20k.zip` (see the root README).

## 4. Commands

```bash
# Tests (synthetic data only)
python -m pytest team/01_clustering/tests -q

# Quick development run: 5k sample, K = 5 and 8, 2 seeds -> results/quick/ (git-ignored, NOT final results)
python team/01_clustering/run_pipeline.py --mode quick

# Full experiment on atlas-v1.0-20k -> results/
python team/01_clustering/run_pipeline.py --mode full

# Re-run one stage only: inspect | experiments | final | figures
python team/01_clustering/run_pipeline.py --mode full --stage figures

# Notebooks (run after the full pipeline)
cd team/01_clustering/notebooks
python -m nbconvert --to notebook --execute --inplace 01_clustering_exploration.ipynb
python -m nbconvert --to notebook --execute --inplace 02_clustering_results.ipynb
```

The `final` stage refuses to run if any selection setting changed since `experiments` was run. `figures` only reads tables, so changing a plot never refits a model.

## 5. Directory structure

```text
team/01_clustering/
├── run_pipeline.py              CLI entry point
├── requirements.txt             scikit-learn, scipy (workspace-specific)
├── config/
│   ├── default.json             All experiment settings (full mode + quick-mode overrides)
│   └── cluster_labels.json      Draft cluster names, tied to the model fingerprint (human review needed)
├── src/atlas_kmeans/
│   ├── data_loader.py           Load/validate inputs, manifest hashes, chronological split
│   ├── inspection.py            Data inspection and quality flags (no exclusions)
│   ├── text_preprocessing.py    Normalisation, token pattern, stop words
│   ├── feature_extraction.py    TF-IDF / raw-count vectorizers, sparse matrix statistics, OOV rate
│   ├── clustering.py            K-Means fitting, size-ordered relabelling, assignment, pickle-free model files
│   ├── evaluation.py            Silhouette, ARI, cluster sizes, baselines, topic NMI, JS divergence
│   ├── experiments.py           Selection grid, resample stability, selection rule, TF-IDF sensitivity
│   ├── interpretation.py        Top terms, representative papers, topic context, cluster summary
│   ├── trend_analysis.py        Yearly shares, Wilson intervals, change table, chi-square, permutation test
│   ├── visualization.py         Figures 1–8 from saved tables
│   ├── pipeline.py              Stage orchestration and run metadata
│   ├── config.py, paths.py      Configuration loading, repository-relative paths
├── tests/                       65 tests on synthetic data (kmeans_synthetic.py)
├── notebooks/                   01 exploration, 02 results
├── docs/                        methodology, experiments, results_and_discussion, limitations
└── results/                     tables/, figures/, reports/, models/ (full mode); quick/ (development runs)
```

The package is called `atlas_kmeans` (not bare `evaluation`/`pipeline` modules), and two test files are named `test_clustering_evaluation.py` and `test_clustering_pipeline.py`. This stops them clashing with Team Member 3's `evaluation.py`, `test_evaluation.py` and `test_pipeline.py` when every workspace's tests run in one `pytest` session.

## 6. Experiment design (summary)

- **Split:** fit 2019–2022, validate 2023 → refit the chosen configuration on 2019–2023 → assign 2024–2025 with the frozen model. The vocabulary and IDF weights never see later years.
- **Representations:** title + abstract TF-IDF (primary), title-only TF-IDF, title + abstract raw counts.
- **TF-IDF:** unigrams + bigrams, `min_df=3`, `max_df=0.90`, 20,000 features, sublinear TF, L2 norm; scikit-learn English stop words + 21 academic boilerplate words; LaTeX commands removed; tokens keep `gpt-4`, `covid-19`, `3d`.
- **K-Means:** scikit-learn `KMeans` (Lloyd), k-means++, `n_init=10`, `max_iter=300`, `tol=1e-4`; K ∈ {5, 8, 10, 12, 15, 20, 25, 30}; seeds 42, 123, 2026, 7, 99; final seed 42.
- **Evaluation:** cosine silhouette on a fixed 2,000-document sample, inertia, seed and resample ARI, cluster sizes, NMI with OpenAlex topics (context only), random and size-matched baselines.
- **Selection rule (pre-specified):** admissible K ≤ 20, median across seeds of the smallest training-cluster share ≥ 1%, mean pairwise validation seed ARI ≥ 0.5; the smallest admissible K within one SD of the best validation silhouette.

Details: [docs/methodology.md](docs/methodology.md), [docs/experiments.md](docs/experiments.md).

## Results

Full-mode run on `atlas-v1.0-20k` (details: [docs/results_and_discussion.md](docs/results_and_discussion.md), `notebooks/02_clustering_results.ipynb`):

- **Selected:** title + abstract TF-IDF, **K = 20** (model `aceaae32ac14`, seed 42, 36 iterations). The model-selection grid gave a validation cosine silhouette of 0.0161 ± 0.0004 (size-matched random baseline −0.0047), seed ARI 0.53, resample ARI 0.51 and primary-topic NMI 0.52 (random baseline 0.08). In the final-model diagnostic, the mean seed ARI on development documents was 0.481 and on held-out documents was 0.549.
- **Caveats:** the silhouette keeps rising with K up to 25, so K = 20 is set by the pre-specified rule and the review limit, not by a clear peak. Stability is moderate. One generic cluster (C0, 17.9%) remains.
- **Representations:** title only is less stable and much less topical (NMI 0.19). Raw counts are more stable (ARI 0.73) but form a catch-all cluster and agree less with topics (NMI 0.26).
- **Trends (sample shares):** *AI & society: ethics and AI overviews* (C10) rises from 2.6% to 10.9% and *language & speech / LMs* (C1) from 10.6% to 18.5% between 2019 and 2025, within every publication type. Generic neural-network, CNN, face-recognition and clustering-algorithm papers decline. The overall effect is small (Cramér's V = 0.086).
- **Held-out 2024–2025:** mean cosine similarity to the frozen centroids was 0.2115 for development papers and 0.2116 for held-out papers. Annual out-of-vocabulary rates were 5.2–5.4% in 2019–2023, 6.6% in 2024 and 6.9% in 2025. A single held-out refit gave ARI 0.282 versus frozen assignments. The three-seed exploratory audit averaged ARI 0.306 for the held-out refits and 0.496 for size-matched development fits. The held-out refits were scored on their own training papers while development fits predicted those papers, so the gap mixes training period with evaluation exposure and seed design.

**Measured runtime** (16 CPUs, 32 GB RAM, Windows 11): inspection 6 s, selection grid 844 s, final stage 335–453 s, figures 6–8 s, quick mode about 31 s in total. Sparse matrices need about 10 MB; peak memory was not measured.

## Phase 2.1: audit and post-hoc experiments

A second-pass audit and a small set of sensitivity experiments were added without changing the K = 20 baseline (all baseline artifacts are byte-identical).

```bash
python team/01_clustering/run_advanced.py --mode quick      # smoke test on the 5k sample
python team/01_clustering/run_advanced.py                   # full: 29 fits (about 3.5 min) + analysis (about 11 s)
python team/01_clustering/run_advanced.py --stage analyze   # tables and figures only
python team/01_clustering/run_advanced.py --stage timing    # runtime breakdown per pipeline step
```

- Settings: `config/advanced.json`. Code: `src/atlas_kmeans/advanced.py`, `robustness.py`. Outputs: `results/advanced_experiments/`.
- Documents: [docs/scientific_audit.md](docs/scientific_audit.md), [docs/advanced_experiments.md](docs/advanced_experiments.md), [docs/cluster_label_review.md](docs/cluster_label_review.md), and **[docs/final_research_assessment.md](docs/final_research_assessment.md)** (the text to use in the report).
- Four label corrections (C5, C10, C15, C18) were applied on 2026-11-12 after reading abstracts; the originals are kept in `config/cluster_labels.json` under `previous_labels`. The other entries in `config/cluster_labels_proposed.json` are not applied.
- Main outcomes: no invalid result found; K = 20 is a practical resolution, not an optimum; LSA features are more stable (candidate for future work); the *AI & society* (C10) and *language & speech* (C1) trends are robust, the *face & activity recognition* (C5) trend is model-sensitive; the drift diagnostic differs under a size-matched comparison with asymmetric evaluation exposure.

## 7. Output files (full mode)

**Integration tables** (`results/tables/`), keyed by the original OpenAlex `paper_id`:

| File | One row per | Key columns |
|---|---|---|
| `paper_clusters.csv` | Clustered paper (14,990) | `paper_id`, `year`, `cluster_id`, `dataset_split` (development / held_out), `distance_to_centroid` (Euclidean, TF-IDF space), `cosine_similarity_to_centroid`, `selection_role` (train / validation / held_out), `quality_flags` |
| `cluster_summary.csv` | Cluster | `cluster_id`, `paper_count`, `share_of_eligible`, `development_count`, `heldout_count`, `top_terms`, `term_label`, `top_primary_topics`, `representative_paper_ids`, `representative_titles`, `suggested_label`, `label_status` |
| `cluster_yearly_distribution.csv` | Year × cluster | `count`, `eligible_documents` (denominator), `sampled_papers`, `within_year_share`, `share_ci_low`, `share_ci_high`, `dataset_split` |
| `model_comparison.csv` | Selection run or baseline | `configuration`, `representation`, `method`, `k`, `seed`, `silhouette_val_cosine`, `silhouette_train_cosine`, `train_inertia`, `val_inertia_per_doc`, `nmi_val_primary_topic`, cluster-size columns, `n_iter`, `converged`, `fit_seconds`, `run_mode` |
| `stability_results.csv` | Pair of runs | `representation`, `k`, `stability_type` (seed / resample), `run_a`, `run_b`, `ari`, `evaluated_on`, `n_documents` |

**Supporting tables:** `k_selection_summary.csv`, `cluster_top_terms.csv`, `cluster_representative_papers.csv`, `cluster_topic_distribution.csv`, `cluster_publication_types.csv`, `cluster_share_change.csv`, `cluster_term_overlap_dev_vs_heldout.csv`, `yearly_distribution_divergence.csv`, `heldout_generalization_by_year.csv`, `eligibility_by_year.csv`, `sensitivity_tfidf.csv`, `document_quality_flags.csv`, `flagged_documents_for_review.csv`.

**Reports** (`results/reports/`): `run_metadata.json` (config, versions, git commit, hashes, timestamps, runtimes), `dataset_inspection.json`, `feature_report.json`, `feature_matrices.json`, `selection_decision.json`, `heldout_evaluation.json`, `trend_tests.json`, `sensitivity_exclusions.json`.

**Figures** (`results/figures/`): `fig1_eligible_documents_by_year`, `fig2_k_selection_silhouette_inertia`, `fig3_stability_ari`, `fig4_cluster_sizes`, `fig5_cluster_top_terms`, `fig6_cluster_share_by_year`, `fig7_share_change_dev_vs_heldout`, `fig8_heldout_generalization` (PNG, 200 dpi).

**Model** (`results/models/`): `model_card.json` (tracked) and `final_kmeans_model.npz` + `final_kmeans_model.json` (centroids, IDF, vocabulary; git-ignored, regenerated by the pipeline). The format is plain NumPy arrays and JSON, with no pickle, so loading cannot execute code:

```python
import sys; sys.path.insert(0, "team/01_clustering/src")
from pathlib import Path
from atlas_kmeans.clustering import load_model
model = load_model(Path("team/01_clustering/results/models"))
model.predict(["Title. Abstract text ..."])["labels"]
```

## 8. Connection to the rest of the Atlas

`paper_clusters.csv` uses the shared OpenAlex IDs, so it joins directly to `papers.csv`, to Apriori transactions (`paper_topics.csv`, by `paper_id`) and to any PageRank score table. Examples: describe frequent topic rules per cluster, or list the highest-PageRank papers inside each cluster. Integrated outputs belong in `results/integrated/` in a later, agreed phase.

## 9. Known limitations

Missing abstracts are not random (book chapters and early years are under-represented), equal yearly samples cannot show growth, TF-IDF ignores meaning, K-Means forces one cluster per paper, and cluster names are provisional interpretations. C5, C10, C15 and C18 have evidence-backed revisions from abstract review. The labels still await Team Member 1 sign-off. See [docs/limitations.md](docs/limitations.md).

## AI assistance disclosure

| Files | AI assistance |
|---|---|
| `src/atlas_kmeans/*.py`, `run_pipeline.py`, `config/default.json` | Code drafted by AI (Claude Code), directed and to be reviewed by Team Member 1 |
| `tests/` | Tests drafted by AI; all fixtures are synthetic |
| `notebooks/` | Drafted by AI, then executed |
| `docs/`, this README | Drafted by AI from the measured outputs |
| `config/cluster_labels.json` | Cluster names drafted by AI from the result tables; **require human review** |
| `results/` | Generated by running the code on the dataset |
