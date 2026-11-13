# Experiments: Protocol, Selection and Evaluation

*Report-ready text (Team Member 1, K-Means). Measured values are in `results_and_discussion.md`; every number there is traceable to a file in `team/01_clustering/results/`.*

## 1. Experimental protocol

All experiments use the frozen dataset `atlas-v1.0-20k` (14,990 clustering documents). The input files are verified against the dataset manifest's SHA-256 hashes at the start of every run. The protocol has four stages, each a pipeline stage (`--stage inspect|experiments|final|figures`):

1. **Inspection.** Schema, IDs, years, missing text, length distribution, language and quality flags. No model is trained.
2. **Selection** (training 2019–2022, validation 2023). Every combination of 3 representations × 8 values of K × 5 seeds is fitted on the training years and scored on the validation year, together with random baselines and resampling stability.
3. **Final model** (development 2019–2023, held-out 2024–2025). The selected configuration is refitted on 2019–2023 and frozen. Held-out papers are only assigned. Interpretation, trend analysis, held-out evaluation and sensitivity checks follow.
4. **Figures.** Drawn only from the saved tables, so changing a plot never refits a model.

The held-out years are not read by stage 2. The selection rule and its thresholds were written into `config/default.json` before the full grid was run. Before that, one profiling run on the training and validation years (K = 10, 20 and 30, one seed) was used to measure runtime. It showed silhouette values of about 0.01–0.02 that rose with K, which motivated a rule that does not simply take the highest silhouette. This is disclosed because it was seen before the rule was fixed.

## 2. Chronological split

| Subset | Years | Documents | Use |
|---|---|---:|---|
| Training | 2019–2022 | 8,327 | Fit vectorizer and K-Means for selection |
| Validation | 2023 | 2,208 | Score candidate configurations |
| Development | 2019–2023 | 10,535 | Fit the final vectorizer and model |
| Held-out | 2024–2025 | 4,455 | Assigned by the frozen model; evaluated, never tuned on |

The vocabulary and IDF weights of every model come only from the years it was fitted on. Automated tests check that a term which appears only in held-out documents never enters the vocabulary, and that the selection stage processes only training and validation documents.

## 3. Configurations compared

| Factor | Levels |
|---|---|
| Representation | Title + abstract TF-IDF (primary); title-only TF-IDF; title + abstract raw counts (L2-normalised, no IDF) |
| K | 5, 8, 10, 12, 15, 20, 25, 30 |
| Seed | 42, 123, 2026, 7, 99 (each run uses `n_init = 10` k-means++ restarts) |

Different K values and seeds are settings of the same algorithm, not different algorithms. K = 25 and K = 30 are included to show whether the measures peak inside the reviewable range. They are not admissible for selection (see §5).

## 4. Evaluation measures

| Measure | Definition | Purpose |
|---|---|---|
| Cosine silhouette | Mean of (b − a)/max(a, b) over a fixed sample of 2,000 validation documents (seed 20260101; the same documents for every configuration) | Separation of clusters in document-similarity terms. K-Means minimises Euclidean inertia; cosine silhouette is a separate, related view, because TF-IDF rows have unit length |
| Inertia per document | Mean squared Euclidean distance to the nearest centroid (training and validation) | The K-Means objective. It always falls as K grows, so it is never used alone to choose K |
| Seed stability | Adjusted Rand Index (ARI) between the validation partitions of every pair of the 5 seeds (10 pairs) | Sensitivity to initialisation. ARI compares partitions, so permuted cluster numbers do not matter |
| Resample stability | ARI between models fitted on 5 random 80% subsets of the training years (seed fixed), on the validation documents | Sensitivity to the sample of documents |
| Cluster sizes | Smallest and largest cluster share in training, number of clusters below 1% | Detects near-empty or dominant clusters |
| Topic NMI | Normalised mutual information between clusters and OpenAlex primary topics (validation) | External context only. Topics are not ground truth |

Silhouette is undefined when a sample contains fewer than two clusters (or every document is its own cluster). In that case the code records it as missing rather than failing.

### Baselines (sanity checks, not methods)

- **Uniform random labels:** each validation document gets a random cluster in 0…K−1.
- **Size-matched permutation:** the K-Means labels of seed 42 are shuffled across documents, which keeps cluster sizes but removes any link to the text.

Each baseline is repeated 5 times. Scoring near zero confirms that the K-Means silhouette and NMI reflect real structure rather than the number or size of clusters. Neither baseline is a clustering method, and the comparison of representations (title only, raw counts) acts as the controlled reference for the choice of text and weighting.

## 5. Model-selection rule (pre-specified)

**Representation.** Title + abstract TF-IDF is kept unless an alternative has a higher mean seed ARI **and** a higher mean topic NMI over K ≤ 20, **and** no larger share of empty document vectors. Silhouettes are not compared across representations, because each is measured in a different feature space.

**Number of clusters.** Within the chosen representation:

1. A value of K is *admissible* if K ≤ 20 (the team must be able to review and name every cluster), the median smallest training cluster holds at least 1% of documents, and the mean seed ARI on validation is at least 0.5.
2. Among admissible K, find the highest mean validation silhouette *s\** and its standard deviation across seeds *sd\**.
3. Select the **smallest** admissible K whose mean validation silhouette is at least *s\** − *sd\** (a one-standard-deviation parsimony rule, by analogy with the one-standard-error rule [1, 2]).
4. If no K is admissible, take the K ≤ 20 with the highest seed ARI, and report the fallback.

Interpretability is then checked by reading top terms and representative papers. That check can lead to a documented caveat, but it does not silently change the selected K.

## 6. Final-model evaluation (RQ4)

The frozen model is evaluated on the held-out years with measures that do not involve tuning:

- cosine silhouette on equal-sized samples of development and held-out documents;
- mean cosine similarity of papers to their assigned centroid, by year;
- the out-of-vocabulary rate of each year's words against the 2019–2023 vocabulary;
- seed stability of the whole procedure (five development-fitted models) on held-out documents;
- a **diagnostic** K-Means fitted on the held-out documents themselves (same K and seed, frozen feature space). The ARI between its partition and the frozen model's partition shows whether the earlier structure is still the structure a fresh model would find. It is never used for selection or assignment;
- top-term overlap (Jaccard index of the 20 highest mean-TF-IDF terms) between each cluster's development and held-out members.

## 7. Sensitivity analyses

- **TF-IDF settings** at the selected K on training and validation years: unigrams only; `min_df = 10`; no feature cap; no boilerplate stop words. Each variant is compared with the reference by the ARI between their validation partitions.
- **Flagged documents:** the final configuration is refitted on 2019–2023 without the 51 flagged documents, and its partition of all unflagged documents is compared with the final model's (ARI).

## 8. Computational environment

Measured on: Windows 11 Pro (10.0.26300), 16 logical CPUs, 32 GB RAM, Python 3.12.13, scikit-learn 1.9.1, NumPy 2.5.4, SciPy 1.18.1, pandas 3.1.1, matplotlib 3.11.2. Exact versions, the git commit and runtimes are recorded in `results/reports/run_metadata.json`. Measured runtimes are listed in `results_and_discussion.md`.

## References

[1] scikit-learn developers. "Balance model complexity and cross-validated score" (example in the official scikit-learn documentation, https://scikit-learn.org/stable/auto_examples/model_selection/plot_grid_search_refit_callable.html). It selects the simplest model within one standard deviation of the best score and cites [2]. Checked on 2026-11-12.

[2] Hastie, T., Tibshirani, R. and Friedman, J. (2009). *The Elements of Statistical Learning*, 2nd ed. Springer. doi:10.1007/978-0-387-84858-7. The book's record was confirmed in Crossref; the chapter "Model Assessment and Selection" is cited as given by [1], and the page itself was not consulted.
