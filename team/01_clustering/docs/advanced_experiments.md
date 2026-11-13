# Advanced Experiments (Phase 2.1)

*Post-hoc sensitivity analyses around the frozen K = 20 baseline. They were run **after** the baseline was selected and after its held-out results were seen. They do not change the baseline and must not be described as part of the original model selection. All files are in `results/advanced_experiments/`. Reproduce with `python team/01_clustering/run_advanced.py`.*

## 1. Design

| Item | Setting |
|---|---|
| Validation protocol | Fit on 2019–2022, score on 2023 (same as the baseline grid) |
| Seeds | 42, 123, 2026 (three seeds, so three seed pairs per configuration) |
| K sensitivity | K = 15, 20, 25, TF-IDF |
| LSA | TF-IDF → TruncatedSVD (100 or 200 components, seed 0) → L2 normalisation → K-Means, K = 20 |
| Common yardstick | Cosine silhouette of every partition measured **in the TF-IDF space** on the same 2,000 validation papers, so K and LSA variants are comparable |
| Evaluation-sample variability | 20 fixed subsamples of 1,000 validation papers |
| Topic agreement | NMI and AMI (chance-corrected) against OpenAlex primary topics |
| Assignment models | Fitted on 2019–2023, assign all years: K = 15 and 25 (seed 42), K = 20 (seeds 123, 2026), LSA-100, LSA-200, and a refit without the 51 flagged documents |
| Cost | 29 K-Means fits, 203 s; analysis 11 s. The 844 s selection grid was not repeated |

SVD is fitted only on the fitting period's TF-IDF matrix (2019–2022 for validation, 2019–2023 for assignment models). TruncatedSVD is an auxiliary feature transformation tested here; K-Means remains the project's algorithm.

## 2. Results on the validation year

`k_sensitivity.csv`, `representation_comparison.csv`, `validation_runs.csv`, Figure B. Means over three seeds.

| Configuration | Silhouette, TF-IDF space (range over seeds) | Shuffled labels | Seed ARI (min) | Topic NMI | Topic AMI | Smallest / largest training cluster | Clusters < 1% | K-Means fit only |
|---|---|---:|---|---:|---:|---|---:|---:|
| TF-IDF, K = 15 | 0.0143 (0.0138–0.0145) | −0.0055 | 0.47 (0.42) | 0.474 | 0.439 | 2.9% / 19.3% | 0 | 6.2 s |
| **TF-IDF, K = 20 (baseline)** | **0.0160 (0.0155–0.0163)** | −0.0070 | **0.53 (0.49)** | **0.515** | **0.473** | 1.6% / 11.9% | 0 | 7.6 s |
| TF-IDF, K = 25 | 0.0171 (0.0161–0.0182) | −0.0090 | 0.54 (0.52) | 0.541 | 0.493 | 1.1% / 10.4% | 1 | 9.7 s |
| LSA-100, K = 20 | 0.0174 (0.0171–0.0177) | −0.0067 | 0.67 (0.61) | 0.533 | 0.493 | 2.3% / 9.9% | 0 | 0.6 s |
| LSA-200, K = 20 | 0.0173 (0.0168–0.0176) | −0.0070 | 0.72 (0.63) | 0.531 | 0.490 | 1.9% / 11.9% | 0 | 1.9 s |

Notes for reading the table:

- The SD of the silhouette across the 20 evaluation subsamples is about 0.0009 for every configuration. Differences below roughly 0.001 are within evaluation noise.
- Each seed ARI is a mean of only three pairs (SD 0.02–0.12). The 5-seed baseline value is 0.534.
- Shuffled-label AMI is 0.00 for every configuration; shuffled NMI rises with K (0.065, 0.081, 0.094).
- The LSA silhouettes in their own 100- or 200-dimensional spaces are 0.155 and 0.111. These are **not** comparable with TF-IDF values and are not evidence of quality. Inertia is likewise not comparable across feature spaces.
- SVD keeps 12.3% (100 components) and 18.4% (200) of the TF-IDF variance.
- The "K-Means fit only" column excludes TF-IDF and SVD. Total pipeline times are in §2.2.

### 2.1 Why the largest cluster is 11.9% here but 17.9% in the final model

These are two different fitted models measured on different papers. Both numbers are correct.

| Number | Model fitted on | Seed(s) | Measured on | Source |
|---|---|---|---|---|
| 11.9% | 2019–2022 (8,327 training papers) | mean of seeds 42, 123, 2026 (13.2%, 10.8%, 11.8%) | the same training papers | `validation_runs.csv`, `model_comparison.csv` |
| 17.9% | 2019–2023 (10,535 development papers), final model `aceaae32ac14` | 42 | all 14,990 papers (18.6% of development papers) | `cluster_summary.csv` |

The difference is not caused by the extra year alone. Among models fitted on 2019–2023 with K = 20, the largest cluster holds 18.6% of development papers with seed 42, 17.9% with seed 2026 and only 9.6% with seed 123 (`alt_model_assignments.csv`). Among the five models fitted on 2019–2022, it ranges from 10.8% to 13.7%. The size of the generic catch-all cluster is therefore itself unstable across fits, and the final model happens to be at the high end. This is consistent with the moderate seed stability and is one more reason not to read C0 as a research area.

### 2.2 Runtime: model fit versus total pipeline

`runtime_breakdown.csv` (`--stage timing`): fit on the 8,327 training papers, transform the 2,208 validation papers, K = 20, seed 42, `n_init` = 10, three repeats, 16 CPU threads. Means in seconds (range over repeats within ±0.3 s).

| Step | TF-IDF baseline | LSA-100 | LSA-200 |
|---|---:|---:|---:|
| TF-IDF fit and transform (shared by all three) | 4.6 | 4.6 | 4.6 |
| TruncatedSVD fit | – | 2.4 | 4.2 |
| SVD projection + L2 normalisation | – | 0.1 | 0.3 |
| **K-Means fit (model fit only)** | **9.3** | **0.8** | **1.5** |
| **Total pipeline** | **13.9** | **7.9** | **10.6** |

The K-Means fit alone is about 6–12 times faster on LSA features, but the total pipeline is only about 1.3–1.8 times faster, because TF-IDF extraction and the SVD fit dominate. The K-Means times in the table of §2 (7.6 s, 0.6 s, 1.9 s) are means over three seeds from the main run and cover the K-Means fit only. An earlier summary quoted "2.2 s and 5.0 s against 7.6 s": those figures were SVD fit plus K-Means fit, without TF-IDF extraction or projection. Evaluation time (silhouette, ARI) is not included in any of these figures.

## 3. Experiment 1: is K = 20 defensible?

**Three kinds of statement must be kept apart.**

1. *Pre-defined constraint:* K ≤ 20 so that every cluster can be reviewed. K = 25 and 30 were diagnostic only.
2. *Model selection result:* K = 20 by the pre-specified rule (best admissible silhouette).
3. *Post-hoc sensitivity (this section):* what K = 15 and K = 25 would have looked like.

**Findings.**

- **K = 15 is worse on every measure**: lower silhouette (by about two evaluation SDs), lower AMI (0.44 against 0.47), and a larger catch-all cluster (19.3%).
- **K = 25 is slightly better numerically, within noise on silhouette**: +0.0011 silhouette (about one evaluation SD; the seed ranges overlap), +0.02 AMI, the same seed ARI. One training cluster and three held-out clusters fall below 1% of papers.
- **Does K = 25 improve interpretability?** Partly (`cluster_flow.csv`, `alt_model_top_terms.csv`):
  - The catch-all C0 splits into three recognisable groups: applied ML and classification (28% of C0), optimisation and statistical learning (23%), and knowledge, logic and information systems (30%). The largest generic group that remains holds 8.0% of papers.
  - Language & speech (C1) stays coherent and separates into NLP and language models (65%), speech recognition (15%) and machine translation (9%).
  - AI & society: ethics, AI overviews (C10) is almost unchanged (90% of its papers stay together; Jaccard 0.88).
  - Face & activity recognition, mixed (C5) separates into face recognition and activity recognition.
  - But the two method-defined clusters do not improve: C4 (neural networks) and C8 (CNNs) merge into one "neural networks / CNN" cluster, and adversarial attacks merge with GANs.
- **Conclusion.** K = 20 is a defensible practical resolution. It is not a natural optimum: quality measures keep improving slowly to K = 25, where part of the gain is real (C0 splits) and part is fragmentation. Because K = 25 was outside the pre-defined range and was examined after held-out results were known, it is reported as sensitivity evidence, and the baseline stays at K = 20.

## 4. Experiment 2: LSA representation

- **On development-period evidence, LSA + K-Means is moderately better than the baseline**: higher seed stability (ARI 0.67–0.72 against 0.53), higher silhouette in the common TF-IDF space (+0.0014, about 1.5 evaluation SDs), higher AMI (+0.02), no near-empty clusters, and a shorter total pipeline (7.9 s and 10.6 s, against 13.9 s; §2.2).
- **Held-out behaviour (configurations fixed first)** (`development_models.csv`): LSA-100 and LSA-200 fitted on 2019–2023 give held-out AMI 0.485 and 0.486 (baseline 0.459) and held-out TF-IDF-space silhouette 0.018 (baseline 0.015).
- **The clusters are largely the same themes.** ARI between the LSA partitions and the baseline over all papers is 0.48 and 0.53, the same level as two TF-IDF seeds (0.42 and 0.52). Thirteen baseline clusters have an LSA-100 counterpart with Jaccard ≥ 0.4. LSA does not create separate GAN, domain-adaptation or anomaly-detection clusters, and it still has broad "machine learning" groups, split differently.
- **Interpretation of LSA clusters** uses the mean TF-IDF vector of each cluster's member papers (`alt_model_top_terms.csv`). This describes the members exactly. It is not the cluster centroid mapped back from the reduced space, which would only be an approximation.
- **Caveats.** Three seeds only, so the stability gain rests on three pairs per configuration. One SVD seed. LSA dimensions are harder to explain than TF-IDF terms.
- **Recommendation.** Keep TF-IDF K = 20 as the published baseline. Report LSA-100 as a candidate for future adoption with this evidence. It was not adopted because it was evaluated after the baseline's held-out results were known.

## 5. Experiment 3: trend robustness and uncertainty

### 5.1 Denominators (`trend_denominators.csv`)

| Year | Sampled | Clustered | No usable text | C1 | C10 | C5 | C14 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 2019 | 2,858 | 1,974 | 30.9% | 210 | 51 | 138 | 67 |
| 2025 | 2,858 | 2,187 | 23.5% | 404 | 239 | 58 | 25 |

Every percentage below is a share of **that year's clustered papers**. As a share of **all sampled papers** (counting papers without text as non-members), the same clusters move from 7.3% to 14.1% (C1), 1.8% to 8.4% (C10), 4.8% to 2.0% (C5) and 2.3% to 0.9% (C14). The directions do not depend on which denominator is used.

### 5.2 Uncertainty with the model held fixed (`trend_uncertainty.csv`, `trend_change_uncertainty.csv`, Figure A)

Stratified-by-year document bootstrap, 1,000 repetitions, seed 20261111, on the stored assignments.

| Cluster | 2019 | 2025 | Change (pp) | 95% bootstrap interval |
|---|---:|---:|---:|---|
| C1 Language & speech processing, LMs | 10.6% | 18.5% | +7.8 | +5.7 to +9.8 |
| C10 AI & society: ethics, AI overviews | 2.6% | 10.9% | +8.3 | +6.9 to +9.8 |
| C5 Face & activity recognition, mixed | 7.0% | 2.7% | −4.3 | −5.6 to −3.1 |
| C14 Clustering algorithms & data mining | 3.4% | 1.1% | −2.3 | −3.1 to −1.4 |

These intervals show how much the shares would vary if the same kind of sample were redrawn, **with the model fixed**. They are not population confidence intervals: the corpus is a sample of OpenAlex works matching one AI definition, 21–31% of each year has no usable abstract, and model uncertainty is excluded.

**Multiple comparisons.** No cluster trend was pre-specified; the four clusters above were chosen after seeing the results. A two-proportion z-test of held-out against development share was computed for all 20 clusters and adjusted with Benjamini–Hochberg. Thirteen of 20 adjusted p-values are below 0.05. All four focus clusters are below 0.001. Effect sizes matter more: only C1 and C10 change by more than 5 pp.

### 5.3 Sensitivity to modelling choices (`trend_robustness.csv`)

Each baseline cluster was matched to the alternative model's cluster (or union of clusters) with the highest Jaccard overlap of members. Jaccard ≥ 0.5 is treated as a reliable match, 0.3–0.5 as partial, below 0.3 as inconclusive. Cluster numbers were never compared.

| Baseline cluster | Reliable matches (of 7 alternative models) | Change 2019 → 2025 in the matched cluster (pp) | Verdict |
|---|---|---|---|
| C10 AI & society: ethics, AI overviews | 7 (Jaccard 0.86–0.92) | +7.6 to +8.7 (baseline +8.3) | **Robust** |
| C1 Language & speech processing, LMs | 7 (0.73–0.80, using unions when it splits) | +5.1 to +8.6 (baseline +7.8) | **Robust in direction; size varies by about ±2 pp** |
| C14 Clustering algorithms & data mining | 6 (0.87–0.93); inconclusive at K = 15 | −1.9 to −2.3 (baseline −2.3) | **Robust for K ≥ 20** |
| C5 Face & activity recognition, mixed | 0; partial in 6 (0.37–0.40); inconclusive at K = 15 | −1.9 to −2.3 (baseline −4.3) | **Model-sensitive**: direction holds, size roughly halves |

The seven alternatives are K = 15, K = 25, two other seeds, LSA-100, LSA-200 and the refit without flagged documents.

### 5.4 Missing text and publication type (`eligibility_by_year_and_type.csv`, `focus_trends_by_publication_type.csv`, `trend_type_standardized.csv`)

- The earlier claim is confirmed from saved tables: C10 rises within articles (4.6% → 13.6%), conference papers (2.0% → 4.2%), preprints (2.5% → 5.5%) and book chapters (19.5% → 37.3%) between the development and held-out periods. C1 rises within all four. (Reviews have only 59 papers and are not interpretable.)
- Standardising each year to the overall publication-type mix changes the 2019 and 2025 shares of the four clusters by at most 0.6 pp.
- **Remaining bias.** The share of papers with usable text changed within types: articles 62% → 76%, book chapters 38% → 64%, preprints 90% → 82% (2019 → 2025). If the newly covered articles and chapters differ in topic from those covered earlier, cluster shares would shift without any change in research. C10 is the most exposed, because it has the highest book-chapter share. The all-sampled denominator in §5.1 bounds this partly, but the bias cannot be ruled out with these data.

## 6. Experiment 4: cluster interpretation

See `cluster_label_review.md` (`cluster_interpretation_review.csv`, `cluster_review_papers.csv`).

**New terminology** (`new_terminology.csv`). In 2024–2025, 13.4% of clustered papers mention LLMs (0.8% in 2019–2023). The frozen model has no place for them as a group: 66% go to C1, 9% to the catch-all C0 and 7% to C10. Their mean similarity to their centroid is lower than for other held-out papers (0.189 against 0.215). Papers mentioning diffusion are scattered (C15 26%, C2 25%, C1 14%). The historical model therefore describes 2024–2025 papers by their older neighbours, not by their own vocabulary.

## 7. Historical-model drift audit

`temporal_drift_audit.csv`, Figure C. All comparisons use exactly the same 4,455 papers from 2024–2025, the frozen 2019–2023 TF-IDF vocabulary and K = 20.

| Comparison model fitted on | ARI with the frozen model | AMI |
|---|---|---|
| All 2019–2023 papers, another seed (2 models) | 0.49, 0.59 | 0.65, 0.70 |
| Random 4,455-paper subsample of 2019–2023 (3 models) | 0.46, 0.49, 0.54 (mean 0.50) | 0.62–0.67 |
| The 2024–2025 papers themselves (3 seeds) | 0.28, 0.32, 0.32 (mean 0.31) | 0.51–0.54 |

For reference, held-out refits agree with each other at ARI 0.45–0.48, and development subsamples agree with each other at 0.45–0.50.

**How the earlier comparison was done.** Same documents: yes. Same feature space: yes (the refit used the frozen vocabulary, not a new vectorizer). Distinguished from seed stability: only partly, because the 0.55 reference came from models fitted on more than twice as many papers.

**What the control shows.** Fitting on a different, equally small sample *from the same period* costs little (0.50 against 0.54). Fitting on the later period costs much more (0.31). The gap of about 0.19 is therefore associated with the period, not with sample size or seed.

**What this can and cannot establish.** It shows that, in this feature space and at K = 20, K-Means finds a consistently different partition in 2024–2025 papers than in 2019–2023 papers. It does not show what changed in research, and it cannot separate changes in research from changes in OpenAlex coverage, missing-abstract rates or vocabulary alone. The out-of-vocabulary terms of 2024–2025 are invisible in this feature space, so the difference is, if anything, understated. It is a retrospective diagnostic on a sample, not a forecast, and it was not used to tune anything.

## 8. Verification

| Check | Result |
|---|---|
| New unit tests (`tests/test_robustness.py`) | 7 passed |
| Workspace tests | see final report |
| Baseline artifacts | Unchanged by the experiments. On 2026-11-12 four label texts were corrected, which rewrote `cluster_summary.csv` and Figures 4–7 (labels only). `paper_clusters.csv`, `cluster_yearly_distribution.csv`, `cluster_share_change.csv`, `model_comparison.csv` and `heldout_evaluation.json` are SHA-256 identical before and after |
| Baseline reproduction | 9 validation runs: maximum absolute difference 0.0; final assignments identical |
| Experiment ledger | `experiment_manifest.json` (14 fit entries, all completed, plus the timing stage) |

## 9. Output files

| File | Content |
|---|---|
| `validation_runs.csv` | One row per fit (5 configurations × 3 seeds) |
| `k_sensitivity.csv`, `representation_comparison.csv` | Means per configuration |
| `development_models.csv` | Held-out metrics of the 8 assignment models |
| `alt_model_assignments.csv` | Cluster of every paper under each alternative model |
| `cluster_correspondence.csv`, `cluster_flow.csv`, `alt_model_top_terms.csv` | How baseline clusters map to other models |
| `trend_denominators.csv`, `trend_uncertainty.csv`, `trend_change_uncertainty.csv`, `trend_robustness.csv` | Trend analysis |
| `eligibility_by_year_and_type.csv`, `focus_trends_by_publication_type.csv`, `trend_type_standardized.csv` | Missingness and publication type |
| `cluster_interpretation_review.csv`, `cluster_review_papers.csv`, `new_terminology.csv` | Interpretation audit |
| `temporal_drift_audit.csv` | Drift audit |
| `runtime_breakdown.csv` | Time per pipeline step (TF-IDF, SVD, projection, K-Means) |
| `experiment_manifest.json` | Settings, ledger, reproduction check, environment |
| `figures/figA…`, `figB…`, `figC…` | Three figures |
