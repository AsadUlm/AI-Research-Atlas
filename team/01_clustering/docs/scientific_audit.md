# Scientific Audit of the K-Means Baseline (Phase 2.1)

*Second-pass review of the K = 20 baseline (model `aceaae32ac14`). Scope: `team/01_clustering/` only. The audit was run by the same AI tool (Claude Code) that drafted the baseline, on the same machine and data. It re-derives numbers from code and artifacts, but it is **not** an independent replication by a different person, codebase or dataset. The team should treat it as a structured self-review.*

Severity: **Critical** = invalidates a result · **Major** = changes interpretation or reproducibility · **Minor** = documentation or code quality · **Verified** = checked, no issue.

## Summary

- **Critical: none.** No reported number was found to be wrong, and no leakage from 2024–2025 into model selection was found.
- **Major: 9.** All concern interpretation: how strongly results were worded, missing controls, and uncertainty that was understated. Three earlier statements are weakened, and the drift diagnostic has an additional comparison with remaining limitations.
- **Minor: 7.**
- The baseline model and its assignments were not changed. After the audit, four cluster label texts were corrected (2026-11-12), which rewrote the label column of `cluster_summary.csv` and the labels in Figures 4–7. Every model-derived table (`paper_clusters.csv`, yearly distribution, share change, model comparison, held-out evaluation) is byte-identical before and after.

## What each reported number refers to

Earlier summaries mixed evaluation sets. This table fixes the reference of every headline number.

| Reported value | Model fitted on | Evaluated on | Source |
|---|---|---|---|
| Silhouette 0.0161 ± 0.0004 | 2019–2022 (5 seeds) | 2,000 sampled papers of 2023; ± is SD over seeds | `k_selection_summary.csv` |
| Shuffled-label silhouette −0.0047 | same | same 2,000 papers | same |
| Seed ARI 0.53, resample ARI 0.51 | 2019–2022 | all 2,208 papers of 2023 | `stability_results.csv` |
| Topic NMI 0.52 (shuffled 0.08) | 2019–2022 | 2023 | `k_selection_summary.csv` |
| Topic NMI 0.48 | 2019–2023 (final model) | 2019–2023 and 2024–2025 separately | `heldout_evaluation.json` |
| Silhouette 0.0128 / 0.0146 | 2019–2023 (final model) | 2,000-paper samples of development / held-out | same |
| Largest / smallest cluster 17.9% / 1.3% | 2019–2023 (final model) | all 14,990 papers | `cluster_summary.csv` |
| 36 iterations | 2019–2023 (final model) | n/a | `model_card.json` |
| Yearly cluster shares | 2019–2023 (final model) | each year's clustered papers | `cluster_yearly_distribution.csv` |

## Verified

| # | Check | Evidence |
|---|---|---|
| V1 | Dataset version and hashes | `dataset_comparison --verify` passes; `run_metadata.json` hashes equal `dataset_manifest.json` |
| V2 | Counts | 20,006 sampled; 14,990 clustered; 8,327 / 2,208 / 4,455 train / validation / held-out |
| V3 | Paper IDs | `paper_clusters.csv` has 14,990 unique IDs, identical to `clustering_documents.csv` |
| V4 | TF-IDF boundaries | `experiments._vectorize` fits on training texts and only transforms validation; `stage_final` fits on development texts only. A test confirms a held-out-only term never enters the vocabulary |
| V5 | Held-out years not used for selection | `stage_experiments` receives only train and validation frames; the rule and thresholds are in `config/default.json` |
| V6 | Baseline numbers reproduce | Nine fresh fits (K = 15, 20, 25 × seeds 42, 123, 2026) match stored silhouette, NMI and inertia with maximum absolute difference 0.0. A fresh fit of the final model gives the stored assignment for every paper (ARI 1.0) |
| V7 | ARI compares the same papers | Every ARI is computed on label arrays over one fixed document set; unequal lengths raise an error |
| V8 | Shuffled baselines use the same data | Same validation sample, same labels shuffled |
| V9 | Figure denominators | Figure 6 and `cluster_yearly_distribution.csv` divide by that year's clustered papers; each year sums to 100% |
| V10 | Flag counts | 27 + 8 + 16 + 1 = 52 flags on **51** documents. One document (long text *and* non-Latin letters) carries two flags. Not an error (table below) |
| V11 | Notebooks | Both notebooks were re-executed on 2026-11-12 with 0 errors |
| V12 | Tests | Re-run in this phase: see `advanced_experiments.md` §8 |

**Flag overlap (51 documents).**

| long text | non-Latin letters | low English share | duplicate copy | Documents |
|:-:|:-:|:-:|:-:|---:|
| ✓ | | | | 26 |
| ✓ | ✓ | | | 1 |
| | ✓ | | | 7 |
| | | ✓ | | 16 |
| | | | ✓ | 1 |

Effect on conclusions: a refit without these documents changes the partition about as much as a new seed (ARI 0.43), and the four focus trends keep their direction (`trend_robustness.csv`). Eligibility was not changed.

## Major findings

| # | Finding | Evidence | Impact | Correction | Status |
|---|---|---|---|---|---|
| M1 | **ARI was described as if it were percentage agreement.** `results_and_discussion.md` said "about half of the pairwise structure is reproduced", and the session summary said two runs "agree about half the time" | ARI is a chance-corrected pair-counting index, not a share of documents | Readers would misjudge stability | Wording replaced in `results_and_discussion.md`; correct wording used in the new documents | Corrected |
| M2 | **K = 15 was excluded by a threshold that lies inside the noise.** Its seed ARI was 0.484 with SD 0.044 over 10 pairs (range 0.42–0.56), against a threshold of 0.5 | `stability_results.csv` | The admissible set, and so the selection, depends on a coin-flip-sized difference | Not changed (baseline preserved). The post-hoc comparison shows K = 15 is also worse on silhouette and topic agreement, so the outcome is not harmed | Documented |
| M3 | **The "± 0.0004" on the silhouette understates uncertainty.** It is the SD over seeds on one fixed evaluation sample. Across 20 evaluation subsamples the SD is 0.0009 | `k_sensitivity.csv` | The one-SD parsimony rule used the smaller SD. K = 20 and K = 25 differ by 0.0011, about one evaluation-sample SD | Both SDs now reported | Documented |
| M4 | **NMI rises with the number of clusters by construction.** Shuffled-label NMI grows from 0.065 (K = 15) to 0.094 (K = 25) | `k_sensitivity.csv` | "NMI is 5–17 times its baseline" compared values with different chance levels | Adjusted mutual information (AMI) added: 0.44 / 0.47 / 0.49 for K = 15 / 20 / 25; shuffled AMI ≈ 0.00 | Corrected in new documents |
| M5 | **The drift claim lacked a control.** ARI 0.28 (held-out refit vs frozen) was compared with ARI 0.55 between models fitted on all 10,535 development papers. The refit used a different *and smaller* sample (4,455 papers) | `pipeline.heldout_evaluation` | Part of the gap could be a sample-size effect | Control added: models fitted on random 4,455-paper development subsamples agree with the frozen model at ARI 0.46–0.54 (mean 0.50); held-out refits reach 0.28–0.32 (mean 0.31). The held-out refits use the evaluation documents for training while development controls only predict them, and their seed designs differ | Sample size matched, evaluation asymmetry remains |
| M6 | **The publication-type check had no saved table, and missingness changes by type and year.** The earlier claim came from an ad hoc calculation. Eligibility rose from 38% to 64% for book chapters and from 62% to 76% for articles (2019 → 2025) | `eligibility_by_year_and_type.csv` | Within-type consistency does not remove missing-abstract bias, because *which* papers have abstracts within a type also changed | Tables saved; type-standardised shares added (they move the 2019 and 2025 shares by at most 0.6 pp); the bias is stated as unresolved | Partly corrected |
| M7 | **The C5 trend depends on the model.** C5 is not reproduced by any alternative model (best Jaccard 0.28–0.40). Its closest counterpart declines by about 2 pp, not 4.3 pp | `trend_robustness.csv` | "Face & activity recognition fell from 7.0% to 2.7%" is specific to this partition | Reported as model-sensitive | Documented |
| M8 | **Several clusters are not stable units.** C15, C17, C18 and C19 are coherent by topic but mostly do not reappear as separate clusters under other seeds (median Jaccard 0.08–0.31) | `cluster_correspondence.csv` | The "20 research areas" are one of several comparably good partitions | Recurrence column added to the review table | Documented |
| M9 | **All trend statements are exploratory.** The four highlighted clusters were chosen after seeing the results, and 20 clusters were examined | `trend_change_uncertainty.csv` | Unadjusted intervals overstate confidence | Benjamini–Hochberg adjustment added: 13 of 20 held-out-vs-development differences remain below 0.05 | Corrected in new documents |

## Minor findings

| # | Finding | Status |
|---|---|---|
| m1 | `selection_decision.json` writes `"held_out_data_used": false` as a constant, not a measurement. The guarantee comes from the code path and a test, not from this flag | Documented |
| m2 | A docstring in `trend_analysis.py` said "15 clusters" | Corrected |
| m3 | Four labels overstated or blurred their clusters: C15 "Generative models (GANs, diffusion)" (GAN vocabulary; only 26% of 2024–2025 diffusion papers), C18 "& transfer", C10 "ethics, governance" (also general AI overviews), C5 (two themes) | Corrected on 2026-11-12 after reading abstracts; originals kept in `cluster_labels.json` |
| m4 | The held-out silhouette (0.0146) being higher than the development one (0.0128) compares different samples, one of them in-sample. It is not evidence of better fit | Documented |
| m5 | Wilson and normal-approximation intervals treat papers as independent draws. They describe sampling variability of this sample only | Documented; bootstrap intervals added and agree closely |
| m6 | One profiling run on train/validation was seen before the selection rule was fixed | Already disclosed in `experiments.md` |
| m7 | Citation placeholder [1] in `experiments.md` and the references in `final_research_assessment.md` were unverified | Corrected on 2026-11-12: each reference was checked against Crossref, JMLR, arXiv or the official scikit-learn documentation. MacQueen (1967) could not be confirmed and was removed |
| m8 | The largest cluster was reported as 11.9% in the K/LSA comparison and 17.9% for the final model without explanation | Explained in `advanced_experiments.md` §2.1: different fitted models (2019–2022, mean of three seeds, vs 2019–2023, seed 42); the catch-all's size varies from 9.6% to 18.6% across fits |
| m9 | LSA runtime was reported as SVD fit plus K-Means fit only | Corrected: full breakdown measured (`runtime_breakdown.csv`); total pipeline 7.9 s (LSA-100) vs 13.9 s (TF-IDF) |

## Statistical interpretation notes

- **Silhouette.** Cosine distance on TF-IDF rows, 2,000 of the 2,208 validation papers, the same papers for every configuration. Values near 0.01–0.02 mean clusters overlap heavily. The measure is useful only for comparing settings on the same papers in the same feature space.
- **OpenAlex topics.** `primary_topic` from `papers.csv`: one of the roughly 60 topics in the project's AI allow-list, assigned by OpenAlex's present-day classifier, probably from the same titles and abstracts. Agreement with it shows consistency between two text-based automatic groupings. It is not accuracy against ground truth, and it says nothing about how papers were classified in 2019.
- **Sample, not population.** Each year has 2,858 sampled papers by design, and 21–31% per year have no usable abstract. All shares are shares of clustered papers in the sample.

## Not verified in this phase

- Notebooks were re-executed on 2026-11-12 (see README).
- Peak memory was not measured.
- No person has yet read the flagged documents or approved the labels.
- Citations were checked against bibliographic records and official documentation, not against the full texts.
