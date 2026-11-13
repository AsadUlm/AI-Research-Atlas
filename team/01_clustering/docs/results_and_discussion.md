# Results and Discussion: K-Means Clustering

> **Label update (2026-11-12).** Four cluster names were corrected after reading abstracts (C5, C10, C15, C18); see `cluster_label_review.md`. Cluster membership and all numbers are unchanged.
>
> **Phase 2.1 note.** An independent audit (`scientific_audit.md`) and post-hoc experiments (`advanced_experiments.md`) qualify several statements below. Use `final_research_assessment.md` as the report text.

*Report-ready text (Team Member 1). All values come from the full-mode run on `atlas-v1.0-20k` (`results/reports/run_metadata.json`), and each table cites its source file in `team/01_clustering/results/`. Cluster names are AI-drafted interpretations that **require human review**.*

## 1. Data used

All 14,990 clustering documents passed the manifest hash check, schema validation and the ID check against `papers.csv`. **No document was excluded.**

| | Value | Source |
|---|---:|---|
| Sampled papers / clustered documents | 20,006 / 14,990 (74.9%) | `reports/dataset_inspection.json` |
| Training 2019–2022 / validation 2023 / held-out 2024–2025 | 8,327 / 2,208 / 4,455 | same |
| Clustered share per year | 69.1% (2019) → 79.4% (2024), 76.5% (2025) | `tables/eligibility_by_year.csv` |
| Median length (title + abstract) | 176 words (1st–99th percentile: 59–357) | `reports/dataset_inspection.json` |
| Documents with LaTeX markup (removed in preprocessing) | 352 | same |
| Documents flagged for review | 51 (27 over 500 words, 8 with non-Latin text, 16 with few common English words, 1 later duplicate copy) | `tables/flagged_documents_for_review.csv` |

**Vocabulary (training years).** 44,899 unigrams and bigrams pass `min_df = 3`. No term exceeds `max_df = 0.90`: the most frequent term after stop-word removal, *learning*, is in 38.9% of documents. The 20,000-feature cap keeps the most frequent 44.5% of terms, of which 56% are bigrams. The final development matrix is 10,535 × 20,000 with 900,277 non-zeros (density 0.43%). It needs 10.3 MB stored sparsely, against 1.6 GB dense. (`reports/feature_report.json`, `models/model_card.json`)

## 2. Model selection (RQ2)

Table 1 summarises the 120 K-Means runs (3 representations × 8 K × 5 seeds, all converged) on the 2023 validation year (`tables/k_selection_summary.csv`, Figures 2–3).

**Table 1.** Title + abstract TF-IDF (selected representation). Mean over 5 seeds; ARI = mean of 10 seed pairs.

| K | Silhouette (cosine) | Permuted-label baseline | Seed ARI | Resample ARI | Topic NMI (baseline) | Smallest cluster | Admissible |
|---:|---:|---:|---:|---:|---:|---:|:-:|
| 5 | 0.0089 | −0.0011 | 0.867 | 0.845 | 0.349 (0.021) | 12.1% | ✓ |
| 8 | 0.0102 | −0.0021 | 0.507 | 0.541 | 0.401 (0.036) | 3.6% | ✓ |
| 10 | 0.0114 | −0.0025 | 0.560 | 0.461 | 0.425 (0.044) | 3.5% | ✓ |
| 12 | 0.0129 | −0.0033 | 0.515 | 0.473 | 0.446 (0.053) | 2.7% | ✓ |
| 15 | 0.0138 | −0.0039 | 0.484 | 0.487 | 0.472 (0.062) | 2.6% | ✗ (ARI) |
| **20** | **0.0161 ± 0.0004** | −0.0047 | **0.534** | **0.512** | **0.521** (0.081) | **1.9%** | ✓ **selected** |
| 25 | 0.0169 | −0.0066 | 0.522 | 0.501 | 0.534 (0.093) | 1.2% | ✗ (K > 20) |
| 30 | 0.0164 | −0.0070 | 0.472 | 0.486 | 0.545 (0.109) | 1.1% | ✗ (K > 20) |

**Applying the pre-specified rule.** Admissible values were K = 5, 8, 10, 12 and 20. K = 15 missed the stability threshold (seed ARI 0.484 < 0.5). The best admissible silhouette was at K = 20 (0.01613, SD 0.00035). No smaller admissible K came within one SD of it (K = 12 scored 0.0129), so **K = 20 was selected**. The held-out years played no part (`reports/selection_decision.json`).

**Interpretation.**

- *Weak but real structure.* Silhouettes are small (0.009–0.017), as is expected for sparse, high-dimensional text, but they are consistently above the size-matched random baseline, which is negative. Topic NMI is 5–17 times its baseline. The structure is real but not sharply separated, and the silhouette should not be read as an accuracy.
- *No natural K.* The silhouette rises steadily up to K = 25 and flattens there. The selection therefore reflects the parsimony and reviewability constraints (K ≤ 20) rather than a clear optimum. This is a limitation, not a discovery of "the" number of AI research areas.
- *Moderate stability.* Beyond K = 5, seed-to-seed agreement is moderate (ARI ≈ 0.5). ARI is a chance-corrected index of pair agreement (0 = chance, 1 = identical partitions). It is not the percentage of documents that keep their cluster. *(Wording corrected in the Phase 2.1 audit; see `scientific_audit.md`.)* Resampling 80% of the training documents changes the partition about as much as changing the seed (0.512 against 0.534 at K = 20). Only the coarse K = 5 solution is highly stable (ARI 0.87). Individual cluster boundaries at K = 20 should therefore be treated as approximate.
- *Inertia* falls monotonically from 0.970 to 0.948 per document between K = 5 and K = 30 and shows no elbow (Figure 2, right).

**Representation comparison** (means over K ≤ 20; `selection_decision.json`):

| Representation | Seed ARI | Topic NMI | Empty training vectors | Note |
|---|---:|---:|---:|---|
| Title + abstract, TF-IDF | 0.578 | **0.436** | 0 | Selected |
| Title + abstract, raw counts | **0.728** | 0.259 | 0 | One dominant cluster: 50% of documents at K = 5, 20% at K = 20 |
| Title only, TF-IDF | 0.483 | 0.191 | 69 (0.8%) | 8.2 terms per document; 11 empty validation vectors |

Raw counts give more reproducible partitions, but they are driven by frequent generic words. They produce a large catch-all cluster and agree far less with the OpenAlex topics. IDF weighting is what makes the clusters topical. Titles alone are too short: they are less stable and less topical, and some titles contain no vocabulary term at all. Abstracts therefore add substantial information. The silhouettes of the raw-count and title-only representations are numerically higher (0.039 and 0.031 at K = 20), but they are measured in different feature spaces and are not evidence that those representations are better.

**TF-IDF sensitivity** at K = 20 (`tables/sensitivity_tfidf.csv`): unigrams only, `min_df = 10`, no feature cap, and no boilerplate stop words all give topic NMI 0.510–0.525 (reference 0.521). Their partitions agree with the reference at ARI 0.47–0.50, which is the same level as two seeds of the reference itself (0.534). The conclusions do not hinge on these preprocessing choices.

## 3. Final model and clusters (RQ1)

The final model (fingerprint `aceaae32ac14`) was fitted on 10,535 development documents with seed 42. It converged in 36 iterations (fit time 10.4 s and 12.1 s in two of the runs recorded). It assigned all 14,990 documents (`tables/paper_clusters.csv`). Cluster sizes range from 193 papers (1.3%) to 2,688 (17.9%) (Figure 4).

**Table 2.** Final clusters (`tables/cluster_summary.csv`, `tables/cluster_topic_distribution.csv`, Figure 5).

| ID | Draft name (review needed) | Papers | Share | Leading centroid terms | Top OpenAlex primary topic |
|---:|---|---:|---:|---|---|
| 0 | General ML applications (mixed) | 2,688 | 17.9% | data, learning, machine learning, classification | Data Mining & ML Applications (8%) |
| 1 | Language & speech processing, LMs | 2,031 | 13.5% | language, text, speech, translation | Topic Modeling (33%) |
| 2 | Semantic segmentation & image features | 1,255 | 8.4% | image, semantic, attention, segmentation | Advanced NN Applications (21%) |
| 3 | Robotics: control & HRI | 1,000 | 6.7% | robot, control, human robot, mobile | Robot Manipulation & Learning (22%) |
| 10 | AI & society: ethics, AI overviews | 791 | 5.3% | ai, artificial intelligence, ethical | Ethics & Social Impacts of AI (40%) |
| 6 | Object detection & tracking | 774 | 5.2% | detection, object detection, tracking | Advanced NN Applications (64%) |
| 4 | Neural network fundamentals | 749 | 5.0% | neural networks, deep, layer | Advanced NN Applications / NN & Applications (25% each) |
| 5 | Face & activity recognition, mixed | 698 | 4.7% | recognition, face, facial | Face recognition & analysis (30%) |
| 7 | 3D vision, pose estimation & SLAM | 645 | 4.3% | estimation, 3d, pose, slam, lidar | Robotics & Sensor-Based Localization (43%) |
| 8 | CNN image classification | 616 | 4.1% | convolutional, cnn, classification | Advanced NN Applications (51%) |
| 9 | Knowledge graphs, ontologies & GNNs | 577 | 3.8% | graph, knowledge graph, ontology | Advanced Graph Neural Networks (41%) |
| 11 | Sentiment analysis & social media | 536 | 3.6% | sentiment, social media, twitter | Sentiment Analysis & Opinion Mining (85%) |
| 12 | Reinforcement learning & agents | 516 | 3.4% | reinforcement learning, policy, reward | Reinforcement Learning in Robotics (81%) |
| 13 | Recommender systems | 468 | 3.1% | recommendation, users, collaborative filtering | Recommender Systems (97%) |
| 14 | Clustering algorithms & data mining | 340 | 2.3% | clustering, k-means, cluster | Advanced Clustering Algorithms (57%) |
| 15 | GANs & image synthesis | 333 | 2.2% | generative adversarial, gan | GANs & Image Synthesis (73%) |
| 16 | Path & motion planning | 318 | 2.1% | path planning, obstacles, collision | Robotic Path Planning (81%) |
| 17 | Adversarial attacks & robustness | 258 | 1.7% | adversarial attacks, perturbations, defense | Adversarial Robustness in ML (95%) |
| 19 | Anomaly & outlier detection | 204 | 1.4% | anomaly detection, outlier, time series | Anomaly Detection Techniques (87%) |
| 18 | Domain adaptation | 193 | 1.3% | domain adaptation, source, target | Domain Adaptation & Few-Shot Learning (67%) |

**Answer to RQ1.** Yes, for most of the corpus. Apart from C0, and to a lesser degree C4, C5, C8 and C10 (below), each cluster has a clear, specific theme: its leading terms, representative papers and dominant OpenAlex topic agree, and in eight of them one topic covers 67–97% of papers. Examples include recommender systems (97%), adversarial robustness (95%), anomaly detection (87%), sentiment analysis (85%) and path planning (81%). The groupings follow both tasks (detection, segmentation, planning) and methods (CNNs, GANs, reinforcement learning, clustering). Overall agreement with OpenAlex primary topics is NMI 0.48. That is partial agreement with an independent automatic classification, not validation.

Three outcomes are less satisfying and are reported as such:

- **C0 is a catch-all.** The largest cluster (17.9%) has the lowest cohesion (mean cosine similarity to its centroid 0.139, against 0.18–0.32 for the others). It is defined by generic vocabulary (*data, learning, machine learning, classification*), and no OpenAlex topic covers more than 8% of it. It gathers applied machine-learning papers that share no specific vocabulary, which is a known weakness of K-Means on TF-IDF.
- **Method clusters overlap task clusters.** C4 (neural networks in general) and C8 (CNNs) are defined by method words and absorb applied papers that could belong to vision clusters. C5 mixes face recognition with handwriting and activity recognition.
- **C10 mixes discourse types.** It combines AI ethics and governance with general overviews of "artificial intelligence". It has the highest book-chapter share of any cluster (14.4%, against 3% overall).

Representative and far-from-centroid papers for every cluster, with OpenAlex IDs, are in `tables/cluster_representative_papers.csv`. The far-from-centroid papers are often short or off-topic texts with weak similarity to any centroid (for example cosine 0.03 in C0).

## 4. Temporal evolution (RQ3)

The same frozen model assigns every year (Figure 6, `tables/cluster_yearly_distribution.csv`). The composition of the text-eligible sample changes significantly but modestly overall: chi-square = 670.8 (114 df, p < 10⁻⁷⁸) with Cramér's V = 0.086, a small effect. The divergence from 2019 grows steadily: Jensen–Shannon divergence 0.009 bits (2020), 0.018 (2023), 0.036 (2024) and 0.054 (2025), while consecutive years differ by only 0.005–0.009 (`tables/yearly_distribution_divergence.csv`). The change is gradual and cumulative, with no single break.

**Table 3.** Clusters whose share differs between the held-out (2024–2025) and development (2019–2023) periods, where the 95% interval excludes zero (`tables/cluster_share_change.csv`, Figure 7).

| Cluster | 2019 | 2025 | Held-out − development (pp, 95% CI) |
|---|---:|---:|---|
| C10 AI & society: ethics, AI overviews | 2.6% | 10.9% | +5.7 (+4.8, +6.6) |
| C1 Language & speech processing, LMs | 10.6% | 18.5% | +5.2 (+3.9, +6.5) |
| C2 Semantic segmentation & image features | 7.8% | 9.5% | +1.9 (+0.9, +2.9) |
| C6 Object detection & tracking | 3.1% | 5.0% | +0.9 (+0.1, +1.7) |
| C5 Face & activity recognition, mixed | 7.0% | 2.7% | −2.4 (−3.1, −1.8) |
| C0 General ML applications | 19.4% | 15.9% | −2.3 (−3.6, −1.0) |
| C4 Neural network fundamentals | 5.9% | 3.3% | −2.0 (−2.7, −1.3) |
| C3 Robotics: control & HRI | 8.5% | 5.8% | −1.7 (−2.5, −0.9) |
| C14 Clustering algorithms & data mining | 3.4% | 1.1% | −1.4 (−1.9, −1.0) |
| C8 CNN image classification | 4.8% | 3.0% | −1.3 (−2.0, −0.7) |
| C9, C7, C18 | | | −0.8, −0.8, −0.6 |

Seven clusters show no clear difference: sentiment analysis, reinforcement learning, recommender systems, generative models, path planning, adversarial robustness and anomaly detection.

**Is this a publication-type artefact?** Missing abstracts are not random, so the two largest increases were checked within publication types. C10's share rises in every type: articles from 4.6% to 13.6%, conference papers 2.0% to 4.2%, preprints 2.5% to 5.5%, book chapters 19.5% to 37.3%. C1's share also rises in every type, for example preprints from 16.1% to 30.7%. Both shifts are therefore not explained by changes in the mix of publication types. Weighting by `sampling_weight` changes pooled 2019–2025 shares by less than one percentage point (C10: 5.3% unweighted, 6.1% weighted).

**Interpretation.** Within this sample, writing *about* AI (its ethics, governance and societal role) and language-model research take up a growing share of text-eligible AI papers, especially in 2024–2025. Older method-centred themes take up a smaller share: generic neural-network and CNN papers, face recognition and k-means/clustering algorithms. These are statements about the composition of an equal-sized yearly sample. In absolute terms, the AI population counted by OpenAlex grew from 113,478 works (2019) to 259,369 (2025) (`results/tables/population_by_year.csv`), so a falling share does not imply a falling number of papers. The analysis is descriptive and does not establish causes.

## 5. Generalisation to 2024–2025 (RQ4)

`reports/heldout_evaluation.json`, `tables/heldout_generalization_by_year.csv`, `tables/cluster_term_overlap_dev_vs_heldout.csv`, Figure 8.

| Measure | Development 2019–2023 | Held-out 2024–2025 |
|---|---:|---:|
| Cosine silhouette (2,000-document samples) | 0.0128 | 0.0146 |
| Mean cosine similarity to assigned centroid | 0.2115 | 0.2116 |
| Topic NMI | 0.480 | 0.482 |
| Seed ARI of the procedure (5 models, 10 pairs) | 0.481 | 0.549 |
| Out-of-vocabulary word tokens | 5.2–5.4% per year | 6.6% (2024), 6.9% (2025) |
| Smallest cluster | 1.5% (C18) | 0.85% (C18, 38 papers) |

**What carries over.** The frozen 2019–2023 model describes later papers about as well as the papers it was fitted on. Similarity to centroids, silhouette and topic agreement do not fall. The silhouette is even slightly higher, probably because the large, growing C1 and C10 clusters are internally coherent. All 20 clusters remain populated.

**What does not.**

- *Vocabulary drift.* The share of word tokens unknown to the 2019–2023 vocabulary rises from about 5.3% to 6.9%. Within clusters, the held-out top terms show the content moving: *llm*, *large language* and *reasoning* in C1; *diffusion models* in the generative-model cluster C15; *generative ai*, *governance* and *responsible* in C10; *yolov8* in C6; *backdoor* and *security* in C17. Top-20-term overlap between periods ranges from Jaccard 0.29 (C16 path planning, now dominated by UAVs) to 0.91 (C8).
- *A fresh model finds a different partition.* A diagnostic K-Means fitted on the 2024–2025 papers themselves (same K, same feature space, not used for anything else) agrees with the frozen model's partition at only ARI = 0.28. That is well below the seed-to-seed agreement of the frozen procedure on the same papers (0.55). So the 2019–2023 clusters remain a usable, stable *coordinate system* for later papers, but they are no longer the structure the newer literature would produce on its own. New topics such as large language models are absorbed into existing clusters (mainly C1) instead of forming their own.

**Answer to RQ4.** The early clusters give a meaningful and stable grouping of 2024–2025 papers by the measures of fit used here. However, they increasingly misrepresent the field's own emerging structure. A model meant to describe 2024–2025 research should be refitted on recent data, and a clustering is a description of a period, not a permanent taxonomy.

## 6. Robustness checks

| Check | Result | Reading |
|---|---|---|
| Refit without the 51 flagged documents (0.3% of the corpus) | ARI 0.43 against the final model on the 14,939 unflagged documents | Close to the seed-to-seed ARI of the same procedure on development documents (mean 0.48, minimum 0.41). Removing them changes the partition about as much as a new seed does, so flagged documents do not drive the result |
| TF-IDF variants (4) | NMI 0.510–0.525, ARI to reference 0.47–0.50 | Same level as seed variation |
| Determinism | Re-running the final stage gives identical cluster IDs for every paper and identical tables. Distances differed by ≤ 2.2 × 10⁻¹⁶ (multithreaded summation), so they are exported rounded to 12 decimals. After that change, `paper_clusters.csv` was byte-identical (SHA-256) across two independent runs | Reproducible |

## 7. Unexpected and disappointing findings

1. **Silhouette rises with K and never peaks inside the reviewable range**, so K = 20 is set by the pre-specified limits rather than by a clear optimum.
2. **Seed stability is only moderate** (ARI ≈ 0.5 for K ≥ 8). Cluster boundaries at K = 20 are approximate, and the coarse 5-cluster structure is much more stable.
3. **Raw counts are more stable than TF-IDF** but form a catch-all cluster with half the documents at K = 5. Stability alone would have chosen the less informative representation.
4. **A large generic cluster (C0, 17.9%) remains**, and two clusters (C4, C8) are defined by method names rather than research problems.
5. **The held-out silhouette is higher than the development silhouette**, while a fresh held-out model disagrees strongly with the frozen one. Fit and novelty measure different things.
6. **The clustering cluster (C14)** consists largely of papers about k-means itself, and its share fell from 3.4% to 1.1%.

## 8. Conclusions

- Title-and-abstract TF-IDF with K-Means (K = 20) recovers interpretable AI research themes from text alone. The OpenAlex topics agree with them partially (NMI ≈ 0.5), though the separation between clusters is weak and one large generic cluster remains.
- Abstracts matter: title-only clustering is less stable and much less topical, and IDF weighting is needed to avoid frequency-driven clusters.
- Between 2019 and 2025, the text-eligible sample shifts gradually towards language-model research and towards writing about AI's societal role, and away from generic neural-network, CNN, face-recognition and clustering papers. The overall effect size is small (Cramér's V = 0.09).
- A model frozen on 2019–2023 still fits 2024–2025 papers, but new vocabulary and a different natural structure in the newer papers show that research topics move faster than a fixed clustering can capture.

## 9. Runtime and resources (measured)

Windows 11, 16 logical CPUs, 32 GB RAM, Python 3.12.13, scikit-learn 1.9.1 (`run_metadata.json`):

| Stage | Runtime |
|---|---:|
| Inspection | 5.8 s |
| Selection grid (120 K-Means fits, baselines, 40 resample fits) | 843.8 s (about 14 min) |
| Final model, interpretation, trends, held-out evaluation and sensitivity | 335–453 s over six reruns (about 5.6–7.5 min; 452.8 s in the run recorded in `run_metadata.json`) |
| Figures | 5.9 s |
| Quick mode (5k sample, all stages) | about 31 s |

A single fit of the selected configuration (K = 20, `n_init` = 10) takes 8–11 s on the 8,327 training documents. The sparse matrices need about 10 MB, and nothing is converted to a dense matrix. Peak memory was not measured.
