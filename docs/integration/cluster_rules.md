# How topic rules vary across text clusters

This experiment combines the frozen K-Means title-and-abstract TF–IDF assignments (K = 20, `aceaae32ac14`) with Member 2's original topic Apriori rules for `atlas-v1.0-20k`. Each OpenAlex ID forms one transaction from unique `topic` and `primary_topic` labels. Paper and assignment joins enforce unique IDs and matching years. The clustering-document IDs agree exactly with the assignment file. The rule definitions and period thresholds were applied using 2019–2023 only. The retrospective 2024–2025 check uses the stored predictions from the historical model.

## Comparison

For each rule A → B, let `n` be all transactions in the chosen group, `n_A` and `n_B` count each rule side independently and `n_AB` count both. Support is `n_AB/n`, confidence is `n_AB/n_A` and lift is `n_AB*n/(n_A*n_B)`. Zero denominators produce missing estimates. The outputs report the full sampled corpus, all papers eligible for text clustering, and each cluster. Enrichment uses the difference in conditional confidence between a cluster and the other text-eligible papers, with a descriptive support ratio against the entire eligible subset.

Nominate cluster-rule pairs with at least 30 antecedents both within and outside the cluster historically, and a positive confidence gap of at least 10 percentage points. The six figure examples are the largest historical gaps from distinct clusters, using historical counts and IDs for deterministic tie-breaking. For each nomination, test a higher confidence within the cluster on held-out data with a one-sided Fisher exact test, requiring 30 antecedents per group there as well. Holm correction uses the 50 historical nominations as the family. The analysis assigns p = 1 to undersized comparisons for this correction and flags them as untested. Wilson intervals describe the uncertainty of individual confidence estimates. They are unadjusted and conditional on the frozen model and observed papers.

## Results

All **20,006** papers formed nonempty topic transactions. Of these, **14,990 (74.9%)** joined to a cluster and **5,016** lacked an assignment. For 2019–2023, the denominators were 14,290 full and 10,535 eligible. For 2024–2025 they were 5,716 full and 4,455 eligible. All **78** historical rule scores reproduced the stored Apriori output. The 78 rules across 20 clusters yield **1,560** pairs. **50** pairs met the historical nomination criteria, **18** had adequate held-out counts and **10** retained positive enrichment at Holm-adjusted p < .05.

| Cluster and topic rule | Historical within / other eligible | Held-out within / other eligible | Held-out evidence |
|---|---|---|---|
| C17 Digital Media Forensic Detection → Adversarial Robustness in Machine Learning | 90/90 vs 14/83 | 30/30 vs 8/51 | Adjusted p = 1.67 × 10⁻¹³ |
| C13 Information Retrieval and Search Behavior → Recommender Systems and Techniques | 167/168 vs 22/121 | 67/67 vs 17/97 | Adjusted p = 1.36 × 10⁻²⁸ |
| C1 Topic Modeling → Natural Language Processing Techniques | 525/771 vs 125/555 | 307/513 vs 53/273 | Adjusted p = 4.79 × 10⁻²⁷ |
| C14 Bayesian Methods and Mixture Models → Advanced Clustering Algorithms Research | 58/61 vs 9/50 | 11/11 vs 2/14 | Below the held-out count threshold |

The C17 result aligns with representative papers on adversarial-example defense and video perturbations. Its corpus-wide confidence was 58.4% historically and 47.6% held out, while the within-cluster estimate remained 100% on 30 later antecedents. In C13, historical representatives describe collaborative filtering and edge-based recommendations. That context explains why a broad information-retrieval topic leads to a recommender label especially often within this cluster. C1's text terms include language, speech and translation, consistent with the association between Topic Modeling and Natural Language Processing Techniques. C14 representatives describe K-Means variants, supporting the connection to algorithm-focused text. Its held-out denominators make persistence uncertain.

The cluster comparison localizes where taxonomy co-assignments occur. Some pairs reflect semantically close labels, including the two face-recognition labels. OpenAlex may use overlapping textual evidence to assign those labels, so agreement can stem from shared signals. The analysis supports a descriptive finding about heterogeneity within these corpora. Inference is limited by missing-text selection, time-varying OpenAlex coverage and classification, related works, differences in year composition, unmeasured uncertainty in K-Means assignments, and small antecedent samples. Equal annual samples support comparisons of sampled proportions.

## Reproduce

```bash
python -m src.shared.dataset_comparison --verify
python -m src.integration.cluster_rules
python -m pytest tests/test_cluster_rules.py -q
```

[Outputs](../../results/integrated/) include the overlap report, input and code hashes, period-specific counts and scores, paired comparisons, and the figure source table `top_findings.csv`. The [figure](../../results/integrated/rule_confidence.pdf) shows historical examples with 95% Wilson intervals. Held-out values with fewer than 30 antecedents in either group are descriptive.

## Three-way feasibility

The final NLP citation census has 465,175 works. It shares 5,355 IDs with the 20,006-work AI sample (26.77%) and 4,087 with the 14,990 frozen text assignments (27.26%). The strict historical NLP graph has 254,867 works, including 3,590 works from the AI sample and 2,689 with text assignments. The shared set reflects both corpus definitions and text eligibility. A future join would describe that overlap, with separate denominators for each corpus and cutoff.

The earlier T12262 development graph had 11,335 nodes and shared 187 sample works and 144 cluster assignments. The 200-work NLP pilot shared five sample works and two assignments. Those counts describe the development artifacts.

Original preprocessing marks 99 pilot works with eligible title-and-abstract text. Applying the existing TF–IDF transform to their combined text yielded 99 nonzero vectors of length 20,000 using the saved `aceaae32ac14` model. A future assignment run can use `load_model` in Member 1's `atlas_kmeans.clustering` module, apply the same text cleaning and thresholds, check for empty vectors and vocabulary drift, and score against the frozen centroids. Report centroid distances and unassignable counts. Keep measured overlaps on `paper_id` distinct from projected cluster assignments under a model trained on the broader AI sample.

