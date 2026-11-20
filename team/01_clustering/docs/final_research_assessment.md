# K-Means Clustering: Final Research Assessment

*Report-ready text for the team's final report (about 2–3 pages). It supersedes the wording in `results_and_discussion.md` where the two differ. Evidence: `scientific_audit.md`, `advanced_experiments.md`, `cluster_label_review.md`. Cluster names are AI-drafted interpretations that still need human approval. Statements marked **[exploratory]** were not specified before the results were seen.*

## 1. Why K-Means, and on what representation

K-Means [1, 2] was chosen because it is a course algorithm, scales to tens of thousands of sparse documents, and gives centroids that can be read as lists of characteristic terms. Each paper is represented by the TF-IDF vector of its title and abstract (unigrams and bigrams, at least three documents per term, the 20,000 most frequent terms, sublinear term frequency, unit length), computed with scikit-learn [3]. Because vectors have unit length, K-Means' Euclidean objective behaves like cosine similarity. Of the 20,006 sampled OpenAlex [4] papers (2,858 per year, 2019–2025), 14,990 have a usable abstract and are clustered. The rest receive no cluster.

To avoid using later papers to describe earlier ones, settings were chosen with models fitted on 2019–2022 and scored on 2023. The chosen configuration was refitted on 2019–2023 and frozen, and papers from 2024–2025 were only assigned to it. This is a retrospective evaluation on present-day metadata, not a forecast.

## 2. How K was selected: a practical resolution, not a natural optimum

Eight values of K (5–30), three representations and five random seeds were compared. The selection rule was fixed in advance: K at most 20 so that the team can review every cluster, no cluster below 1% of papers, mean seed agreement of at least 0.5, and then the smallest K within one standard deviation of the best validation silhouette (a parsimony rule of the kind described in [5, 6]). The rule selected **K = 20**.

K = 20 is a practical resolution. It is not a natural optimum, and the data do not indicate a "true" number of clusters. The cosine silhouette [7] is low at every K and rises slowly up to K = 25. In a comparison run after the main results were known **[exploratory]**, K = 15 was worse on every measure, and K = 25 was marginally better (silhouette +0.001, about the size of the evaluation noise) and split the largest, generic cluster into three recognisable groups, but it also produced clusters below 1% of papers and merged others. K = 15 had been excluded by a stability threshold that it missed by less than its own run-to-run variation.

## 3. Quality and stability

No ground truth exists. Several measures were used together, each compared with shuffled labels on the same papers. All values below are for models fitted on 2019–2022 and scored on 2023.

- **Separation is weak.** The cosine silhouette is 0.016 (shuffled labels: −0.005). Clusters overlap heavily, as is usual for sparse text. The silhouette is useful here only for comparing settings.
- **Stability is moderate.** The Adjusted Rand Index [8] between partitions from different random seeds is 0.53, and 0.51 between models fitted on different 80% subsets of the training papers. ARI is a chance-corrected index (0 = chance, 1 = identical). It is not the percentage of papers that keep their cluster. Large, distinctive clusters recur across runs; several small ones do not. Even the size of the largest cluster varies between fits, from about 10% to 19% of papers.
- **External consistency is partial.** Agreement with OpenAlex primary topics is AMI 0.47 [9] (NMI 0.52; shuffled labels: AMI 0.00, NMI 0.08). OpenAlex topics are themselves assigned automatically from text, so this shows consistency between two automatic groupings, not correctness.

**Representations.** Titles alone give less stable and far less topical clusters (NMI 0.19), and raw word counts produce one dominant cluster, so both abstracts and IDF weighting matter.

**Supplementary experiment: LSA [exploratory].** TF-IDF vectors were reduced to 100 or 200 dimensions by truncated SVD (latent semantic analysis [10]) before K-Means. This is an auxiliary feature transformation, not an additional algorithm of the project, and it was run after the main results were known. On the validation year it gave more similar partitions across seeds (ARI 0.67–0.72 against 0.53, three seeds each), slightly higher topic agreement (AMI 0.49 against 0.47) and largely the same themes. The K-Means fit itself was about 6–12 times faster, but the whole pipeline only 1.3–1.8 times faster (7.9–10.6 s against 13.9 s), because TF-IDF extraction and the SVD fit dominate. TF-IDF remains the reported model; LSA is a candidate for future work.

## 4. What the clusters represent

The 20 clusters are groups of textually similar papers, not established research fields. Nine (44% of papers) have one clear theme that also reappears when the model is refitted with other seeds, with K = 25 or with LSA features: language and speech processing, robotics, object detection, 3D vision and SLAM, sentiment analysis, reinforcement learning, recommender systems, clustering algorithms, and path planning. Nine more (33%) have a recognisable theme but are mixed with a neighbouring theme, are defined by a method word such as "neural network" or "CNN", or do not reappear as separate clusters in other runs (for example GANs, domain adaptation and anomaly detection). Two (23%) have no single theme: the largest cluster (17.9%) is a catch-all of applied machine learning, data mining and learning theory, and one cluster joins face recognition with activity recognition through the shared word "recognition".

Two clusters used in the trend analysis need careful naming:

- **C1, language and speech processing,** contains natural-language processing, speech recognition and machine translation as well as language-model papers. It is not a "large language model" cluster.
- **C10, AI and society,** contains papers on ethics, bias and governance together with general overviews, primers and application surveys about "artificial intelligence". It is not exclusively an AI-ethics cluster, and it has the highest share of book chapters (14%).

The clustering is one useful description of the corpus among several comparably good ones.

## 5. Temporal patterns

All shares are within-year shares of clustered papers, in a sample with the same number of papers every year. They describe the composition of the sample and cannot show growth in the number of publications. **No trend was specified in advance, so every statement in this section is [exploratory].** The intervals below come from resampling papers within each year 1,000 times with the model held fixed. They describe sampling variability of this sample only. They are not population-level confidence intervals, and they do not include model uncertainty.

- **Consistent under every variant tested.** The share of C10 (AI and society: ethics and general AI overviews) rises from 2.6% of clustered papers in 2019 to 10.9% in 2025 (+8.3 percentage points; resampling interval +6.9 to +9.8). The cluster reappears almost unchanged in all seven alternative models (other seeds, K = 15, K = 25, LSA features, and a refit without flagged documents), where the rise is +7.6 to +8.7 points. The share of C1 (language and speech processing) rises from 10.6% to 18.5% (+7.8; interval +5.7 to +9.8); across the alternative models the rise is +5.1 to +8.6 points. Both rises appear within articles, conference papers, preprints and book chapters separately, and remain when papers without abstracts are counted in the denominator.
- **Consistent at K = 20 and K = 25 only.** The share of papers on clustering algorithms and data mining (C14) falls from 3.4% to 1.1%. At K = 15 the cluster merges into another and the comparison is inconclusive.
- **Not robust.** The baseline shows the mixed face and activity recognition cluster (C5) falling from 7.0% to 2.7%. No alternative model reproduces this cluster, and its closest counterparts fall by only about 2 points. The size of this decline is specific to one partition and should not be reported as a finding.
- **Overall.** The composition shifts gradually. The association between cluster and year is small (Cramér's V = 0.09). After a Benjamini–Hochberg correction [11] for examining 20 clusters, 13 differ between 2019–2023 and 2024–2025.

One bias cannot be removed. The share of sampled papers with a usable abstract rose from 69% to 77%, and unevenly by publication type (book chapters from 38% to 64%). If newly covered papers differ in topic, shares would move without any change in research. This matters most for C10.

## 6. What the model fails to capture

The frozen 2019–2023 model fits 2024–2025 papers about as well as earlier ones by similarity to centroids and topic agreement. But it has no cluster for what is new: 13% of 2024–2025 papers mention large language models (under 1% before), and two-thirds of them are placed in the general language cluster. In a diagnostic comparison **[exploratory]**, a K-Means model fitted on the 2024–2025 papers themselves agreed with the frozen model at ARI 0.31, against 0.50 for models fitted on equally small samples of 2019–2023 papers. The held-out refits were evaluated on their own training papers while the development models predicted those papers. Initialization also varied across the held-out fits while the development subsample fits used a fixed initialization seed. The observed gap combines training period with these design differences, and its cause remains open.

Other limits: TF-IDF ignores meaning and word order; every paper gets exactly one cluster; a quarter of sampled papers have no abstract and are absent; the sample covers one definition of AI in one database; OpenAlex topics are present-day labels; and the cluster names are interpretations.

## 7. Findings, by strength of evidence

**Supported within this sample and method**

1. Title-and-abstract TF-IDF with K-Means yields interpretable themes that clearly exceed chance and agree partially with OpenAlex topics (AMI 0.47). Separation is weak (silhouette 0.016) and stability moderate (ARI 0.53).
2. Abstracts and IDF weighting are both needed; titles alone or raw counts give much less topical clusters.
3. K = 20 is a workable resolution chosen by a pre-set rule, not an optimum.

**Exploratory (seen in the data, not pre-specified)**

4. The shares of C10 (AI and society) and C1 (language and speech processing) rise substantially between 2019 and 2025 under every modelling variant tested.
5. The held-out refit and historical models yield different assignments on 2024–2025 papers. Evaluation exposure and initialization differ across the comparison, so temporal drift remains an exploratory interpretation.
6. LSA features give more stable partitions with similar themes.

**Hypotheses that these data cannot confirm**

- The rise of C10 reflects growing attention to AI's societal role (it may partly reflect better abstract coverage of chapters and articles, and the cluster also holds general overviews).
- The rise of C1 is driven by large-language-model research (the cluster also contains speech and translation work).
- Method-centred writing about generic neural networks, CNNs and clustering algorithms is declining as a share.

## References

Each entry was checked on 2026-11-12 against the source named in brackets. Bibliographic records were checked, not the full texts.

[1] Lloyd, S. P. (1982). Least squares quantization in PCM. *IEEE Transactions on Information Theory*, 28(2), 129–137. doi:10.1109/TIT.1982.1056489 [Crossref]

[2] Arthur, D. and Vassilvitskii, S. (2007). k-means++: The advantages of careful seeding. *Proceedings of the Eighteenth Annual ACM-SIAM Symposium on Discrete Algorithms*. Society for Industrial and Applied Mathematics. [as cited in the official scikit-learn clustering documentation; page numbers not confirmed]

[3] Pedregosa, F., Varoquaux, G., Gramfort, A., et al. (2011). Scikit-learn: Machine learning in Python. *Journal of Machine Learning Research*, 12(85), 2825–2830. [jmlr.org]

[4] Priem, J., Piwowar, H. and Orr, R. (2022). OpenAlex: A fully-open index of scholarly works, authors, venues, institutions, and concepts. arXiv:2205.01833. [arXiv]

[5] scikit-learn developers. Balance model complexity and cross-validated score. scikit-learn documentation, https://scikit-learn.org/stable/auto_examples/model_selection/plot_grid_search_refit_callable.html [official documentation; describes choosing the simplest model within one standard deviation of the best score, citing [6]]

[6] Hastie, T., Tibshirani, R. and Friedman, J. (2009). *The Elements of Statistical Learning* (2nd ed.). Springer. doi:10.1007/978-0-387-84858-7 [Crossref; the chapter "Model Assessment and Selection" is cited as given in [5]]

[7] Rousseeuw, P. J. (1987). Silhouettes: A graphical aid to the interpretation and validation of cluster analysis. *Journal of Computational and Applied Mathematics*, 20, 53–65. doi:10.1016/0377-0427(87)90125-7 [Crossref]

[8] Hubert, L. and Arabie, P. (1985). Comparing partitions. *Journal of Classification*, 2(1), 193–218. doi:10.1007/BF01908075 [Crossref]

[9] Vinh, N. X., Epps, J. and Bailey, J. (2010). Information theoretic measures for clusterings comparison: Variants, properties, normalization and correction for chance. *Journal of Machine Learning Research*, 11(95), 2837–2854. [jmlr.org]

[10] Deerwester, S., Dumais, S. T., Furnas, G. W., Landauer, T. K. and Harshman, R. (1990). Indexing by latent semantic analysis. *Journal of the American Society for Information Science*, 41(6), 391–407. doi:10.1002/(SICI)1097-4571(199009)41:6<391::AID-ASI1>3.0.CO;2-9 [Crossref]

[11] Benjamini, Y. and Hochberg, Y. (1995). Controlling the false discovery rate: A practical and powerful approach to multiple testing. *Journal of the Royal Statistical Society: Series B*, 57(1), 289–300. doi:10.1111/j.2517-6161.1995.tb02031.x [Crossref]

Removed: MacQueen (1967), which could not be confirmed in Crossref. The Wilson score interval used in the baseline tables is Wilson, E. B. (1927), *Journal of the American Statistical Association*, 22(158), 209–212, doi:10.1080/01621459.1927.10502953 [Crossref]; cite it only if the Wilson intervals are reported.
