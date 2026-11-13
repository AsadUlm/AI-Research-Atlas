# Limitations of the K-Means Analysis

*Report-ready text (Team Member 1). Result-specific caveats are marked with the measurement they rest on.*

## Data

- **Missing abstracts.** 5,016 of the 20,006 sampled papers (25.1%) have no usable abstract and are not clustered. Missing text is not random. Eligibility ranges from 44.8% of book chapters to 89.4% of preprints, and it rises from 69.1% in 2019 to 79.4% in 2024. Clusters therefore describe the text-eligible part of the sample, and a shift in publication types over time can look like a shift in topics.
- **Publication-type bias.** Conference papers (44%) and articles (38%) dominate the clustered documents. Book chapters, which are often introductory texts, are under-represented.
- **Equal yearly samples.** Each year has exactly 2,858 sampled papers by design. Cluster counts per year cannot show growth in AI publishing. Population counts (`results/tables/population_by_year.csv`) show that the number of works matching the AI definition rose from 113,478 in 2019 to 259,369 in 2025. Those counts describe the population, not the clusters.
- **AI definition reach.** The shared AI definition matches on a paper's primary topic and leaves out applied AI (for example AI in healthcare). Its reach falls over time for most areas (`docs/ai_definition_review.md`), so clusters cover core AI research rather than every paper that uses AI.
- **Present-day metadata.** OpenAlex topics, abstracts and publication types were retrieved in November 2026. Topic labels on older papers come from today's classifier, so topic distributions within clusters are interpretive context, not historical fact.
- **Text quality.** The shared language and placeholder checks are imperfect. 51 clustered documents are flagged for review: 27 are over 500 words (including a correction notice and a dataset changelog), 8 contain non-Latin text, 16 have few common English words (several are genuine English with many acronyms), and 1 is a second copy of the same work. They are kept, and a refit without them is reported. Some works appear more than once under different IDs in extended versions (for example a conference paper and a later journal version with a rewritten abstract); only identical title-and-opening pairs are flagged.

## Method

- **TF-IDF.** A bag-of-words model ignores word order and meaning. Synonyms ("LLM" and "large language model") are different features, and one word with several meanings is one feature. Bigrams recover some phrases. The 20,000-feature cap drops rare terms, which can remove distinctive but uncommon vocabulary.
- **K-Means assumptions.** K-Means looks for compact, roughly spherical groups of similar size, and gives every document exactly one cluster. Research areas overlap, and a paper on "transformers for medical images" belongs to several. Interdisciplinary papers end up in whichever cluster is nearest, and large generic clusters can form from papers that share only common vocabulary.
- **Choice of K.** No single K is "correct". Silhouette values for sparse text are small and rose slowly with K in this corpus, so K was chosen by a pre-specified rule that weighs separation, stability, cluster size and the need for a person to review every cluster. A different reasonable rule could choose a different K.
- **Initialisation.** K-Means finds a local optimum that depends on the starting centroids. Ten k-means++ restarts per run and stability analysis across five seeds reduce this risk but do not remove it. ARI summarises agreement over the whole partition, so it can hide individual clusters that split or merge between runs (per-cluster stability was not measured).
- **Silhouette and inertia.** K-Means minimises Euclidean inertia, while the silhouette is computed with cosine distance on a sample of 2,000 documents. These measures compare settings. They are not accuracies, and their absolute values are low for high-dimensional text.

## Interpretation

- **Cluster names are interpretations.** Names are drafted from centroid terms, representative papers and OpenAlex topics, and require human review. A cluster is a group of textually similar papers, not an established discipline.
- **Topic agreement is not validation.** NMI with OpenAlex primary topics shows partial agreement with another automated classification. It does not prove that either is correct.
- **Trends are descriptive.** Changes in cluster shares describe the composition of the text-eligible sample in each year. They are not causal and are not forecasts. Intervals are not adjusted for testing many clusters at once, so with 20 clusters, about one apparent difference is expected by chance at the 95% level.
- **Retrospective evaluation.** The held-out evaluation uses today's metadata for 2024–2025 papers. It shows how well a 2019–2023 model describes later papers in this dataset. It is not what could have been known in 2023.

## External validity

The results hold for this sample of OpenAlex works that match the project's AI definition, with English abstracts, from 2019 to 2025. They may not transfer to other databases, other definitions of AI, non-English research, or full texts.
