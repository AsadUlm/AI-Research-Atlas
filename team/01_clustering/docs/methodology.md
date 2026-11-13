# Methodology: K-Means Clustering of AI Publications

*Report-ready text for the AI Research Atlas final report (Team Member 1). Numbers quoted here are design settings; measured results are in `results_and_discussion.md`.*

## 1. Research objective

The K-Means component asks whether AI publications from 2019–2025 can be grouped into coherent research areas from their text alone (RQ1), how the number of clusters, the text representation and the initialisation affect quality and stability (RQ2), how the distribution of the discovered clusters changes over time (RQ3), and whether clusters learned from earlier papers still describe papers from 2024–2025 (RQ4). Clustering is unsupervised and descriptive: clusters are groupings of similar texts, not established scientific disciplines, and no result below is a classification accuracy or a forecast.

## 2. Data and text selection

The input is the frozen OpenAlex dataset `atlas-v1.0-20k`: 20,006 AI papers, 2,858 per publication year from 2019 to 2025, sampled by the shared data pipeline. Clustering uses `clustering_documents.csv`, which holds the 14,990 papers with a title and a usable abstract (`abstract_status = ok`). The other 5,016 papers have no abstract, or a placeholder, very short, non-English or non-Latin abstract; they receive no cluster, and no text is invented for them. Both input files are checked against the SHA-256 hashes in `dataset_manifest.json` before every run.

Before modelling, every document is measured and flagged for review if it is unusually long (over 500 words), has more than 5% non-Latin letters, has fewer than 15% common English words, or is a later copy of the same work under another OpenAlex ID (identical normalised title and first 25 abstract words). **No document is excluded.** Instead, the final configuration is refitted without the flagged documents as a sensitivity check.

OpenAlex topics, citation counts, publication years and paper IDs are never model inputs. Topics are used only to help interpret clusters, citation counts are not used at all, and years define the chronological split and the trend analysis.

## 3. Text representation

Two texts are compared:

- **Title + abstract** (primary): the shared `combined_text` field, where the title and abstract are joined and URLs removed by the shared preprocessing.
- **Title only**: the `title` field.

Each text is lowercased, and LaTeX commands such as `\mathcal` and `\textit` are removed. Tokens are runs of at least two letters or digits beginning with a letter, optionally followed by a hyphenated number, so that terms such as `gpt-4`, `covid-19`, `yolov5`, `word2vec`, `llm` and `nlp` survive. Tokens of digits followed by letters (`3d`, `5g`) are kept, and pure numbers are dropped. No stemming or lemmatisation is applied, so that centroid terms stay readable and technical terms are not merged.

Stop words are scikit-learn's English list plus 21 academic boilerplate words (for example *paper*, *proposed*, *results*, *method*, *based*, *using*, *novel*). These words had the highest document frequencies in the training years (*based* 54%, *paper* 45%, *results* 40%) and describe the act of writing rather than the topic.

**TF-IDF.** Documents are represented by scikit-learn's `TfidfVectorizer` with unigrams and bigrams (`ngram_range=(1, 2)`), `min_df=3` (a term must appear in at least three documents), `max_df=0.90`, at most 20,000 features (the most frequent terms), sublinear term frequency (`1 + log tf`), smoothed IDF and L2 row normalisation. With the boilerplate list applied, no term reaches 90% document frequency, so `max_df` is kept only as a safeguard. The cap of 20,000 features keeps the most frequent terms; how many terms it removes is reported for each run. A third, controlled representation uses **raw term counts** (no IDF, no sublinear scaling, still L2-normalised) to test the contribution of IDF weighting.

Matrices are kept sparse throughout. No dimensionality reduction (SVD, PCA, t-SNE or UMAP) is applied.

## 4. K-Means

K-Means partitions *n* document vectors **x**ᵢ into *K* clusters by minimising the within-cluster sum of squared Euclidean distances (inertia):

J = Σᵢ ‖**x**ᵢ − **μ**₍c(i)₎‖²

Lloyd's algorithm alternates two steps: (1) assign every document to its nearest centroid; (2) move every centroid to the mean of its assigned documents. Each step can only lower *J*, so the algorithm converges to a local minimum. The result depends on the starting centroids, so k-means++ initialisation (well-spread starting centroids) is used with several restarts, keeping the solution with the lowest inertia. Because TF-IDF rows have unit length, ‖**x** − **μ**‖² = 1 − 2 **x**·**μ** + ‖**μ**‖², so assigning a document to its nearest centroid is closely related to choosing the centroid with the highest cosine similarity.

The implementation is scikit-learn's `KMeans` (Lloyd algorithm) with these settings:

| Setting | Value |
|---|---|
| Number of clusters K | 5, 8, 10, 12, 15, 20, 25, 30 (selection grid) |
| Initialisation | k-means++ |
| Restarts (`n_init`) | 10 per run, keeping the lowest inertia |
| Random seeds | 42, 123, 2026, 7, 99 (one run per seed) |
| Maximum iterations | 300 |
| Convergence tolerance | 1e-4 (relative centroid shift) |
| Final model seed | 42 |

The number of iterations, inertia, convergence and runtime are recorded for every run. After fitting, cluster IDs are renumbered by size in the development period (0 = largest), and the centroids are reordered to match, so that IDs are deterministic and stable across reports.

## 5. Training procedure and chronological split

| Period | Years | Role |
|---|---|---|
| Training | 2019–2022 | Fit vectorizer and K-Means during model selection |
| Validation | 2023 | Score candidate settings (silhouette, seed stability, topic NMI) |
| Development | 2019–2023 | Refit the selected configuration (final model) |
| Held-out | 2024–2025 | Transformed and assigned by the frozen model only |

The vocabulary and IDF weights are always learned from the permitted fitting years and only *applied* to later texts. K, the representation and every threshold are chosen without the held-out years. The final model is fitted once on 2019–2023 and then frozen: the same centroids assign papers from every year, so a cluster ID means the same thing in 2019 and in 2025. This is a **retrospective** temporal evaluation using metadata as it exists in OpenAlex today, not a historical forecast.

## 6. Cluster interpretation

For each final cluster the pipeline reports:

- size and share of all clustered documents, split by period;
- the 15 highest-weight centroid terms;
- five **representative papers**: the development-period papers with the highest cosine similarity to the centroid. Citation counts play no part in this choice;
- three papers **farthest from the centroid**, to show mixed or unusual members;
- the five most common OpenAlex primary topics, used as external context only;
- the mix of publication types.

Suggested cluster names are drafted from these tables and stored in `config/cluster_labels.json` with the fingerprint of the model they describe. They are interpretations that **require human review**. If the model changes, the fingerprint no longer matches and the names are not used.

## 7. Trend analysis

Cluster shares are computed within each year as the share of that year's clustered documents, with 95% Wilson intervals. Change is described by the least-squares slope of the share across years, the first-to-last-year difference, and the difference between the held-out and development periods (95% normal-approximation interval). A chi-square test of homogeneity (cluster × year) with Cramér's V, and the Jensen–Shannon divergence between the two periods tested against a permutation null (period labels shuffled 1,000 times), summarise the overall shift.

Because every year contributes the same number of sampled papers by design, and only text-eligible papers are clustered, these shares describe the composition of the text-eligible sample. They do not measure publication growth: statements about growth use the OpenAlex population counts in `results/tables/population_by_year.csv`. `sampling_weight` is constant within a year, so it does not change within-year shares; it is used only for pooled 2019–2025 shares, under the stated assumption that text-eligible papers represent the text-eligible population of their year.

## 8. Generative AI disclosure

Code, tests, notebooks and documentation in this workspace were drafted with Claude Code (Anthropic) under the direction of Team Member 1. All numbers come from executing the code on the dataset. Cluster names are AI-drafted interpretations marked for human review. The team remains responsible for checking all content.
