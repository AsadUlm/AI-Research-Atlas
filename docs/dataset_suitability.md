# Dataset Suitability Assessment

Can the datasets support K-Means, Apriori, temporal trend analysis and PageRank? All numbers come from data collected on 2026-11-05 (`results/tables/dataset_comparison.csv`) and describe samples, not AI research as a whole. **No algorithm was run.** These are readiness checks.

| Method | Pilot (700) | 5k | Main (20k) | Main reason at 20k |
|---|---|---|---|---|
| K-Means | Prototype only | Good for development | **Ready** | 14,990 usable documents, with about 2,000 per year |
| Apriori, topics | Prototype only | Usable | **Ready** | 104 topic pairs at 0.5% support or more |
| Apriori, keywords | Not usable | Thin | **Low support only** | 145 pairs at 0.1% support, and none at 0.5% |
| Temporal trends | Not usable | Thin | **Ready, with care** | Population tables, plus yearly shares within ±1.8 points |
| PageRank | Not suitable | Not suitable | **Not suitable** | 83.4% of papers isolated. Needs a separate collection. |

## Comparison of the three datasets

| Measure | Pilot 700 | 5k | Main 20k |
|---|---:|---:|---:|
| Papers | 700 | 5,005 | 20,006 |
| Papers per year | 100 | 715 | 2,858 |
| Duplicate IDs | 0 | 0 | 0 |
| Missing abstracts | 23.0% | 23.5% | 23.0% |
| Missing keywords | 0.00% | 0.16% | 0.13% |
| Usable documents | 525 | 3,725 | 14,990 |
| Usable share | 75.0% | 74.4% | 74.9% |
| Smallest usable year | 66 | 482 | 1,974 |
| Median document length, words | 177 | 177 | 176 |
| Terms in 5+ documents | 1,982 | 6,406 | 12,803 |
| Matrix density | 1.95% | 0.77% | 0.39% |
| Unique keywords | 3,315 | 15,699 | 40,873 |
| Keywords seen once | 83.8% | 73.1% | 63.6% |
| Keyword pairs in 5+ papers | 0 | 240 | 2,748 |
| Keyword pairs in 0.1%+ of papers | 155 | 240 | 145 |
| Topic pairs in 5+ papers | 72 | 581 | 1,722 |
| Topic pairs in 0.5%+ of papers | 101 | 104 | 104 |
| Topic pairs in 1%+ of papers | 48 | 26 | 27 |
| Held-out topic pairs in 5+ papers | 13 | 190 | 652 |
| Held-out keyword pairs in 5+ papers | 0 | 43 | 490 |
| Primary topics with 30+ papers every year | 0 | 1 | 22 |
| Keywords with 10+ papers every year | 0 | 4 | 82 |
| Yearly margin of error on a 50% share | ±9.8 pts | ±3.7 pts | ±1.8 pts |
| Citation references | 16,863 | 117,365 | 471,104 |
| Internal citation edges | 1 | 161 | 2,628 |
| Isolated papers | 99.7% | 95.3% | 83.4% |
| Largest internal component | 2 | 57 | 1,044 |
| CSV size | 3.5 MB | 24.7 MB | 99.3 MB |

The pilot's relative pair counts use a floor of 2 papers. Its 0.1% threshold is therefore 2 papers, against 20 at 20k, so that row is not like for like.

Quality rates hold steady across sizes, which is what a stable sampling process should show. Missing abstracts, usable share and document length barely move.

**Processing is not a constraint.** The 20k dataset builds in about 17 seconds and validates in about 13 on a laptop.

## K-Means

| Check | Main 20k |
|---|---:|
| Documents with usable text | 14,990 of 20,006 (74.9%) |
| Usable documents per year | 1,974 to 2,268 |
| Median document length | 176 words |
| Middle 90% of lengths | 97 to 279 words |
| Vocabulary, all terms | 58,980 |
| Terms in at least 5 documents | 12,803 |
| Terms in 2 documents up to 50% of documents | 23,757 |
| Density at that vocabulary | 0.39% |

**The larger dataset changes what is possible.** At 700 papers, K-Means could only test code. At 20k it can support research findings, a much wider range of K, and clustering within a single year or period. Density falls as vocabulary grows, so the document-frequency limits need tuning.

Points to watch:

- **Usable text is not evenly spread.** 89.4% of preprints qualify, but 77.9% of conference papers, 71.0% of articles and 44.8% of book chapters. Clusters will under-represent book chapters.
- **Abstracts are not always abstracts.** A few long `ok` rows are other text, such as a dataset changelog. Consider reviewing documents over about 500 words.
- **Some text has LaTeX.** Tokens such as `mathcal` may need removing.
- **Unweighted clusters over-represent early years,** because each year contributes equally. Cluster sizes describe the sample.

## Apriori

| Check | Keywords | Topics |
|---|---:|---:|
| Transactions | 19,979 | 20,006 |
| Mean labels per paper | 6.53 | 3.00 |
| Unique labels | 40,873 | 1,269 |
| Labels seen once | 63.6% | 32.5% |
| Labels in 1%+ of papers | 28 | 67 |
| Labels in 5%+ of papers | 0 | 7 |
| Pairs in 5+ papers | 2,748 | 1,722 |
| Pairs in 0.1%+ of papers | 145 | 490 |
| Pairs in 0.5%+ of papers | **0** | 104 |
| Pairs in 1%+ of papers | 0 | 27 |

**Topics are ready.** The count of pairs at 0.5% support held at 101, 104 and 104 across the three sizes. This suggests they are real structure, and not an effect of size.

**Keywords are usable only at low support.** Larger data helped: no keyword pair reached 5 papers in the pilot, and 2,748 do now. But no pair reaches 0.5% support, so keyword rules need minimum support around 0.1% (20 papers). Six variant groups exist, such as *dynamic model* and *dynamics model*, and they are too few to matter much.

**Temporal evaluation is now workable.**

| Period | Papers | Keyword pairs in 5+ papers | Topic pairs in 5+ papers |
|---|---:|---:|---:|
| 2019–2023 discovery | 14,290 | 1,520 | 1,353 |
| 2024–2025 held-out | 5,716 | 490 | 652 |

Points to watch:

- **Every paper has exactly 3 topics,** because OpenAlex lists the top 3. Topic-only itemsets cannot exceed size 3, and a frequent pair may show that two topics are close in the taxonomy, not that a paper combines two research areas.
- **Keyword counts drift,** from 6.18 per paper in 2019 to 7.03 in 2025, so support is not directly comparable across years.
- **The discovery period is 2.5 times larger,** so compare rates and not raw counts.

Keywords exist even for papers with no abstract, and each has a `score`, so they appear to be machine-assigned. This is an inference from the data and should be confirmed before the report states it.

## Temporal trend analysis

Two sources answer different questions.

**Population tables** give counts for each year, topic, area and type. They have no sampling error, so they are the first choice for growth. Sample counts must not be used for growth, because they are equal by design.

**Sample shares within a year** suit what the population tables cannot show, such as which keywords appear or how topics co-occur.

| Share of a year's papers | 95% margin of error at 2,858 papers |
|---|---:|
| 50% | ±1.83 points |
| 5% | ±0.80 points |
| 1% | ±0.36 points |

22 primary topics have 30 or more papers in every year, and 82 keywords have 10 or more. Rarer labels will give noisy yearly shares.

Points to watch:

- **Reach falls over time.** The same definition captures 47% of large language model matches in 2025 and 71% in 2021. See `docs/ai_definition_review.md`.
- **Labels are current.** A topic on a 2019 paper was assigned recently, which limits claims about when a term or topic emerged.
- **Population counts measure OpenAlex.** They include indexing and classification effects.
- **Recent years are less complete,** with 64.4% of 2025 works listing references, against 80.7% of 2019 works.

## PageRank

**Expanding the random sample does not solve this.** The sample grew 29 times and internal edges rose from 1 to 2,628, but 83.4% of papers remain isolated and only 0.6% of references stay inside the sample. Random node sampling removes most edges by nature.

Bounded tests of citation-focused collection were run, and they show a practical route: a census of one area, at about 2,554 credits. See [citation_feasibility.md](citation_feasibility.md).

## Overall limitations

- Equal per-year sampling cannot be used to claim growth.
- Topics, keywords and citation counts reflect the collection date.
- The AI definition is a team decision with documented gaps. See `docs/ai_definition_review.md`.
- 25% of papers have no usable text, and this is uneven by publication type.
