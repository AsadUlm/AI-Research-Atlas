# Team 2 — Apriori and Trend Analysis

**Course:** SCE331 Data Mining  
**Project:** AI Research Atlas  
**My part:** Association Rules using Apriori  
**Working branch:** `feature/apriori`

## 1. About my part

For this team project, I worked on finding relationships between AI research topics and keywords. I used **Apriori** to find labels that often appear together in the same paper and made association rules using **Support, Confidence, and Lift**.

I also checked whether rules found in older papers were still observed in more recent papers. The program has been implemented and tested using the main dataset of **20,006 papers**.

## 2. Data used

The program reads two shared files:

- `data/processed/papers.csv`: paper information, including publication year
- `data/processed/paper_topics.csv`: paper-label relationships, with 190,472 rows in the main dataset

The `topic_source` column has three types of labels:

| Value | Meaning |
|---|---|
| `primary_topic` | Main Topic of a paper |
| `topic` | Other Topics assigned by OpenAlex |
| `keyword` | Keyword assigned to a paper |

I treated one paper as one **transaction**, using the set of unique labels linked by `paper_id`. Topics (`primary_topic` + `topic`) and Keywords (`keyword`) were analyzed separately because their label distributions are different.

A simple example of building Topic transactions is:

```python
import pandas as pd

labels = pd.read_csv("data/processed/paper_topics.csv", keep_default_na=False)
topics = labels[labels["topic_source"].isin(["primary_topic", "topic"])]
transactions = topics.groupby("paper_id")["topic"].agg(set)
```

The full pipeline also uses `papers.csv` so that papers without labels are included in the total number of transactions.

## 3. How I analyzed the data

I divided the data into two periods:

| Period | Years | Purpose |
|---|---|---|
| Discovery | 2019–2023 | Find frequent itemsets and association rules |
| Validation | 2024–2025 | Check existing rules without adjusting the thresholds |

The main steps were to prepare transactions, run Apriori, generate rules, compare several Minimum Support values, and evaluate the rules on the later period. I also ran three randomized comparisons to check how many rules appear when label connections are shuffled while paper-level label counts and label frequencies are preserved.

The main Topics experiment used Minimum Support **0.5%**, Minimum Confidence **40%**, Minimum Lift **1.0**, and maximum itemset size **3**. Keywords were analyzed with a lower Minimum Support of **0.1%**.

## 4. How to run

Run these commands from the repository root after installing dependencies and the full GitHub Release dataset:

```bash
python -m pip install -r requirements.txt
python -m src.shared.dataset_comparison --verify
python -m pytest team/02_association_rules/tests -q
python team/02_association_rules/src/apriori_pipeline.py --dataset main --label-source topics
python team/02_association_rules/src/apriori_pipeline.py --dataset main --label-source keywords
```

For a quick test using the sample dataset:

```bash
python team/02_association_rules/src/apriori_pipeline.py --dataset pilot_700
```

Please read [`HOW_TO_RUN.md`](HOW_TO_RUN.md) for the dataset installation instructions, parameters, output files, and Git workflow.

## 5. Main results

These results are from the **20,006-paper dataset**, not the smaller test data.

| Result | Topics | Keywords |
|---|---:|---:|
| Frequent itemsets | 219 | 920 |
| Association rules | 78 | 47 |
| Rules still meeting the thresholds in 2024–2025 | 58 | 19 |
| Retained ratio | 74.36% | 40.43% |

One example of the Topic rules was **Topic Modeling → Natural Language Processing Techniques** (Support 6.21%, Confidence 48.98%, Lift 6.09). For Keywords, one example was **collaborative filtering → recommender systems** (Support 0.48%, Confidence 54.84%, Lift 31.86).

The analysis suggests that several Topics appear together consistently across the two periods. However, association rules do not show a cause-and-effect relationship, and the retained ratio should not be called prediction accuracy.

## 6. My folder and output files

- Main code: `src/apriori_pipeline.py`
- Tests: `tests/`
- Optional notebook: `notebooks/Apriori_Analysis.ipynb`
- Topic results: `results/`
- Keyword results: `results/keywords/`
- Korean analysis report: [`APRIORI_REPORT.md`](APRIORI_REPORT.md)

The generated outputs include `frequent_itemsets.csv`, `association_rules.csv`, `temporal_rule_validation.csv`, `baseline_comparison.csv`, `min_support_sensitivity.csv`, and several graphs in PNG format.

## 7. Limitations and status

OpenAlex provides three Topics per paper, so some Topic relationships may be affected by its classification system. Also, current labels are applied to older papers. Since the dataset has exactly 2,858 sampled papers each year, the sample counts cannot be used to calculate the growth of all AI research papers.

I kept the changes within `team/02_association_rules/` and did not edit shared input files.

**Current status:** The Apriori implementation, analysis, and tests on the main dataset are complete. The Pull Request and final submission have not been completed yet.
