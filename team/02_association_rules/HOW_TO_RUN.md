# How to Run the Apriori Analysis (Team 2)

This document explains how I ran the Apriori part of the **AI Research Atlas** project. I used VS Code on macOS, but the same Python commands can also be used in other environments with small changes.

The code is in `team/02_association_rules/`. It only reads the shared dataset and saves its own results. It does not modify the original data files.

## 1. Prepare the Python environment

Open a terminal in the **root folder of the repository** and run:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

The project uses `pandas`, `numpy`, `matplotlib`, and `pytest`. The Apriori code does not require `mlxtend`.

If you use Windows, the virtual environment activation command is different.

## 2. Test with the small dataset first

The GitHub source code includes a sample of 700 papers. This is useful for checking whether the code runs correctly before using the full dataset.

```bash
python team/02_association_rules/src/apriori_pipeline.py --dataset pilot_700
python -m pytest team/02_association_rules/tests -q
```

The generated files will be saved in:

```text
team/02_association_rules/results/pilot_700/
```

I used the small dataset mainly to check the program. Its results should not be used as the final project findings.

## 3. Install the full dataset (20,006 papers)

Download `atlas-v1.0-20k.zip` from the **GitHub Releases** page of AI Research Atlas. The repository source ZIP alone does not include all of the main data files.

After downloading, install and verify the dataset:

```bash
python -m src.shared.dataset_archive install ~/Downloads/atlas-v1.0-20k.zip
python -m src.shared.dataset_comparison --verify
```

Change `~/Downloads/` if the ZIP file is stored in another folder. Do not edit or recreate the shared dataset.

## 4. Run the main analysis

I separated Topics and Keywords because they represent different types of labels.

**Step 1 — Topics (main experiment):**

```bash
python team/02_association_rules/src/apriori_pipeline.py --dataset main --label-source topics
```

**Step 2 — Keywords (additional experiment):**

```bash
python team/02_association_rules/src/apriori_pipeline.py --dataset main --label-source keywords
```

Results are saved to:

| Experiment | Output folder |
|---|---|
| Topics | `team/02_association_rules/results/` |
| Keywords | `team/02_association_rules/results/keywords/` |

## 5. What the program does

I followed these steps to organize the analysis:

1. **Make transactions:** Treat one paper as one transaction and collect its unique labels using `paper_id`.
2. **Separate labels:** Use `primary_topic` and `topic` for Topics, and `keyword` for Keywords.
3. **Find rules:** Use 2019–2023 papers to run Apriori and calculate Support, Confidence, and Lift.
4. **Check the settings:** Run the algorithm with different Minimum Support values to see how the number of rules changes.
5. **Validate:** Recalculate the existing rules on 2024–2025 papers without changing the selected settings.
6. **Compare with random data:** Randomize label connections while keeping the number of labels per paper and the overall frequency of each label.
7. **Look at yearly changes:** Compare percentages within each year, not raw counts of sampled papers.

The measures are:

- **Support:** The proportion of papers containing both A and B.
- **Confidence (A → B):** The proportion of papers containing B among papers containing A.
- **Lift (A → B):** Confidence divided by the overall proportion of papers containing B.

### Settings used in the report

| Setting | Topics | Keywords |
|---|---:|---:|
| Minimum Support | `0.005` | `0.001` |
| Minimum Confidence | `0.4` | `0.4` |
| Minimum Lift | `1.0` | `1.0` |
| Maximum itemset size | `3` | `3` |
| Random seed | `42` | `42` |

For the sensitivity analysis, I used Support values of `0.0025, 0.005, 0.01` for Topics and `0.0005, 0.001, 0.002` for Keywords. The random comparison was repeated three times.

The values can also be changed when running the program. For example:

```bash
python team/02_association_rules/src/apriori_pipeline.py --dataset main \
  --min-support 0.01 --min-confidence 0.5 --min-lift 1.2 \
  --support-values 0.0025,0.005,0.01 --seed 42
```

When comparing experiments, choose the settings using the discovery data. The 2024–2025 data should not be used repeatedly to improve the thresholds.

## 6. Check the output files

| File | What I used it for |
|---|---|
| `frequent_itemsets.csv` | Check frequent combinations and their Support |
| `association_rules.csv` | Check the discovered association rules |
| `min_support_sensitivity.csv` | Compare the results with different Support thresholds |
| `temporal_rule_validation.csv` | See whether each rule still meets the thresholds in 2024–2025 |
| `baseline_comparison.csv` | Compare actual rules with randomized results |
| `yearly_rule_trends.csv` | Check rule metrics by publication year |
| `support_confidence_scatter.png` | View Support and Confidence together |
| `rule_network.png` | View connections between rules |
| `min_support_sensitivity.png` | See how the number of rules changes |
| `rule_persistence.png` | Compare discovery and validation Support |
| `yearly_rule_support.png` | See yearly Support trends |
| `run_summary.json` | Check the settings, dataset version, seed, and input hashes |

## 7. Results I obtained

### Small dataset (pilot test only)

With 700 papers, the program used 500 papers from 2019–2023 for rule discovery and 200 papers from 2024–2025 for validation.

- 242 frequent itemsets and 120 association rules
- 64 of 120 rules still met the thresholds on the validation data (53.3%)
- Randomized rule counts in three tests: 3, 2, and 2

These are program test results, **not the final results**.

### Full dataset (report results)

| Result | Topics | Keywords |
|---|---:|---:|
| Frequent itemsets | 219 | 920 |
| Association rules | 78 | 47 |
| Rules meeting thresholds in 2024–2025 | 58 | 19 |
| Retained ratio | 74.36% | 40.43% |

The detailed explanation is in `APRIORI_REPORT.md`.

## 8. Points to remember

- OpenAlex assigns exactly three Topics to each paper. Some associations may reflect its classification rules.
- Current OpenAlex labels were also applied to older papers.
- Every year has 2,858 sampled papers. These sample counts cannot show the growth of all AI research; population tables are needed for that.
- Association does not mean causation.
- The retained ratio is not a prediction accuracy score.
- Three randomized experiments are not enough to prove statistical significance.

## 9. GitHub workflow

For team collaboration, I used the `feature/apriori` branch and kept the changes within my team's folder.

```bash
git checkout -b feature/apriori
git add team/02_association_rules/
git commit -m "Implement Apriori association rules and temporal validation"
git push -u origin feature/apriori
```

After pushing, open a Pull Request for the team to review. Be careful with `git add .` because it may include files from other team members or shared datasets.

**Current status:** The analysis and local tests are finished. The GitHub Pull Request and course submission have not yet been completed.
