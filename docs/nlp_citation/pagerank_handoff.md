# PageRank handoff for Kaung

Dataset `atlas-nlp-citation-v1.0`. Proposed GitHub tag `data-nlp-citation-v1.0`. The archive and sidecar are `atlas-nlp-citation-v1.0.zip` and `atlas-nlp-citation-v1.0.zip.sha256`.

## Install and verify

Once the maintainer publishes the release, download both assets from the same tag. Keep their filenames and place them in the same directory. From the repository root, using Python 3.11 or later:

```bash
python -m pip install -r requirements.txt
python -m src.nlp_citation.release install path/to/atlas-nlp-citation-v1.0.zip
python -m src.nlp_citation.dataset verify
```

The installer checks the outer ZIP SHA‑256, member paths, ZIP CRC and every file hash before installing into `data/processed/atlas-nlp-citation-v1.0/`. It refuses to overwrite an existing dataset. For a scratch copy pass `--destination path/to/scratch/atlas-nlp-citation-v1.0` to the install command. Release distributions include [the data dictionary](DATA_DICTIONARY.md). The same source guide is at `docs/nlp_citation/data_dictionary.md` in the repository.

## Run the existing code

Run the strict historical graph using both historical files so exported top papers and scores are restricted to the historical inputs.

```bash
python team/03_pagerank/src/pagerank_pipeline.py --graph custom --name nlp_census_2023 --nodes data/processed/atlas-nlp-citation-v1.0/historical_nodes.csv --edges data/processed/atlas-nlp-citation-v1.0/historical_edges.csv --cutoff 2023-12-31 --output-dir dist/pagerank-nlp-2023
```

For structural diagnostics over all collected years, append `--stats-only` to this run:

```bash
python team/03_pagerank/src/pagerank_pipeline.py --graph custom --name nlp_census --nodes data/processed/atlas-nlp-citation-v1.0/nodes.csv --edges data/processed/atlas-nlp-citation-v1.0/edges.csv --output-dir dist/pagerank-nlp-full
```

The custom loader consumes `paper_id`, `year`, `publication_date` and the two edge endpoints. The existing pipeline's custom-run summary reads the original 20k manifest from the repository. Record the **NLP dataset version and input hashes** from the NLP manifest when reporting secondary results and keep the original dataset manifest in its established location.

## Evaluate the rankings

1. Use the same historical node set, graph policy and tie handling for PageRank and in-degree. Record the damping factor, graph variant and dataset input hashes.
2. Derive outcomes from `heldout_reference_edges.csv`. Count distinct 2024–2025 citing works per historical `cited_paper_id`. Left-join outcomes to the complete historical node set, using zero when no held-out citation is observed.
3. Compare the two historical rankings with the same held-out outcome and report the number of eligible nodes and the number with at least one observed future citation. Choose ranking metrics and top-k cutoffs before inspecting the comparison. Use `paper_id` to join `papers.csv` for titles and publication years.
4. Report coverage, sensitivity to chronology treatment and to the 2019 left boundary. Use only the historical edges for historical features. The present-day citation count is descriptive.
5. Report top papers and figures as scoped results for the selected publication and topic filters. The historical snapshot is reconstructed from today's records. Present-day topic assignments, uneven indexing and citation lags can affect the evaluation.

The dataset release supplies inputs, integrity metadata and structural graph counts. Kaung owns PageRank and in-degree scoring, evaluation, sensitivity analysis and publication-ready ranking interpretation.

