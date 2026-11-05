## AI Research Atlas dataset `atlas-v1.0-20k`

20,006 unique OpenAlex papers on AI, 2019–2025, with 2,858 per year. Collected on 2026-11-05 under a fixed 60-topic definition. Ajou University SCE331 Data Mining.

**Files**

| File | Purpose |
|---|---|
| `atlas-v1.0-20k.zip` | The dataset, 31 MB |
| `atlas-v1.0-20k.zip.sha256` | Checksum for the ZIP |

**SHA-256 of the ZIP:** `25b5e0c6e48c977535d6e52ffbd4bdf6ff87674048316d40e0002438560cc583`

**Install**

```bash
sha256sum -c atlas-v1.0-20k.zip.sha256
python -m src.shared.dataset_archive install atlas-v1.0-20k.zip
python -m src.shared.dataset_comparison --verify
```

**Contents:** the four shared CSVs (`papers`, `paper_topics`, `citation_edges`, `clustering_documents`), a 5,005-paper subset, two small citation test graphs, OpenAlex population tables, collection metadata, the manifest and the data dictionary. Raw API records are not included.

**Notes**

- Do not collect the data again. A new collection returns different papers.
- Equal yearly sample sizes cannot show growth. Use the population tables, or `sampling_weight`.
- The main sample cannot support PageRank. See `docs/citation_feasibility.md`.
- Data comes from [OpenAlex](https://openalex.org), which states it is released under CC0.
