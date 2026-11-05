# Data Dictionary

All shared datasets are created by `src/shared/preprocessing.py` from the raw files in `data/raw/`. Paths below are the main dataset, version `atlas-v1.0-20k`. Older versions use the same schema, in `data/processed/sample_5k/` and `data/processed/pilot_700/`.

## Conventions

| Item | Convention |
|---|---|
| Encoding | UTF-8 CSV with a header row |
| Work IDs | Short OpenAlex form, `W` plus digits, such as `W3121830390` |
| Topic IDs | Short OpenAlex form, `T` plus digits, such as `T10191` |
| Keyword IDs | Full OpenAlex URL, as returned by the API |
| Missing text | Empty cell |
| Missing list | `[]` |
| List columns | JSON array stored as a string |
| Booleans | `True` or `False` |

Load files with `keep_default_na=False`. Otherwise pandas turns empty cells into NaN, and a title or label that reads "None" or "NA" could be lost.

```python
import pandas as pd
from src.shared.preprocessing import parse_list

papers = pd.read_csv("data/processed/papers.csv", keep_default_na=False)
papers["keywords"] = papers["keywords"].map(parse_list)
```

## Which dataset to use

| File | Pilot rows | 5k rows | Main rows | Use |
|---|---:|---:|---:|---|
| `papers.csv` | 700 | 5,005 | 20,006 | Master table with one row per paper. Nothing is filtered out. |
| `paper_topics.csv` | 6,613 | 47,664 | 190,472 | Input for Apriori |
| `citation_edges.csv` | 16,863 | 117,365 | 471,104 | Reference list of each sampled paper |
| `clustering_documents.csv` | 525 | 3,725 | 14,990 | Input for K-Means |
| `preprocessing_report.json` | n/a | n/a | n/a | Counts, processing time and any record-level issues |
| `dataset_manifest.json` | n/a | n/a | n/a | Version, definition fingerprint, hashes and row counts |

**Compatibility.** Paper IDs are unchanged OpenAlex IDs, and a paper keeps the same ID in every version. Existing columns kept their names and meanings, so code written for the pilot still runs. The only additions are the two columns at the end of `papers.csv` and the `non_english` status.

## papers.csv

One row per unique paper. Every record with a valid ID is kept.

| Column | Type | Missing | Description |
|---|---|---|---|
| `paper_id` | string | never | Unique work ID |
| `title` | string | empty | Cleaned title |
| `year` | integer | never | OpenAlex `publication_year` |
| `publication_date` | string | empty | `YYYY-MM-DD` |
| `abstract` | string | empty | Reconstructed and cleaned abstract |
| `keywords` | JSON list | `[]` | OpenAlex keyword names, unaltered |
| `topics` | JSON list | `[]` | OpenAlex topic names, including the primary topic |
| `primary_topic` | string | empty | Primary topic name |
| `cited_by_count` | integer | never | Total citations **on the collection date** |
| `primary_topic_id` | string | empty | Primary topic ID |
| `topic_ids` | JSON list | `[]` | Topic IDs, in the same order as `topics` |
| `keyword_ids` | JSON list | `[]` | Keyword IDs, in the same order as `keywords` |
| `publication_type` | string | empty | OpenAlex `type`, such as `article` |
| `language` | string | empty | OpenAlex `language` |
| `doi` | string | empty | DOI URL |
| `referenced_works_count` | integer | 0 | Number of references listed |
| `abstract_word_count` | integer | 0 | Words in `abstract` |
| `abstract_status` | string | never | See below |
| `clustering_eligible` | boolean | never | Has a title and an `ok` abstract |
| `sampling_stage` | string | never | `pilot`, `expansion_5k` or `expansion_20k`. Not in the frozen pilot files. |
| `sampling_weight` | float | never | Population works represented by this paper in its year. Not in the frozen pilot files. |

The first nine columns are the required project schema. The rest preserve identifiers, quality flags and provenance.

Use `sampling_weight` for estimates across years: a weighted mean is `(value * weight).sum() / weight.sum()`. Unweighted averages over-represent early years. See `docs/data_collection.md`.

### abstract_status

| Value | Meaning | Main rows |
|---|---|---:|
| `ok` | Usable | 14,990 |
| `missing` | No abstract in OpenAlex | 4,603 |
| `placeholder` | Short text that is a citation or notice, not an abstract | 137 |
| `non_latin` | Under 80% Latin letters | 120 |
| `too_short` | Under 30 words | 115 |
| `non_english` | Under 10% common English words | 41 |

The abstract text is still kept in `papers.csv` in every case.

**These checks are imperfect.** They use patterns and simple word counts. About 4 of the 41 `non_english` rows are English lists or notices rather than foreign text, and at least one Indonesian abstract passes as `ok`. A few `ok` rows are not real abstracts, such as a dataset changelog of about 900 words. The frozen pilot predates `non_english`, so 3 of its papers are `ok` there and `non_english` in later versions.

## paper_topics.csv

One row per paper-label association.

| Column | Type | Description |
|---|---|---|
| `paper_id` | string | Links to `papers.csv` |
| `year` | integer | Publication year |
| `topic` | string | Label text, unaltered |
| `topic_source` | string | `keyword`, `topic` or `primary_topic` |

A topic is never listed twice for one paper: the primary topic appears as `primary_topic`, and the others as `topic`. To get all OpenAlex topics, select both values.

Keywords and topics are different systems and must not be merged without a stated reason. A keyword with the same text as a topic stays a separate row.

## citation_edges.csv

One row per directed reference: `citing paper -> cited paper`.

| Column | Type | Description |
|---|---|---|
| `citing_paper_id` | string | The paper that lists the reference. Always in the sample. |
| `cited_paper_id` | string | The paper being referenced. May be outside the sample. |
| `cited_paper_in_sample` | boolean | True if the cited paper is in `papers.csv` |

A repeated reference within one paper becomes one edge. Self-citations are kept if present. Papers with no listed references have no rows here.

This file is the sampled papers' reference lists, and it is not a usable citation graph: only 0.6% of references link two sampled papers. See `docs/citation_feasibility.md`.

## clustering_documents.csv

The subset of papers where `clustering_eligible` is true. It contains no vectors or model output.

| Column | Type | Description |
|---|---|---|
| `paper_id` | string | Links to `papers.csv` |
| `year` | integer | Publication year |
| `title` | string | Cleaned title |
| `abstract` | string | Cleaned abstract |
| `combined_text` | string | Title and abstract joined, with URLs removed |

## Raw data

| File | Contents |
|---|---|
| `data/raw/openalex_pilot.jsonl` | One unmodified API record per line. Abstracts are in `abstract_inverted_index`. |
| `data/raw/openalex_expansion_5k.jsonl` | Papers added by the 5k stage. Not tracked by Git. |
| `data/raw/openalex_expansion_20k.jsonl` | Papers added by the 20k stage. Not tracked by Git. |
| `data/raw/*_metadata.json` | Filters, every seed and draw, per-year counts, timestamps, raw file hashes and API usage |
| `data/raw/citation_feasibility/` | Records from the citation test. Not tracked by Git. |
| `data/raw/cache/` | Local API cache, not tracked by Git |

Treat raw JSONL files as read-only.

## Population tables

OpenAlex counts on 2026-11-05, in `results/tables/`. These are population counts, not sample estimates.

| File | One row per | Key columns |
|---|---|---|
| `population_by_year.csv` | Year | `population_definition`, `population_all_fields`, `share_of_all_fields`, `abstract_share`, `references_share` |
| `population_by_area_year.csv` | Area and year | `population` |
| `population_by_topic_year.csv` | Allow-listed topic and year | `population` |
| `population_by_type_year.csv` | Publication type and year | `population` |
| `topic_sample_vs_population.csv` | Topic and year | `population_share`, `sample_share` |
