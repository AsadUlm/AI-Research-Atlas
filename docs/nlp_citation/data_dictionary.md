# atlas-nlp-citation-v1.0 data dictionary

The collection is a live traversal of the OpenAlex works cursor for the union of 11 selected topics and years 2019–2025. Read the exact query from `dataset_manifest.json`. The English-language, work-type and non-retraction criteria are the historical project definition. Work IDs are OpenAlex W identifiers. The primary graph joins eligible citing and cited IDs. Its edges point from the citing work to the cited work.

## Node and work tables

- `nodes.csv` holds one row per canonical `paper_id`, its integer `year` and ISO `publication_date`. The full graph includes isolates. `historical_nodes.csv` contains only nodes with a known publication date on or before 2023-12-31.
- `papers.csv` adds the full `openalex_id` URL, title, cleaned reconstructed abstract, publication type, language, DOI, primary topic ID and name, abstract availability and quality flags, and `clustering_eligible` under the existing Atlas preprocessing. `present_day_cited_by_count` is descriptive. `openalex_referenced_works_count` is the provider field. The stored reference list can disagree with that summary. `reference_list_available` distinguishes a missing list from a returned empty list. `is_retracted` must be false and `source_updated_date` comes from OpenAlex.
- `topic_memberships.csv` holds one unique `paper_id,topic_id` per selected assignment. For duplicate source observations, it preserves the union of selected memberships. `is_primary` compares the topic with the primary topic of the canonical source record. The canonical record is the first occurrence in the saved cursor chain.
- `source_works.jsonl.gz` contains all source observations with selected provider fields, untouched raw reference lists, page number and retrieval time in UTC. Rows are grouped by canonical short work ID. The first row in each group has `canonical_observation=true`. Subsequent rows document repeated IDs in the live traversal. Derive paper metadata and edges from the canonical record. Later observations can change references and are preserved for audit.
- Missing optional scalar values are blank in CSV. The files use UTF-8 with headers. Load free text with `keep_default_na=False` in pandas.

## Citation tables

All three tables have `citing_paper_id,cited_paper_id,citing_year,cited_year,citing_publication_date,cited_publication_date,chronology`. The pair is unique. Nodes published after the cutoff can appear only in the full graph or as sources of evaluation outcomes.

| File | Eligible edges |
|---|---|
| `edges.csv` | References between two primary-graph nodes, including flagged chronology inconsistencies |
| `historical_edges.csv` | Both dates known, both on or before 2023-12-31, with a cited date no later than the citing date |
| `heldout_reference_edges.csv` | Dated 2024–2025 sources citing dated nodes from the historical node table |

`chronology` is `consistent`, `inverted_year`, `inverted_same_year_date` or `unknown_chronology`. The last value describes a same-year edge with one or both dates missing. Full-graph accounting counts raw reference entries as internal, external, duplicate, invalid or a self-loop. External references remain in the source records. A citing work's publication date approximates when its references became available. OpenAlex does not provide a timestamp for each citation event.

## Validation and diagnostics

- `cursor_pages.csv` records each traversed page number, row count, API count, UTC fetch time, cached response SHA-256 and terminal flag. The API count can vary over the run. The SQLite checkpoint retains exact continuation cursors and individual API attempts.
- `collection_report.json` records the observed count range, deduplication, completion, usage and topic intersections. Initial preflight values describe the earlier project pilot. The terminal cursor and verified exports establish the extent of collection. Live-index changes can still affect coverage.
- `graph_statistics.json`, `coverage_by_year.csv` and `degree_distribution.csv` report connectivity, citation accounting, temporal and metadata coverage, and degree counts.
- `validation_report.json` records independent reconciliation of the exported rows against the frozen source. `dataset_manifest.json` records schema, file sizes, hashes and collection provenance. `overlap.json` reports ID intersections available in the local project.

