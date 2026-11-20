# NLP citation data for PageRank

The proposed release is `atlas-nlp-citation-v1.0` (tag `data-nlp-citation-v1.0`). The full 11-topic cursor traversal is complete. The local release contains 465,175 distinct works from 4,652 cursor pages and 4,855,398 internal edges. The catalog audit found two fewer 2020 works than the live OpenAlex year bucket. The initial [preflight](preflight.json), [pilot manifest](pilot_manifest.json), [graph statistics](pilot_graph_statistics.json) and [overlap](pilot_overlap.json) describe the earlier 200-work development run. [Release notes](release_notes.md) · [PageRank handoff](pagerank_handoff.md) · [Data dictionary](data_dictionary.md)

## Population and design

The 11 topic IDs come from [the original feasibility proposal](../ai_definition_review.md#included-nlp-and-language-models-11-topics-255384-works). Include English-language, non-retracted articles, conference papers, preprints, reviews and book chapters published in 2019–2025 with any selected OpenAlex topic membership. Retain works with missing text or references. Each canonical OpenAlex work ID contributes one node. Preprints and published versions with different OpenAlex IDs remain distinct.

OpenAlex returned the following list counts on 2026-11-19 UTC. CS denotes Computer Science. AI denotes its Artificial Intelligence subfield.

| ID | OpenAlex topic | Field or subfield | Inclusion rationale | Works | Most frequent pilot co-membership |
|---|---|---|---|---:|---|
| T10028 | Topic Modeling | CS / AI | Topic models and a large portion of the language-model literature | 205,817 | T10181 (101/154) |
| T10181 | Natural Language Processing Techniques | CS / AI | Core NLP methods and language processing | 120,866 | T10028 (101/110) |
| T10201 | Speech Recognition and Synthesis | CS / AI | Automatic speech recognition and generation | 70,560 | T10181 (16/23) |
| T10664 | Sentiment Analysis and Opinion Mining | CS / AI | Sentiment and stance on text | 90,761 | T10028 (24/47) |
| T11550 | Text and Document Classification Technologies | CS / AI | Classification of natural-language documents | 41,244 | T10028 (4/7) |
| T11714 | Multimodal Machine Learning Applications | CS / Computer Vision and Pattern Recognition | Text–image models and other multimodal applications, including some outside NLP | 74,790 | T10028 (28/33) |
| T12031 | Speech and dialogue systems | CS / AI | Conversational interfaces and dialogue modeling | 43,196 | T10181 (11/22) |
| T12262 | Hate Speech and Cyberbullying Detection | CS / AI | Natural-language moderation and abusive-language detection | 44,793 | T10664 (19/26) |
| T12380 | Authorship Attribution and Profiling | CS / AI | Stylometry and author identification | 10,197 | T10181 (1/1) |
| T13083 | Advanced Text Analysis Techniques | CS / AI | Computational techniques for text analysis | 20,396 | T10028 (10/10) |
| T13629 | Text Readability and Simplification | Social Sciences / Linguistics and Language | Text transformation, evaluation and accessibility | 6,029 | No pilot members |

Per-topic counts sum to **728,649** and the OR query reports **465,063** works. The surplus 263,586 memberships measures aggregate overlap. In the first 200 works, 160 had multiple selected topics. The last column gives the strongest observed pair count divided by the topic’s pilot membership, independent of topic priority. The first two chronological pages and small denominators limit its usefulness for estimating full-census overlap. The pilot pair table appears in `collection_report.json`. Full-census pair overlap will come from `topic_memberships.csv`. Related groups such as speech recognition and dialogue, or sentiment analysis and hate-speech detection, may share substantial membership.

## API and checkpoint

OpenAlex's free personal account provides $1 per day. Filtered list pages cost $0.0001, or one credit. The approved query uses the supported page size of 100 and a filter of 11 topic IDs with a one-request-per-second limit. The service returns a live index count on each page, and that value can change. [OpenAlex pricing](https://help.openalex.org/access/pricing/) · [Authentication and limits](https://help.openalex.org/api/authentication/) · [Cursor paging](https://help.openalex.org/api/paging/)

The collector verifies the provider tariff, a free-only daily allowance and zero prepaid balance. It leaves 25 free credits for verification, journals each attempt and stops before another collection request would enter the reserve. The quota check, recent response quotas and locally reserved attempts keep the spending guard current. The old 3,000-credit cap applied to the preflight. This continuation uses the verified daily free allowance.

The original count was 465,063 works. At 100 records per page, the original estimate was about 4,652 cursor requests including the terminal page. The earlier pilot preserved two consecutive pages, with 200 distinct works and 17 billed discovery and pilot credits. Its page payloads totalled 904,779 bytes. Extrapolating those two pages gives 2.10 GB of uncompressed payloads. The disk requirement also includes SQLite staging, exports and archive validation copies. At one request per second the cursor has a minimum runtime of about 78 minutes, with request latency, backoff and disk writes adding time.

Page rows and the following cursor are committed atomically after validation. Reusing the same checkpoint avoids repeating successful pages. The process checks fetched checksums and replays the exact saved chain before resuming. If rate limits, network failure or disk availability stop the process, run the same full command when the blocking condition clears. A rejected saved cursor requires diagnosis. Preserve the checkpoint and the provider error in that case.

## Dataset contract

| File | Contents |
|---|---|
| `nodes.csv` and `historical_nodes.csv` | Short IDs, years and dates for all graph nodes and for strictly pre-cutoff nodes, respectively |
| `papers.csv` | Short `paper_id` (W plus digits), canonical `openalex_id`, title, year, ISO publication date, type, language, DOI, primary topic ID/name, reconstructed and cleaned abstract, abstract flags, preprocessing eligibility, present-day citation count, OpenAlex reference count and reference-list flag, source update date |
| `topic_memberships.csv` | One row per `paper_id,topic_id`, with an `is_primary` flag |
| `edges.csv` | Unique internal directed `citing_paper_id → cited_paper_id` pairs and both endpoint years/dates. `chronology` flags year or same-year date inversions and same-year unknown chronology |
| `historical_edges.csv` | Strict 2023-12-31 snapshot edges with both dates known, both endpoints within the cutoff, and non-inverted chronology |
| `heldout_reference_edges.csv` | Dated 2024–2025 sources citing a dated pre-cutoff node, for evaluation |
| `source_works.jsonl.gz` | Selected OpenAlex fields as collected, including every raw reference entry, abstract inverted index, page number and UTC retrieval time. Recreate external-reference accounting from this file |
| `graph_statistics.json`, `coverage_by_year.csv`, `degree_distribution.csv` | Reference accounting, connectivity, degree counts and metadata coverage |
| `collection_report.json`, `overlap.json` | Cursor completion, count variation, credits, topic overlap and joins |
| `cursor_pages.csv`, `validation_report.json` | Checked cursor provenance and independent source-to-export reconciliation |
| `DATA_DICTIONARY.md`, `INSTALL.md` | Packaged schema, verification and PageRank instructions |
| `dataset_manifest.json` | Dataset identity, status, filters, counts, runtime, base Git revision, dirty-worktree source hashes and per-file hashes |

CSV is UTF-8 with headers. Blank values represent missing data. A present empty reference list and a missing reference-list field both produce no outgoing edges. Full internal edges keep publication-date inversions for structural analysis and flag them. Duplicate references, invalid IDs and self-loops are counted and excluded. Isolated and dangling nodes remain in the node table. All source dates describe works. Citation events lack independent timestamps, so publication dates approximate citation availability. The 2023 reconstruction uses present-day OpenAlex topic assignments, records and references. Exclude `present_day_cited_by_count` from historical models.

The preflight pilot had 200 nodes, all from 2019, and 246 internal edges. The 8,797 raw references reconcile as 246 internal plus 8,551 external, with zero duplicates, self-loops or invalid endpoints. There are 57 isolates (28.5%), 71 dangling nodes (35.5%), 60 weak and 197 strong components. The largest weak component has 138 nodes (69%). All works have a title, publication date and references. One lacks an abstract and two lack a DOI. All 246 internal edges enter the strict historical slice. The held-out slice has zero edges because this pilot contains only 2019 works.

In the preflight, of 300 sampled unique-per-source citation incidences leaving the pilot, 263 cited a work published before 2019, 28 resolved to 2019 or later, and 9 were unresolved. The 87.7% observed pre-2019 share applies to this sample of outgoing pilot incidences. Other pilot-external references can lead to works elsewhere in the full census. An optional pre-2019 graph should resolve one hop of cited IDs, select by publication date under a documented deterministic rule, and keep added nodes and matching edges in separate files. Rank sensitivity against the closed census would be needed because entry depends on receiving an incoming citation. The full-corpus catalog audit independently checks year counts and samples up to 1,000 external reference incidences to estimate publication ages within the collected graph boundary.

## Local reproduction and release

Run commands from the repository root. Dry run and verification work offline.

```bash
python -m src.nlp_citation.collect dry-run
python -m src.nlp_citation.collect pilot
python -m src.nlp_citation.collect status
python -m src.nlp_citation.dataset freeze --pilot
python -m src.nlp_citation.dataset verify --pilot
```

Use the existing `data/raw/atlas-nlp-citation-v1.0/` checkpoint. The following full command resumes from the next unprocessed cursor. The status command can inspect saved pages while collection runs.

```bash
python -m src.nlp_citation.collect status
python -m src.nlp_citation.collect full
```

A final freeze requires the terminal cursor and reconciled exports. The collection report records the changing live API counts beside the number of unique downloaded works. An entire replayed page or a stable count that disagrees with raw row totals fails validation. Individual repeated Work IDs are deduplicated using the first observation for paper metadata and references. All observations remain in the source records and selected topic memberships are combined. The pilot remains a separate output in `data/processed/atlas-nlp-citation-v1.0-pilot/`.

After a complete collection:

```bash
python -m src.nlp_citation.catalog_audit
python -m src.nlp_citation.dataset freeze
python -m src.nlp_citation.dataset verify
python -m src.nlp_citation.release build
python -m src.nlp_citation.release install dist/atlas-nlp-citation-v1.0.zip --destination path/to/scratch/atlas-nlp-citation-v1.0
```

The standalone assets are `dist/atlas-nlp-citation-v1.0.zip` and its `.zip.sha256` companion. The builder packages only manifest-listed files and the manifest under a single versioned directory, checks the ZIP checksum, then extracts and checks every file in a temporary directory. The release module refuses a pilot archive. Archive bytes depend on the frozen inputs and compression runtime. Review the final ZIP, manifest, graph counts and loader smoke run before manually publishing the proposed tag. Teammates install with the same command and omit `--destination` to use `data/processed/atlas-nlp-citation-v1.0/`. If the verified ZIP reaches GitHub's 2 GiB per-asset limit, keep the complete ZIP and companion together in institution-approved storage and link both files in the release notes. Use the same checksum-verified installer. [GitHub asset size limit](https://docs.github.com/en/repositories/releasing-projects-on-github/about-releases#storage-and-bandwidth-quotas).

## PageRank handoff

The existing pipeline consumed the pilot with its custom CSV loader. This checked graph construction and statistics. The pipeline reads the short IDs and dates and uses the first two edge fields. This is the verified pilot command:

```bash
python team/03_pagerank/src/pagerank_pipeline.py --graph custom --name nlp_pilot --nodes data/processed/atlas-nlp-citation-v1.0-pilot/nodes.csv --edges data/processed/atlas-nlp-citation-v1.0-pilot/edges.csv --stats-only --output-dir data/processed/atlas-nlp-citation-pagerank-smoke
```

After final installation, use the same flags with `--name nlp_census` and the final directory in both paths. For strict history pass both `historical_nodes.csv` and `historical_edges.csv` and keep `--cutoff 2023-12-31`. This makes the pipeline’s full-graph score export operate on the historical node set as well. Give the historical run its own name and output directory.

```bash
python team/03_pagerank/src/pagerank_pipeline.py --graph custom --name nlp_census_2023 --nodes data/processed/atlas-nlp-citation-v1.0/historical_nodes.csv --edges data/processed/atlas-nlp-citation-v1.0/historical_edges.csv --cutoff 2023-12-31 --output-dir dist/pagerank-nlp-census-2023
```

Use `heldout_reference_edges.csv` to build future-citation evaluation labels. Compare PageRank and in-degree on the same eligible pre-cutoff nodes, then audit rank sensitivity to dangling nodes, inversions and the 2019 boundary. Join ranking outputs to `papers.csv` on `paper_id` for titles and `topic_memberships.csv` for all selected topics.

The NLP boundary, English and type filters, present-day OpenAlex classification, overlapping topics, missing references, uneven abstract coverage and longer exposure for older papers all affect interpretation. The resulting rankings describe structural prominence within the selected OpenAlex network. The pilot cannot support a ranking claim or temporal evaluation.

