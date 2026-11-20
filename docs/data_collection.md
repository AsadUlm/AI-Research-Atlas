# Data Collection

How the datasets were collected, and why. Exact values are stored in `data/raw/openalex_main_metadata.json`, `openalex_sample_5k_metadata.json` and `openalex_pilot_metadata.json`.

## Summary

This document describes the frozen sample. Phase 3 uses a [separate topic-union citation pipeline](nlp_citation/README.md) for PageRank.

| Item | Value |
|---|---|
| Source | OpenAlex API, `/works` endpoint |
| Main dataset | `atlas-v1.0-20k`: 20,006 papers, 2,858 per year, 2019–2025 |
| Collected | 2026-11-05: pilot 11:53 UTC, 5k stage 15:58 UTC, 20k stage 16:10 UTC |
| Population matching the filter | 1,151,498 works at the 20k stage |
| Sampling | Nested, year-stratified OpenAlex `sample` draws with recorded seeds |
| Collection cost | 255 credits ($0.0255) for all three stages |

The dataset versions are nested, so every paper in a smaller one is in the larger ones.

| Version | Papers | Per year | Stored in |
|---|---:|---:|---|
| `atlas-pilot-700` | 700 | 100 | `data/processed/pilot_700/` (frozen) |
| `atlas-v1.0-5k` | 5,005 | 715 | `data/processed/sample_5k/` |
| `atlas-v1.0-20k` | 20,006 | 2,858 | `data/processed/` |

## Defining "AI research"

### Why a subfield filter was rejected

The obvious filter is the OpenAlex subfield *Artificial Intelligence* (ID 1702). We measured it before using it and found two problems.

**It includes much that is not AI.** Of its 77 topics, many are unrelated to AI, including *Quantum Information and Cryptography*, *Logic, programming, and type systems*, *Solar Radiation and Photovoltaics*, *Geochemistry and Geologic Mapping* and *Seismology and Earthquake Studies*.

**It misses target areas.** Computer vision sits mainly in subfield 1707, and robotics is spread across several engineering subfields.

### The definition used

A work is in scope when all of these hold:

| Criterion | Rule |
|---|---|
| Subject | `primary_topic` is one of 60 allow-listed OpenAlex Topics |
| Year | `publication_year` from 2019 to 2025 |
| Type | article, conference-paper, preprint, review or book-chapter |
| Language | `language:en` |
| Status | `is_retracted:false` |

No labels were invented. The definition is a documented selection of existing OpenAlex Topics, stored in `src/shared/ai_definition.py`. Every topic in subfields 1702 and 1707 has a recorded decision (60 included in total, 62 excluded). The full review, with counts and coverage problems for each topic, is in [ai_definition_review.md](ai_definition_review.md).

**Included:** topics whose subject is an AI method, capability or the study of AI itself.

| Area | Topics |
|---|---|
| Machine Learning | 20 |
| NLP and Language Models | 11 |
| Computer Vision | 14 |
| Robotics | 9 |
| Agents and Knowledge | 5 |
| AI Ethics and Society | 1 |

**Excluded:**

| Reason | Examples |
|---|---|
| Not AI, placed in the subfield by the taxonomy | Cryptography, quantum computing, seismology |
| Domain is the subject, with AI as a tool | *AI in cancer detection*, *Medical Image Segmentation Techniques* |
| General optimization or soft computing | *Metaheuristic Optimization Algorithms Research*, *Fuzzy Logic and Control Systems* |
| Classical image or signal processing | *Image and Signal Denoising Methods* |

The same definition is used for every year and every dataset version. A fingerprint of it is stored in each manifest, so a later change cannot go unnoticed.

Conference papers and book chapters are included deliberately. Much AI research is published at conferences, so an `article`-only filter would remove a large part of the field.

### Measured comparison

All three definitions below share the same type, language, retraction and year filters. Source: `results/tables/ai_definition_summary.csv` and `ai_definition_coverage.csv`.

| Measure | Subfield 1702 | 1702 + 1707 | Atlas topics |
|---|---:|---:|---:|
| Population (works) | 1,013,270 | 1,640,731 | 1,151,705 |
| Abstracts mentioning AI terms | 47.5% | 46.3% | **57.7%** |

Share of works matching each area's phrase search that the definition reaches:

| Area | Subfield 1702 | 1702 + 1707 | Atlas topics |
|---|---:|---:|---:|
| Machine Learning | 14.9% | 18.9% | 14.1% |
| Natural Language Processing | 47.6% | 52.9% | 49.4% |
| Large Language Models | 41.5% | 49.7% | 50.0% |
| Computer Vision | 9.1% | 52.7% | 45.7% |
| Robotics | 7.7% | 15.0% | 30.7% |
| AI Agents | 36.2% | 40.0% | 39.5% |

**How to read this.** The atlas definition is the most focused and clearly better for robotics, and it matches or nearly matches the broader subfield union elsewhere, with fewer off-topic works.

These shares are not true recall or precision:

- Phrase searches also match applied work. A medical paper that uses "machine learning" counts as a match but is outside our scope by design, which is why that row is low for every definition.
- "Mentions AI terms" is a text proxy. A speech or ontology paper can be AI research without using those phrases.
- The search terms and the topic list are team decisions. Changing either changes the numbers.

### Known gaps

- **Applied AI is excluded.** *Artificial Intelligence in Healthcare* and similar topics are out of scope. Studies of ChatGPT in healthcare or education, for example, often land in excluded topics.
- **Matching uses the primary topic only.** A work whose primary topic is outside the list is excluded, even if a secondary topic is on it.
- **Some allow-listed topics are broad.** *Topic Modeling* holds much of the large-language-model literature, for instance, so its name does not describe all of its papers.
- **Excluded by choice:** *Privacy-Preserving Technologies in Data*, *Autonomous Vehicle Technology and Safety* and mechanical-robotics topics such as *Soft Robotics and Applications*. These are reasonable to revisit.

## Sampling

### Design

Each stage adds papers to every year until the year reaches its quota. For each year:

1. Draw an OpenAlex seeded sample of the papers still needed.
2. Drop any paper already held.
3. If the year is still short, draw the shortfall with the next seed.

```text
GET /works?filter=<definition for that year>&sample=<papers needed>&seed=<seed>&per_page=100&page=<n>&select=<fields>
```

| Stage | Quota per year | Seeds | Papers requested | Papers added | Already held |
|---|---:|---|---:|---:|---:|
| Pilot | 100 | 331 | 700 | 700 | 0 |
| `expansion_5k` | 715 | 5331, then 5332 | 4,307 | 4,305 | 2 |
| `expansion_20k` | 2,858 | 20331, then 20332 | 15,065 | 15,001 | 64 |

Seeds were fixed in `src/shared/dataset_collection.py` before any draw was made. Every draw is listed under `draws` in the metadata files, with its year, seed, size and result.

- Papers are never ranked or selected by citations, and nothing is truncated.
- Abstracts are **not** required. Filtering on them would hide how much text is really missing.
- Records are stored exactly as the API returned them, in separate files per stage.
- The key is sent in a header, so the recorded queries contain no credentials.

### Yearly sampling fractions

Quotas are equal, so sampling fractions are not. Later years are sampled more lightly.

| Year | Population | Sampled | Fraction | `sampling_weight` |
|---|---:|---:|---:|---:|
| 2019 | 113,478 | 2,858 | 2.52% | 39.71 |
| 2020 | 121,904 | 2,858 | 2.34% | 42.65 |
| 2021 | 137,778 | 2,858 | 2.07% | 48.21 |
| 2022 | 142,791 | 2,858 | 2.00% | 49.96 |
| 2023 | 169,698 | 2,858 | 1.68% | 59.38 |
| 2024 | 206,480 | 2,858 | 1.38% | 72.25 |
| 2025 | 259,369 | 2,858 | 1.10% | 90.75 |

## Sample statistics and population conclusions

These are different things, and mixing them is the main risk in this dataset.

| Question | Use | Do not use |
|---|---|---|
| Did AI publishing grow? | `results/tables/population_by_year.csv` | Paper counts in the sample, which are flat by design |
| Did a topic or area grow? | `population_by_topic_year.csv`, `population_by_area_year.csv` | Topic counts across years in the sample |
| What share of a year's papers does a label have? | Sample share within that year, with its margin of error | Pooled counts across years |
| What is true of all papers from 2019–2025 combined? | Estimates using `sampling_weight` | Unweighted averages, which over-represent early years |

| Year | Atlas population | All fields | AI share of all fields | Sampled papers |
|---|---:|---:|---:|---:|
| 2019 | 113,478 | 5,799,072 | 1.96% | 2,858 |
| 2021 | 137,778 | 5,969,913 | 2.31% | 2,858 |
| 2023 | 169,698 | 6,228,731 | 2.72% | 2,858 |
| 2025 | 259,369 | 7,653,554 | 3.39% | 2,858 |

The population grew by 129% from 2019 to 2025, while the sample stayed flat by design.

**Population counts need care too.** They are measurements of OpenAlex, not of all research. They reflect coverage, indexing delay and present-day topic classification, as well as real output. The fixed definition also reaches less of most areas over time, as shown in [ai_definition_review.md](ai_definition_review.md). Say "works in OpenAlex matching our definition", not "AI research output".

## Validation

Gates in `src/shared/data_validation.py` were set before the expansion data was seen, except the references gate, which was added after the 5k review. Results are in `stage_gates.json`.

| Gate | 5k | 20k |
|---|---|---|
| Schema valid | Pass | Pass |
| Unique paper IDs | Pass | Pass |
| Yearly quotas met | Pass | Pass |
| Every paper meets the definition | Pass | Pass |
| Abstract share within 3 points of population | Pass (2.23) | Pass (1.26) |
| Sample fits population, p of at least 0.001 | **Fail (0.0009995)** | Pass (0.042) |
| References within 3.5 standard errors of population | Pass (2.28) | Pass (2.82) |
| Usable text of at least 70% | Pass (74.4%) | Pass (74.9%) |
| Repeated abstracts at most 0.5% | Pass (0.0%) | Pass (0.03%) |

**The 5k fit failure.** The 2019 publication types differed from the population, narrowly. Expansion was paused to find out whether OpenAlex sampling was biased. Six new draws of 1,500 papers for 2019–2021 showed no such pattern: type fit p was 0.12 or higher, references stayed within 1.9 standard errors, and all 9,000 records were unique. The gap was judged to be chance, and the 20k stage went ahead. Results: `results/tables/sampler_diagnostic.csv`.

**Remaining residual.** In the 20k dataset, 80.3% of 2020 papers list references, against 82.3% in the population (2.82 standard errors). Fresh 2020 draws showed no such gap, so this is most likely chance, but it was not explained further.

The 5k stage also found non-English abstracts written in Latin script, which passed earlier checks. They now have their own status, `non_english`.

## Reproducibility

**A seed does not reproduce a dataset, and the Phase 1 documentation overstated this.** The pilot passed a repeat test run minutes after collection. When it was redrawn with the same seed about four hours later, only 87–92 of each year's 100 papers came back, though the population had changed by just 0.02%. Two redraws about 12 minutes apart gave matching overlap counts, so a seed appears to hold while the index is unchanged, and no longer.

| Part | Reproducible? |
|---|---|
| Processed datasets from the stored raw files | **Yes.** Byte-identical, and checked by hash |
| The sampling design and its code | Yes |
| The same papers from the API on a later date | **No.** Expect a similar but different sample |

The stored raw files are the project's reference, and collection never replaces them without `--force`.

```bash
python -m src.shared.preprocessing                   # rebuild from raw
python -m src.shared.dataset_comparison --verify     # compare with the manifest
```

### Getting the data

The main dataset is too large for Git: 108 MB of raw records and 99 MB of CSVs. Git tracks the pilot, the metadata and the manifests. The four main CSVs compress to about 23 MB, and the team needs to agree how to share that archive. After unpacking it into `data/processed/`, run the verify command above to confirm that your copy is identical.

## API budget

The free plan gives $1 per day (10,000 credits).

| Request type | Observed cost |
|---|---|
| `/rate-limit` and single-entity requests | 0 credits |
| Filtered list or group-by | 1 credit |
| Search | 10 credits |

The client enforces per-run request and credit limits, plus a floor on the credits remaining that day. It reads the real cost from the `X-RateLimit-*` response headers, and it caches each page before requesting the next, so an interrupted run resumes without paying twice. This was tested when a run hit its credit limit partway through.

| Work on 2026-11-05 (UTC) | Credits |
|---|---:|
| Phase 1: coverage measurement and pilot | 599 |
| Definition review and population counts | 239 |
| 5k stage | 65 |
| Sampler diagnostic | 90 |
| 20k stage | 175 |
| Citation feasibility test | 264 |
| **Total of the 10,000 daily credits** | **1,432** |

Some requests were rate limited for a second and succeeded when retried.

## Security

The key is sent only in the `Authorization` header, so it never appears in URLs, cache files, metadata or error messages. The `/rate-limit` response includes a masked fragment of the key, so the client keeps only an explicit list of budget fields from that response.

## Limitations

- **Current metadata is applied to past papers.** Topics and keywords were assigned by present-day systems, and `cited_by_count` is the total on the collection date.
- **The `language` field is imperfect.** About 160 papers in the main dataset have abstracts in another language despite `language:en`.
- **Sampling is assumed to be uniform.** This is tested against population counts by year, topic and type, and it passes. It cannot be proved.

## Sources

- [OpenAlex authentication and rate limits](https://help.openalex.org/api/authentication/)
- [OpenAlex LLM quick reference](https://help.openalex.org/api/llm-quick-reference/) (costs, sampling and paging limits)
