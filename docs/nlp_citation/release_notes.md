# atlas-nlp-citation-v1.0 release notes

Proposed tag `data-nlp-citation-v1.0`. The release files are prepared locally for maintainer review and manual publication.

| Asset | Size | SHA-256 |
|---|---:|---|
| `atlas-nlp-citation-v1.0.zip` | 757,813,728 bytes | `88b4213257c0b923169294f9034678c026af702ca27a9ac628d6f5794762cab9` |
| `atlas-nlp-citation-v1.0.zip.sha256` | | Companion containing the expected ZIP digest |

## Dataset contents

The dataset contains 465,175 distinct eligible OpenAlex works. The 11-topic union includes English-language, non-retracted articles, conference papers, preprints, reviews and book chapters from 2019–2025. The saved cursor chain exhausted after 4,652 pages on 2026-11-19 at 19:12:51 UTC. Five repeated work observations were retained in the frozen source and collapsed to a single analytical work each.

OpenAlex's live grouped count was 465,177 when independently rechecked. Six year buckets matched exactly. The 2020 corpus count was two below the live count. This release represents the verified cursor traversal. Its collection report records the differing index counts and the frozen observations.

| View | Nodes | Edges |
|---|---:|---:|
| Full directed internal graph | 465,175 | 4,855,398 |
| Strict historical graph through 2023-12-31 | 254,867 | 1,706,030 |
| 2024–2025 evaluation outcomes | | 2,246,232 |

The graph records 8,567,050 external references, all retained through the frozen work records. A deterministic sample of 1,000 external citation incidences found 707 references to pre-2019 works, 245 to 2019 or later and 48 unresolved. The historical graph is a reconstruction using publication dates as citation-time proxies and today's topic classifications. Treat the present-day citation count as descriptive.

The ZIP contains 17 manifest-listed payload files, including the paper catalogue, topic memberships, full and temporal graph tables, held-out outcomes and immutable source observations. A clean installation verified the ZIP and all payload hashes. The existing PageRank loader and graph builder accepted the extracted full and historical tables. The archive falls below GitHub's per-asset size limit. [GitHub release asset limits](https://docs.github.com/en/repositories/releasing-projects-on-github/about-releases#storage-and-bandwidth-quotas).

Publish the two verified assets together after maintainer review. Use the [PageRank handoff](pagerank_handoff.md) for installation, reproduction and evaluation. The archive includes these instructions as `INSTALL.md` and the schema as `DATA_DICTIONARY.md`.

