# Independent relevance criteria: NLP paper awards (pre-registered)

Fixed 2026-11-21, before any ranking on the NLP citation dataset was computed. `docs/experiment_protocol.md` asks for relevance criteria that are set before rankings are seen and not derived from citation counts. These criteria are used for the award check in [evaluation_protocol.md](evaluation_protocol.md).

## Inclusion rule

**Venues:** ACL, EMNLP and NAACL main conferences. Only papers published 2019–2023 can be ranked at the 2023-12-31 cutoff. NAACL was not held in 2020 or 2023.

| Set | What it contains |
|---|---|
| **Primary** | Every paper-level "best paper" award of the main conference: best (long/short) paper, best theme or thematic paper, best resource paper, and named best-paper categories such as "best linguistic insight", "best explainable NLP", "best new task/method" and "best efficient NLP". At ACL 2023 the separately listed Theme Paper Award and Resource Award are counted too. |
| **Secondary** | Outstanding papers, honorable mentions and runner-ups, plus the ACL 2023 Social Impact and Reproduction awards. This set is incomplete (see below) and is reported separately. |

**Excluded:** demo-track, industry-track, student-workshop, area-chair, video and test-of-time awards. Test-of-time papers predate 2019, so they are not nodes in the dataset.

## Sources

Each row of [relevance/award_sources.csv](relevance/award_sources.csv) carries its source URL. Sources are official conference pages where they were retrievable (ACL 2020, ACL 2022, ACL 2023, EMNLP 2023, NAACL 2019, NAACL 2021, NAACL 2022). Otherwise the ACL Anthology entry, the winners' university news pages or conference reports are used.

The list was compiled with web searches on 2026-11-21. Claude drafted it, and the team member checks it (see the AI assistance disclosure).

**Known gaps and conflicts:**
- **ACL 2021:** the official awards page could not be retrieved. The best paper comes from the ACL Anthology award field, and the theme paper from CMU news.
- **ACL 2022, Best Special Theme Paper:** the official page names DiBiMT; a University of Edinburgh page names a different paper. The official page is followed.
- **ACL 2019 long-paper award:** taken from the ACL Wiki table, which has no category column.
- **EMNLP 2022:** the official page was not retrievable. The long-paper award is confirmed by Cornell news; the short-paper award comes from a single conference report (AISB).
- **Secondary set:** it lists the complete outstanding papers and honorable mentions for ACL 2023 and EMNLP 2023, but only some of them for 2019–2022. It is dominated by 2023 papers, which have had little time to be cited by the cutoff, so it is reported as context only.

## Matching to the dataset

[src/match_awards.py](src/match_awards.py) matches by normalised title only: NFKC, lower case, apostrophes dropped, punctuation turned into spaces.

- **Several versions with the same title:** the version is chosen without looking at citations. The order of preference is conference paper, then article, then preprint, then the earliest date, then the lowest ID. The other IDs are kept in `other_paper_ids`.
- **Aliases:** where the award page's wording differs from the proceedings title, the proceedings title is recorded in `alias_title`. This applies to two secondary rows, both NAACL 2022.

Result on 2026-11-21:

| Set | Listed | Matched (one version) | Matched (several versions) | Not in dataset |
|---|---:|---:|---:|---:|
| Primary | 39 | 30 | 7 | 2 |
| Secondary | 96 | 89 | 3 | 4 |

The two primary papers not in the dataset are *Weaker Than You Think* (ACL 2023) and *Abstract Visual Reasoning with Tangram Shapes* (EMNLP 2022). Neither title appears in `papers.csv`, which means the dataset's 11-topic filter does not include them. They are reported as missing, not replaced.

Output: [relevance/relevance_awards.csv](relevance/relevance_awards.csv).
