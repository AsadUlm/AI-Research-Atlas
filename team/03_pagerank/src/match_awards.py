"""Match the award list to paper IDs in the NLP citation dataset, by title only.

Input:  team/03_pagerank/relevance/award_sources.csv (hand-collected, with sources)
Output: team/03_pagerank/relevance/relevance_awards.csv (adds paper_id and match info)

Rules (fixed in team/03_pagerank/relevance_criteria.md before any ranking was run):
- Titles are compared after normalisation: Unicode NFKC, lower case, every
  run of non-alphanumeric characters replaced by one space.
- When several works share the title (e.g. preprint and conference version),
  one is chosen without looking at citations: publication type
  conference-paper > article > preprint > other, then the earliest
  publication date, then the lowest paper_id. The others are listed.
- If the award page's wording differs from the proceedings title, the
  proceedings title is given in ``alias_title`` and tried second.
- Unmatched awards stay in the output with match_status = "unmatched".

No citation counts, degrees or scores are read here.

Usage (from the repository root):
    python team/03_pagerank/src/match_awards.py
"""
from __future__ import annotations

import argparse
import re
import unicodedata
from pathlib import Path

import pandas as pd

WORKSPACE = Path(__file__).resolve().parents[1]
REPO_ROOT = WORKSPACE.parents[1]
DEFAULT_PAPERS = REPO_ROOT / "data" / "processed" / "atlas-nlp-citation-v1.0" / "papers.csv"
DEFAULT_SOURCES = WORKSPACE / "relevance" / "award_sources.csv"
DEFAULT_OUTPUT = WORKSPACE / "relevance" / "relevance_awards.csv"
TYPE_PRIORITY = {"conference-paper": 0, "article": 1, "preprint": 2}


def normalise(title: str) -> str:
    text = unicodedata.normalize("NFKC", title).lower()
    text = text.replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"')
    text = re.sub(r"'", "", text)                 # don't -> dont, on both sides
    return re.sub(r"[^0-9a-z]+", " ", text).strip()


def match(sources: pd.DataFrame, papers: pd.DataFrame) -> pd.DataFrame:
    papers = papers.assign(key=papers["title"].map(normalise),
                           type_rank=papers["publication_type"].map(TYPE_PRIORITY).fillna(9))
    papers = papers[papers["key"] != ""]
    by_key = {k: g.sort_values(["type_rank", "publication_date", "paper_id"])
              for k, g in papers.groupby("key")}
    rows = []
    for record in sources.to_dict("records"):
        candidates = by_key.get(normalise(record["title"]))
        if candidates is None and record.get("alias_title"):
            candidates = by_key.get(normalise(record["alias_title"]))
        if candidates is None:
            rows.append({**record, "paper_id": "", "match_status": "unmatched", "n_candidates": 0,
                         "other_paper_ids": "", "matched_title": "", "matched_year": "",
                         "matched_publication_type": ""})
            continue
        best = candidates.iloc[0]
        rows.append({**record, "paper_id": best["paper_id"],
                     "match_status": "matched" if len(candidates) == 1 else "matched_multiple",
                     "n_candidates": len(candidates),
                     "other_paper_ids": ";".join(candidates["paper_id"].iloc[1:]),
                     "matched_title": best["title"], "matched_year": best["year"],
                     "matched_publication_type": best["publication_type"]})
    return pd.DataFrame(rows)


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--papers", type=Path, default=DEFAULT_PAPERS)
    p.add_argument("--sources", type=Path, default=DEFAULT_SOURCES)
    p.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = p.parse_args(argv)
    sources = pd.read_csv(args.sources, keep_default_na=False, dtype=str)
    papers = pd.read_csv(args.papers, keep_default_na=False, dtype=str,
                         usecols=["paper_id", "title", "year", "publication_date", "publication_type"])
    out = match(sources, papers)
    out.to_csv(args.output, index=False)
    summary = out.groupby(["award_set", "match_status"]).size().unstack(fill_value=0)
    print(summary.to_string())
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
