"""Dataset inspection and transparent quality flags.

Flags mark documents for human review. They do **not** remove documents from
the main experiment: every eligible document is clustered. A separate
sensitivity analysis refits the final configuration without flagged documents
to show whether they change the result.
"""

from __future__ import annotations

import re
import unicodedata
from typing import Any

import pandas as pd

from .paths import ensure_repo_on_path
from .text_preprocessing import LATEX_COMMAND

ensure_repo_on_path()
from src.shared.preprocessing import english_word_share  # noqa: E402  (shared, read-only)

FLAG_COLUMNS = [
    "long_text",
    "non_latin_letters",
    "low_english_share",
    "probable_duplicate_copy",
]
_NON_ALNUM = re.compile(r"[^a-z0-9]+")


def non_latin_letter_share(text: str) -> float:
    """Share of alphabetic characters that are not Latin script.

    The shared ``abstract_status`` check uses the Latin share of letters, which
    lets a long English text with an embedded Chinese abstract pass; this
    measure is reported so such cases can be reviewed.
    """
    letters = [c for c in text if c.isalpha()]
    if not letters:
        return 0.0
    return sum("LATIN" not in unicodedata.name(c, "") for c in letters) / len(letters)


def _duplicate_key(title: str, abstract: str, prefix_words: int) -> str:
    title_key = _NON_ALNUM.sub(" ", title.lower()).strip()
    abstract_key = " ".join(_NON_ALNUM.sub(" ", abstract.lower()).split()[:prefix_words])
    return f"{title_key}|{abstract_key}"


def quality_flags(documents: pd.DataFrame, config: dict[str, Any]) -> pd.DataFrame:
    """Per-document text measures and review flags.

    ``probable_duplicate_copy`` marks every copy except the earliest (by year,
    then ID) of a work that appears under several OpenAlex IDs with the same
    title and abstract opening (for example a preprint and its publication).
    """
    rules = config["inspection"]
    words = documents["combined_text"].str.split().str.len()
    non_latin = documents["combined_text"].map(non_latin_letter_share)
    english = documents["abstract"].map(english_word_share)
    keys = [
        _duplicate_key(t, a, rules["duplicate_abstract_prefix_words"])
        for t, a in zip(documents["title"], documents["abstract"])
    ]
    flags = pd.DataFrame(
        {
            "paper_id": documents["paper_id"],
            "year": documents["year"],
            "combined_words": words,
            "title_words": documents["title"].str.split().str.len(),
            "non_latin_letter_share": non_latin.round(4),
            "english_word_share": english.round(4),
            "has_latex_markup": documents["combined_text"].str.contains(LATEX_COMMAND),
            "duplicate_key": keys,
        }
    )
    group_size = flags.groupby("duplicate_key")["paper_id"].transform("size")
    ordered = flags.sort_values(["year", "paper_id"])
    later_copy = ordered.duplicated("duplicate_key", keep="first").reindex(flags.index)
    group_codes = pd.Series(pd.factorize(flags["duplicate_key"])[0], index=flags.index)
    flags["duplicate_group"] = group_codes.where(group_size > 1, -1)
    flags["probable_duplicate_copy"] = later_copy
    flags["long_text"] = words > rules["long_text_words"]
    flags["non_latin_letters"] = non_latin > rules["max_non_latin_letter_share"]
    flags["low_english_share"] = english < rules["min_english_word_share"]
    flags["any_flag"] = flags[FLAG_COLUMNS].any(axis=1)
    return flags.drop(columns="duplicate_key")


def describe_lengths(values: pd.Series) -> dict[str, float]:
    """Percentiles of a length distribution."""
    quantiles = values.quantile([0.0, 0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99, 1.0])
    return {f"p{int(q * 100)}": float(v) for q, v in quantiles.items()} | {
        "mean": round(float(values.mean()), 2)
    }


def inspect_dataset(
    documents: pd.DataFrame, papers: pd.DataFrame, flags: pd.DataFrame, split: pd.Series
) -> dict[str, Any]:
    """Summary of the data checks performed before any model is trained."""
    eligible_by_year = papers.groupby("year")["clustering_eligible"].agg(["sum", "size"])
    by_type = papers.groupby("publication_type")["clustering_eligible"].agg(["sum", "size"])
    merged = documents[["paper_id"]].merge(papers, on="paper_id", how="left")
    in_group = flags["duplicate_group"] >= 0
    splits_per_group = split[in_group].groupby(flags.loc[in_group, "duplicate_group"]).nunique()
    return {
        "documents_loaded": int(len(documents)),
        "papers_in_sample": int(len(papers)),
        "papers_without_usable_text": int((~papers["clustering_eligible"]).sum()),
        "paper_ids_unique": bool(documents["paper_id"].is_unique),
        "documents_by_year": {int(k): int(v) for k, v in documents["year"].value_counts().sort_index().items()},
        "documents_by_split": {str(k): int(v) for k, v in split.value_counts().items()},
        "eligibility_by_year": {
            int(year): {"eligible": int(row["sum"]), "sampled": int(row["size"]),
                        "share": round(row["sum"] / row["size"], 4)}
            for year, row in eligible_by_year.iterrows()
        },
        "eligibility_by_publication_type": {
            str(kind): {"eligible": int(row["sum"]), "sampled": int(row["size"]),
                        "share": round(row["sum"] / row["size"], 4)}
            for kind, row in by_type.iterrows()
        },
        "abstract_status_counts_all_papers": {
            str(k): int(v) for k, v in papers["abstract_status"].value_counts().items()
        },
        "document_languages": {str(k): int(v) for k, v in merged["language"].value_counts().items()},
        "document_publication_types": {
            str(k): int(v) for k, v in merged["publication_type"].value_counts().items()
        },
        "empty_titles": int((documents["title"].str.strip() == "").sum()),
        "empty_abstracts": int((documents["abstract"].str.strip() == "").sum()),
        "combined_text_words": describe_lengths(flags["combined_words"]),
        "title_words": describe_lengths(flags["title_words"]),
        "documents_with_latex_markup": int(flags["has_latex_markup"].sum()),
        "quality_flag_counts": {c: int(flags[c].sum()) for c in [*FLAG_COLUMNS, "any_flag"]},
        "documents_sharing_an_exact_title": int(documents["title"].str.lower().duplicated(keep=False).sum()),
        "probable_duplicate_groups": int(splits_per_group.size),
        "documents_in_duplicate_groups": int(in_group.sum()),
        "duplicate_groups_spanning_splits": int((splits_per_group > 1).sum()),
        "exclusions_from_clustering": 0,
        "exclusion_policy": (
            "No eligible document is excluded. Flags mark documents for review; "
            "a sensitivity refit without flagged documents is reported separately."
        ),
    }


def flagged_examples(documents: pd.DataFrame, flags: pd.DataFrame, limit: int = 40) -> pd.DataFrame:
    """Flagged documents with a short text preview, for manual review."""
    table = flags.loc[flags["any_flag"]].merge(
        documents[["paper_id", "title", "abstract"]], on="paper_id"
    )
    table["abstract_preview"] = table["abstract"].str.slice(0, 160)
    table["flags"] = table[FLAG_COLUMNS].apply(
        lambda row: ";".join(name for name, value in row.items() if value), axis=1
    )
    columns = ["paper_id", "year", "flags", "combined_words", "non_latin_letter_share",
               "english_word_share", "title", "abstract_preview"]
    return table.sort_values(["flags", "combined_words"], ascending=[True, False])[columns]
