"""Measure the AI definition and record population counts from OpenAlex.

Nothing here changes the definition in ``ai_definition.py``. It produces the
evidence for reviewing it, and the year-specific population counts that trend
analysis needs, because equal yearly samples cannot show growth.

Text-match shares are comparisons, not true precision or recall: phrases also
match applied work, and AI work can avoid these phrases.

Run from the repository root::

    python -m src.shared.definition_review
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from src.shared import ai_definition as ai
from src.shared.openalex_client import (
    TABLES_DIR,
    ClientSettings,
    OpenAlexClient,
    OpenAlexError,
)
from src.shared.preprocessing import normalize_topic_id

logger = logging.getLogger(__name__)

SPAN = f"{ai.YEARS[0]}-{ai.YEARS[-1]}"
REVIEW_COLUMNS = [
    "topic_id",
    "topic",
    "subfield",
    "decision",
    "area",
    "reason",
    "works_all_years",
    "works_2019_2025",
    "works_with_abstract",
    "ai_terms_share",
    "coverage_problems",
]

# Screening thresholds for the text proxy. They only flag topics for a person
# to read; they do not decide anything.
LOW_AI_SHARE = 0.35
HIGH_AI_SHARE = 0.50
MIN_WORKS_TO_FLAG = 1000
CANDIDATES_KEPT = 40

INCLUSION_REASONS = {
    "Machine Learning": "Subject is a machine learning method, theory or data-mining task",
    "NLP and Language Models": "Subject is language processing or language modeling",
    "Computer Vision": "Subject is machine perception of images or video",
    "Robotics": "Subject is robot perception, planning, control or interaction",
    "Agents and Knowledge": "Subject is agents, planning, reasoning or knowledge representation",
    "AI Ethics and Society": "Subject is the study of AI itself",
}

# Reader's notes on individual topics, added to the measured flags.
TOPIC_NOTES = {
    "T10028": "Name is misleading: holds much of the large language model literature",
    "T10036": "Name is generic: in practice mostly deep vision models",
    "T13904": "Generic label; overlaps the applied AI work the definition excludes elsewhere",
    "T13373": "Generic label; much applied data mining",
    "T11303": "Causal inference is shared with statistics and econometrics",
    "T11901": "Statistical methods; not all of it is AI",
    "T12814": "Statistical methods; not all of it is AI",
    "T10637": "Clustering is used widely outside AI research",
    "T10215": "Knowledge engineering; large share predates or sits apart from machine learning",
    "T11010": "Includes formal logic that is only loosely AI",
    "T10201": "Speech signal processing may not use AI terms",
    "T10709": "Taxonomy places it in Social Psychology; human-factors studies are common",
    "T10879": "Includes exoskeleton and prosthetics work from biomedical engineering",
    "T11615": "Classical control papers may involve no learning",
    "T13382": "Includes industrial automation with little AI content",
    "T11714": "Vision subfield topic counted under NLP because it covers text and image models",
    "T10883": "Social-science studies of AI; methods differ from the technical areas",
    "T10203": "Sits in Information Systems and outside the six target areas",
    "T10444": "Includes wearable-sensor work beyond vision",
    "T10764": "Holds federated learning, which is a machine learning method",
    "T10052": "Mostly deep learning segmentation; excluded as a medical domain",
    "T13702": "Machine learning named in the topic; excluded as a healthcare domain",
    "T10862": "Mostly deep learning methods; excluded as a medical domain",
    "T12128": "Holds user studies of chatbots and generative AI",
    "T11902": "Intelligent tutoring is a classic AI application",
    "T13851": "Studies AI itself; similar in kind to the included ethics topic",
    "T12357": "Holds deepfake detection, which is vision research",
    "T10100": "Search and optimization are classic AI methods",
    "T11975": "Evolutionary computation is often counted as AI",
    "T10820": "Fuzzy systems are often counted as soft computing AI",
    "T12131": "Mostly deep learning classifiers applied to radio signals",
    "T14339": "May hold neural 3D reconstruction",
    "T11165": "Learned quality models are common",
}


def _by_topic(groups: list[dict[str, Any]]) -> dict[str, int]:
    return {
        topic_id: int(group["count"])
        for group in groups
        if (topic_id := normalize_topic_id(group.get("key")))
    }


def _ai_terms(expr: str) -> str:
    return f"{expr},has_abstract:true,title_and_abstract.search:{ai.AI_TERMS_PROBE}"


def _topic_measures(client: OpenAlexClient, expr: str) -> pd.DataFrame:
    """Population, abstract and AI-term counts per primary topic."""
    group = "primary_topic.id"
    frame = pd.DataFrame(
        {
            "works_2019_2025": _by_topic(client.group_counts(expr, group)),
            "works_with_abstract": _by_topic(
                client.group_counts(f"{expr},has_abstract:true", group)
            ),
            "works_mentioning_ai": _by_topic(client.group_counts(_ai_terms(expr), group)),
        }
    )
    return frame.fillna(0).astype(int)


def coverage_note(row: pd.Series) -> str:
    """Join the measured flag and any reader's note for one topic."""
    notes = []
    works, share = row["works_2019_2025"], row["ai_terms_share"]
    if pd.notna(share) and works >= MIN_WORKS_TO_FLAG:
        if row["decision"] == "include" and share < LOW_AI_SHARE:
            notes.append(f"Only {share:.0%} of abstracts use AI terms: possible off-topic work")
        if row["decision"] == "exclude" and share >= HIGH_AI_SHARE:
            notes.append(f"{share:.0%} of abstracts use AI terms: possible recall gap")
    if row["works_all_years"] and works == 0:
        notes.append("No works in the 2019-2025 base population")
    if note := TOPIC_NOTES.get(row["topic_id"]):
        notes.append(note)
    return "; ".join(notes)


def build_review(client: OpenAlexClient) -> pd.DataFrame:
    """One row per reviewed topic: every include and exclude decision."""
    decisions = pd.read_csv(TABLES_DIR / "ai_topic_decisions.csv")
    measures = pd.concat(
        [
            _topic_measures(client, ai.atlas_filter(SPAN)),
            _topic_measures(client, ai.subfield_filter(SPAN, ai.SUBFIELD_AI, ai.SUBFIELD_CV)),
        ]
    )
    measures = measures[~measures.index.duplicated()]
    review = decisions.merge(measures, how="left", left_on="topic_id", right_index=True)
    review[["works_2019_2025", "works_with_abstract", "works_mentioning_ai"]] = (
        review[["works_2019_2025", "works_with_abstract", "works_mentioning_ai"]]
        .fillna(0)
        .astype(int)
    )
    review["works_all_years"] = review["works_count_all_years"]
    review["ai_terms_share"] = (
        review["works_mentioning_ai"] / review["works_with_abstract"].where(lambda s: s > 0)
    ).round(4)
    included = review["decision"] == "include"
    review["area"] = review["area_or_reason"].where(included, "")
    review["reason"] = review["area_or_reason"].where(
        ~included, review["area_or_reason"].map(INCLUSION_REASONS)
    )
    review["coverage_problems"] = review.apply(coverage_note, axis=1)
    return review[REVIEW_COLUMNS].sort_values(
        ["decision", "area", "works_2019_2025"], ascending=[False, True, False]
    )


def build_candidates(client: OpenAlexClient, reviewed: set[str]) -> pd.DataFrame:
    """Topics never reviewed that hold the most AI-term abstracts."""
    groups = client.group_counts(_ai_terms(ai.base_filter(SPAN)), "primary_topic.id")
    names = {normalize_topic_id(g["key"]): g.get("key_display_name", "") for g in groups}
    matches = {t: c for t, c in _by_topic(groups).items() if t not in reviewed}
    top = sorted(matches, key=matches.get, reverse=True)[:CANDIDATES_KEPT]
    in_top = f"{ai.base_filter(SPAN)},primary_topic.id:{'|'.join(top)}"
    totals = _by_topic(client.group_counts(f"{in_top},has_abstract:true", "primary_topic.id"))
    rows = [
        {
            "topic_id": topic,
            "topic": names[topic],
            "decision": "not_reviewed",
            "works_mentioning_ai": matches[topic],
            "works_with_abstract": totals.get(topic, 0),
            "ai_terms_share": round(matches[topic] / totals[topic], 4) if totals.get(topic) else None,
        }
        for topic in top
    ]
    return pd.DataFrame(rows)


def build_area_destinations(client: OpenAlexClient) -> pd.DataFrame:
    """Where works matching each target area end up, by primary topic."""
    rows = []
    for area, query in ai.AREA_PROBES.items():
        expr = f"{ai.base_filter(SPAN)},title_and_abstract.search:{query}"
        total = client.count_works(expr)
        groups = client.group_counts(expr, "primary_topic.id")
        for rank, group in enumerate(groups[:15], start=1):
            topic_id = normalize_topic_id(group["key"])
            rows.append(
                {
                    "area": area,
                    "rank": rank,
                    "topic_id": topic_id,
                    "topic": group.get("key_display_name", ""),
                    "matching_works": int(group["count"]),
                    "share_of_area_matches": round(int(group["count"]) / total, 4),
                    "in_definition": topic_id in ai.INCLUDED_TOPICS,
                }
            )
    return pd.DataFrame(rows)


def build_reach_by_year(client: OpenAlexClient) -> pd.DataFrame:
    """Share of each area's matches inside the definition, per year."""
    rows = []
    for area, query in ai.AREA_PROBES.items():
        probe = f"title_and_abstract.search:{query}"
        everywhere = client.group_counts(f"{ai.base_filter(SPAN)},{probe}", "publication_year")
        inside = client.group_counts(f"{ai.atlas_filter(SPAN)},{probe}", "publication_year")
        reached = {str(g["key"]): int(g["count"]) for g in inside}
        for group in sorted(everywhere, key=lambda g: str(g["key"])):
            year, total = str(group["key"]), int(group["count"])
            rows.append(
                {
                    "area": area,
                    "year": int(year),
                    "matching_works": total,
                    "works_in_definition": reached.get(year, 0),
                    "reach": round(reached.get(year, 0) / total, 4) if total else None,
                }
            )
    return pd.DataFrame(rows)


def _year_counts(client: OpenAlexClient, expr: str) -> dict[int, int]:
    groups = client.group_counts(expr, "publication_year")
    return {int(g["key"]): int(g["count"]) for g in groups}


def build_population_tables(client: OpenAlexClient) -> dict[str, pd.DataFrame]:
    """Year-specific population counts for trend analysis."""
    atlas = ai.atlas_filter(SPAN)
    works = _year_counts(client, atlas)
    all_works = _year_counts(client, ai.base_filter(SPAN))
    abstracts = _year_counts(client, f"{atlas},has_abstract:true")
    references = _year_counts(client, f"{atlas},referenced_works_count:>0")
    by_year = pd.DataFrame(
        {
            "year": list(ai.YEARS),
            "population_definition": [works[y] for y in ai.YEARS],
            "population_all_fields": [all_works[y] for y in ai.YEARS],
            "with_abstract": [abstracts[y] for y in ai.YEARS],
            "with_references": [references[y] for y in ai.YEARS],
        }
    )
    by_year["share_of_all_fields"] = (
        by_year["population_definition"] / by_year["population_all_fields"]
    ).round(5)
    by_year["abstract_share"] = (by_year["with_abstract"] / by_year["population_definition"]).round(4)
    by_year["references_share"] = (
        by_year["with_references"] / by_year["population_definition"]
    ).round(4)

    area_rows = []
    areas = sorted(set(ai.INCLUDED_TOPICS.values()))
    for area in areas:
        topics = [t for t, a in ai.INCLUDED_TOPICS.items() if a == area]
        expr = f"{ai.base_filter(SPAN)},primary_topic.id:{'|'.join(topics)}"
        counts = _year_counts(client, expr)
        area_rows += [{"area": area, "year": y, "population": counts[y]} for y in ai.YEARS]

    topic_rows, type_rows = [], []
    for year in ai.YEARS:
        expr = ai.atlas_filter(str(year))
        for group in client.group_counts(expr, "primary_topic.id"):
            topic_rows.append(
                {
                    "year": year,
                    "topic_id": normalize_topic_id(group["key"]),
                    "topic": group.get("key_display_name", ""),
                    "area": ai.INCLUDED_TOPICS.get(normalize_topic_id(group["key"]), ""),
                    "population": int(group["count"]),
                }
            )
        for group in client.group_counts(expr, "type"):
            label = str(group.get("key_display_name") or group["key"]).rsplit("/", 1)[-1]
            type_rows.append({"year": year, "type": label, "population": int(group["count"])})
    return {
        "population_by_year": by_year,
        "population_by_area_year": pd.DataFrame(area_rows),
        "population_by_topic_year": pd.DataFrame(topic_rows),
        "population_by_type_year": pd.DataFrame(type_rows),
    }


def run_review(client: OpenAlexClient) -> dict[str, pd.DataFrame]:
    """Write all review and population tables."""
    review = build_review(client)
    tables = {
        "ai_definition_review": review,
        "ai_definition_candidates": build_candidates(client, set(review["topic_id"])),
        "ai_definition_area_destinations": build_area_destinations(client),
        "ai_definition_reach_by_year": build_reach_by_year(client),
        **build_population_tables(client),
    }
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        table.to_csv(TABLES_DIR / f"{name}.csv", index=False, lineterminator="\n")
    if client.network_requests:
        snapshot = {
            "retrieved_at_utc": datetime.now(timezone.utc).isoformat(),
            "note": "OpenAlex counts on this date. They change as the index is updated.",
            "api_usage": client.usage_summary(),
        }
        (TABLES_DIR / "population_snapshot.json").write_text(
            json.dumps(snapshot, indent=2), encoding="utf-8"
        )
    return tables


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Measure the AI definition")
    parser.add_argument("--max-requests", type=int, default=400)
    parser.add_argument("--max-credits", type=int, default=600)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    settings = ClientSettings(
        max_requests=args.max_requests, max_credits=args.max_credits, min_interval=0.25
    )
    try:
        client = OpenAlexClient.from_env(settings=settings)
        client.rate_limit_status()
        tables = run_review(client)
    except OpenAlexError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    print({name: len(table) for name, table in tables.items()})
    print(json.dumps(client.usage_summary()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
