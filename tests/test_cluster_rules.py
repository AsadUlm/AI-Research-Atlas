from __future__ import annotations

import pandas as pd
import pytest

from src.integration.cluster_rules import (
    CONFIG,
    evaluate,
    holm,
    join_inputs,
    metrics,
    nominate,
)


def tables():
    papers = pd.DataFrame(
        {"paper_id": ["W1", "W2", "W3", "W4"], "year": [2023, 2023, 2023, 2024]}
    )
    topics = pd.DataFrame(
        [
            ("https://openalex.org/W1", 2023, "A", "primary_topic"),
            ("W1", 2023, "A", "topic"),
            ("W1", 2023, "B", "topic"),
            ("W2", 2023, "A", "topic"),
            ("W2", 2023, "B", "keyword"),
            ("W4", 2024, "A", "topic"),
        ],
        columns=["paper_id", "year", "topic", "topic_source"],
    )
    assignments = pd.DataFrame(
        [
            ("https://openalex.org/W1", 2023, 0, "development", "validation"),
            ("W4", 2024, 1, "held_out", "held_out"),
        ],
        columns=["paper_id", "year", "cluster_id", "dataset_split", "selection_role"],
    )
    return papers, topics, assignments


def test_join_deduplicates_memberships_and_retains_unassigned():
    joined, summary = join_inputs(*tables())
    assert summary["unassigned_papers"] == 2
    assert summary["duplicate_topic_rows_collapsed"] == 1
    assert joined["transaction"].tolist() == [
        frozenset(("A", "B")),
        frozenset(("A",)),
        frozenset(),
        frozenset(("A",)),
    ]


def test_bad_joins_and_split():
    papers, topics, assignments = tables()
    duplicate = pd.concat([assignments, assignments.iloc[:1].assign(paper_id="W1")])
    with pytest.raises(ValueError, match="duplicate"):
        join_inputs(papers, topics, duplicate)
    with pytest.raises(ValueError, match="split"):
        join_inputs(papers, topics, assignments.assign(dataset_split="development"))
    with pytest.raises(ValueError, match="conflicting years"):
        join_inputs(papers, topics.assign(year=2024), assignments)


def test_metrics_and_explicit_empty_denominators():
    result = metrics(12, 4, 6, 3)
    assert (result["support"], result["confidence"], result["lift"]) == (
        0.25,
        0.75,
        1.5,
    )
    assert metrics(0, 0, 0, 0)["support"] is None
    assert metrics(10, 0, 5, 0)["confidence"] is None
    assert metrics(10, 2, 0, 0)["lift"] is None


def test_historical_baseline_and_frozen_heldout_are_reproducible():
    joined, _ = join_inputs(*tables())
    rules = pd.DataFrame(
        [("A", "B", 1, 1 / 3, 0.5, 1.5)],
        columns=["antecedent", "consequent", "count", "support", "confidence", "lift"],
    )
    actual = evaluate(joined, rules, [0, 1])
    pd.testing.assert_frame_equal(actual, evaluate(joined, rules, [0, 1]))
    assert (
        actual.loc[
            (actual.period == "historical") & (actual.group == "all"), "n"
        ].item()
        == 3
    )
    assert (
        actual.loc[
            (actual.period == "historical") & (actual.group == "eligible"), "n"
        ].item()
        == 1
    )
    empty = actual[(actual.period == "heldout") & actual.cluster_id.eq(0)]
    assert empty["n"].item() == 0
    assert pd.isna(empty["confidence"].item())
    assert nominate(
        actual[actual.period.eq("historical") & actual.group.eq("cluster")], CONFIG
    ).empty
    with pytest.raises(ValueError, match="Historical Apriori"):
        evaluate(joined, rules.assign(count=2), [0, 1])


def test_nomination_denominators_and_holm():
    rows = pd.DataFrame(
        [(0, 30, 31, 0.2), (1, 29, 70, 0.8), (2, 40, 29, 0.8), (3, 80, 80, 0.09)],
        columns=["cluster_id", "n_a", "rest_n_a", "confidence_gap"],
    )
    rows = rows.assign(antecedent="A", consequent="B")
    assert nominate(rows, CONFIG)["cluster_id"].tolist() == [0]
    assert holm([0.01, 0.03, 0.04, 1.0]) == pytest.approx([0.04, 0.09, 0.09, 1.0])
