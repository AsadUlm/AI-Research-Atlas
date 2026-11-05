"""Tests for shared data validation.

Every dataset in this file is SYNTHETIC. None of it is collected research data.
"""

from __future__ import annotations

import pandas as pd
import pytest

from src.shared import data_validation as dv
from src.shared import preprocessing as pp


def paper(paper_id, year=2020, abstract="word " * 40, keywords=("k1", "k2"), references=2):
    words = len(abstract.split())
    return {
        "paper_id": paper_id,
        "title": f"Synthetic {paper_id}",
        "year": year,
        "publication_date": f"{year}-01-01",
        "abstract": abstract,
        "keywords": pp.to_json_list(list(keywords)),
        "topics": pp.to_json_list(["T one", "T two", "T three"]),
        "primary_topic": "T one",
        "cited_by_count": 1,
        "primary_topic_id": "T1",
        "topic_ids": pp.to_json_list(["T1", "T2", "T3"]),
        "keyword_ids": "[]",
        "publication_type": "article",
        "language": "en",
        "doi": "",
        "referenced_works_count": references,
        "abstract_word_count": words,
        "abstract_status": pp.STATUS_OK if words else pp.STATUS_MISSING,
        "clustering_eligible": bool(words),
    }


@pytest.fixture
def datasets():
    papers = pd.DataFrame(
        [
            paper("W1"),
            paper("W2", year=2024, keywords=(), references=1),
            paper("W3", year=2024, abstract="", references=0),
        ],
        columns=pp.PAPERS_COLUMNS,
    )
    topics = pd.DataFrame(
        [
            ("W1", 2020, "k1", pp.SOURCE_KEYWORD),
            ("W1", 2020, "k2", pp.SOURCE_KEYWORD),
            ("W1", 2020, "T one", pp.SOURCE_PRIMARY_TOPIC),
            ("W1", 2020, "T two", pp.SOURCE_TOPIC),
            ("W2", 2024, "T one", pp.SOURCE_PRIMARY_TOPIC),
            ("W3", 2024, "T one", pp.SOURCE_PRIMARY_TOPIC),
        ],
        columns=pp.PAPER_TOPICS_COLUMNS,
    )
    edges = pd.DataFrame(
        [
            ("W1", "W2", True),
            ("W1", "W99", False),
            ("W2", "W99", False),
        ],
        columns=pp.CITATION_EDGES_COLUMNS,
    )
    documents = pd.DataFrame(
        [
            ("W1", 2020, "Synthetic W1", "word " * 40, "alpha beta gamma delta"),
            ("W2", 2024, "Synthetic W2", "word " * 40, "alpha beta"),
        ],
        columns=pp.CLUSTERING_COLUMNS,
    )
    return {
        "papers": papers,
        "paper_topics": topics,
        "citation_edges": edges,
        "clustering_documents": documents,
    }


class TestSchema:
    def test_valid_data_has_no_problems(self, datasets):
        assert dv.check_schema(datasets) == []

    def test_missing_column_is_reported(self, datasets):
        datasets["papers"] = datasets["papers"].drop(columns="title")
        assert "missing columns" in dv.check_schema(datasets)[0]

    def test_duplicate_ids_are_reported(self, datasets):
        datasets["papers"].loc[1, "paper_id"] = "W1"
        assert any("not unique" in p for p in dv.check_schema(datasets))

    def test_malformed_id_is_reported(self, datasets):
        datasets["papers"].loc[0, "paper_id"] = "https://openalex.org/W1"
        assert any("format" in p for p in dv.check_schema(datasets))

    def test_inconsistent_sample_flag_is_reported(self, datasets):
        datasets["citation_edges"].loc[1, "cited_paper_in_sample"] = True
        assert any("inconsistent" in p for p in dv.check_schema(datasets))

    def test_unknown_topic_source_is_reported(self, datasets):
        datasets["paper_topics"].loc[0, "topic_source"] = "invented"
        assert any("topic_source" in p for p in dv.check_schema(datasets))

    def test_orphan_citing_paper_is_reported(self, datasets):
        datasets["citation_edges"].loc[0, "citing_paper_id"] = "W500"
        assert any("citing paper" in p for p in dv.check_schema(datasets))


class TestQualityMetrics:
    def test_counts(self, datasets):
        metrics = dv.quality_metrics(datasets)
        assert metrics["paper_count"] == 3
        assert metrics["papers_per_year"] == {2020: 1, 2024: 2}
        assert metrics["duplicate_paper_ids"] == 0
        assert metrics["missing_titles"] == 0
        assert metrics["missing_abstracts"] == 1
        assert metrics["missing_abstracts_pct"] == pytest.approx(33.33)
        assert metrics["missing_keywords"] == 1
        assert metrics["total_citation_references"] == 3
        assert metrics["internal_citation_edges"] == 1
        assert metrics["external_citation_references"] == 2
        assert metrics["isolated_papers"] == 1
        assert metrics["clustering_eligible_documents"] == 2

    def test_document_length(self, datasets):
        length = dv.quality_metrics(datasets)["document_length_words"]
        assert length["mean"] == 3.0
        assert length["median"] == 3.0

    def test_scope_is_stated(self, datasets):
        assert "not population" in dv.quality_metrics(datasets)["scope"]


class TestGraphHelpers:
    def test_self_citation_does_not_connect_a_paper(self):
        edges = pd.DataFrame(
            [("W1", "W1", True)], columns=pp.CITATION_EDGES_COLUMNS
        )
        assert dv.isolated_papers({"W1"}, edges) == {"W1"}

    def test_cited_paper_is_not_isolated(self):
        edges = pd.DataFrame([("W1", "W2", True)], columns=pp.CITATION_EDGES_COLUMNS)
        assert dv.isolated_papers({"W1", "W2", "W3"}, edges) == {"W3"}

    def test_largest_component(self):
        edges = pd.DataFrame(
            [("A", "B", True), ("B", "C", True), ("D", "E", True)],
            columns=pp.CITATION_EDGES_COLUMNS,
        )
        assert dv.largest_component(edges) == 3

    def test_empty_graph(self):
        assert dv.largest_component(pd.DataFrame(columns=pp.CITATION_EDGES_COLUMNS)) == 0


class TestSuitability:
    def test_pagerank_metrics(self, datasets):
        metadata = {"per_year": [{"population_matching_filter": 300}]}
        result = dv.pagerank_suitability(datasets, metadata)
        assert result["records_with_references"] == 2
        assert result["internal_edges"] == 1
        assert result["isolated_nodes"] == 1
        assert result["distinct_external_works"] == 1
        assert result["external_works_cited_by_2_plus_sample_papers"] == 1
        assert result["internal_graph_density"] == pytest.approx(1 / 6)
        assert result["upper_bound_expected_internal_edges"] == pytest.approx(0.0, abs=0.1)

    def test_transactions_respect_source(self, datasets):
        baskets = dv.transactions(datasets["paper_topics"], {pp.SOURCE_KEYWORD})
        assert baskets == {"W1": {"k1", "k2"}}

    def test_label_view_counts_pairs(self):
        view = dv._label_view({f"W{i}": {"a", "b"} for i in range(5)})
        assert view["transactions_with_2_plus_labels"] == 5
        assert view["label_pairs_in_at_least_5_papers"] == 1
        assert view["unique_labels"] == 2

    def test_label_variants(self):
        groups = dv.label_variants({"Neural Networks", "neural network", "self-attention",
                                    "self attention", "unrelated"})
        assert groups == [["Neural Networks", "neural network"],
                          ["self attention", "self-attention"]]

    def test_vocabulary_counts_document_frequency(self, datasets):
        result = dv.clustering_suitability(datasets)
        assert result["usable_documents"] == 2
        assert result["vocabulary_all_terms"] == 4
        assert result["vocabulary_df_at_least_2"] == 2


def test_run_validation_writes_outputs(tmp_path, datasets):
    processed = tmp_path / "processed"
    processed.mkdir()
    for name, frame in datasets.items():
        frame.to_csv(processed / f"{name}.csv", index=False)
    results = dv.run_validation(
        processed, tmp_path / "absent.json", tmp_path / "tables", tmp_path / "figures"
    )
    assert results["quality"]["schema_problems"] == []
    assert (tmp_path / "tables" / "data_quality_summary.json").exists()
    assert (tmp_path / "tables" / "suitability_metrics.json").exists()
    assert (tmp_path / "figures" / "top_labels.png").exists()
    assert not (tmp_path / "figures" / "population_by_year.png").exists()
