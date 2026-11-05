"""Tests for shared preprocessing.

Every record in this file is SYNTHETIC. None of it is collected research data.
"""

from __future__ import annotations

import json

import pandas as pd
import pytest

from src.shared import preprocessing as pp


def synthetic_work(work_id="https://openalex.org/W1", **overrides):
    """Build a fake OpenAlex work shaped like the real API response."""
    index: dict[str, list[int]] = {"the": list(range(0, 40, 2))}
    index.update({f"word{i}": [i] for i in range(1, 40, 2)})
    work = {
        "id": work_id,
        "doi": None,
        "title": "Synthetic paper",
        "publication_year": 2021,
        "publication_date": "2021-03-01",
        "type": "article",
        "language": "en",
        "abstract_inverted_index": index,
        "keywords": [{"id": "https://openalex.org/keywords/k-one", "display_name": "k one"}],
        "topics": [
            {"id": "https://openalex.org/T1", "display_name": "Topic One"},
            {"id": "https://openalex.org/T2", "display_name": "Topic Two"},
        ],
        "primary_topic": {"id": "https://openalex.org/T1", "display_name": "Topic One"},
        "referenced_works": [],
        "cited_by_count": 3,
    }
    work.update(overrides)
    return work


class TestAbstractReconstruction:
    def test_restores_word_order(self):
        assert pp.reconstruct_abstract({"world": [1], "hello": [0]}) == "hello world"

    def test_handles_repeated_words(self):
        index = {"the": [0, 2], "cat": [1], "mat": [3]}
        assert pp.reconstruct_abstract(index) == "the cat the mat"

    @pytest.mark.parametrize("empty", [None, {}])
    def test_empty_index_gives_empty_text(self, empty):
        assert pp.reconstruct_abstract(empty) == ""


class TestIdNormalization:
    @pytest.mark.parametrize(
        "raw",
        [
            "https://openalex.org/W123",
            "https://api.openalex.org/works/W123",
            "https://openalex.org/w123",
            "W123",
            " https://openalex.org/W123/ ",
        ],
    )
    def test_valid_forms(self, raw):
        assert pp.normalize_work_id(raw) == "W123"

    @pytest.mark.parametrize("raw", [None, "", 123, "https://openalex.org/T123", "W12a"])
    def test_invalid_forms(self, raw):
        assert pp.normalize_work_id(raw) is None

    def test_topic_id(self):
        assert pp.normalize_topic_id("https://openalex.org/T10181") == "T10181"


class TestTextCleaning:
    def test_removes_markup_entities_and_whitespace(self):
        assert pp.clean_text("<p>Fish &amp;\n  chips</p>") == "Fish & chips"

    def test_non_string_becomes_empty(self):
        assert pp.clean_text(None) == ""

    def test_strips_abstract_label(self):
        assert pp.clean_abstract("Abstract: We study X.") == "We study X."
        assert pp.clean_abstract("ABSTRACT We study X.") == "We study X."

    def test_keeps_abstract_as_a_real_term(self):
        text = "Abstract Meaning Representation is a formalism."
        assert pp.clean_abstract(text) == text

    def test_strips_repository_header(self):
        text = "Author(s): Doe, Jane | Advisor(s): Roe, Sam | Abstract: We study X."
        assert pp.clean_abstract(text) == "We study X."

    def test_combined_text_drops_urls_only(self):
        combined = pp.combine_text("Title.", "See https://example.org/data for data.")
        assert combined == "Title. See for data."


class TestAbstractStatus:
    def test_missing(self):
        assert pp.abstract_status("") == pp.STATUS_MISSING

    def test_short(self):
        assert pp.abstract_status("too few words here") == pp.STATUS_TOO_SHORT

    def test_non_latin(self):
        assert pp.abstract_status("인공 지능 연구 논문 " * 20) == pp.STATUS_NON_LATIN

    def test_citation_string_is_a_placeholder(self):
        text = (
            "Alice Example, Bob Sample, Carol Fake. Proceedings of the 2019 "
            "Conference on Synthetic Examples and the 3rd Workshop on Fixtures, "
            "pages 1 to 10, held in a place that does not exist at all, 2019."
        )
        assert pp.abstract_status(text) == pp.STATUS_PLACEHOLDER

    def test_normal_abstract_is_ok(self):
        assert pp.abstract_status("We study models " * 12) == pp.STATUS_OK


class TestMissingValues:
    def test_missing_fields_keep_the_row(self):
        work = synthetic_work(
            title=None, abstract_inverted_index=None, keywords=None,
            topics=None, primary_topic=None, referenced_works=None,
            publication_date=None,
        )
        row = pp.build_paper_row(work)
        assert row["paper_id"] == "W1"
        assert row["title"] == ""
        assert row["abstract"] == ""
        assert row["abstract_status"] == pp.STATUS_MISSING
        assert row["keywords"] == "[]"
        assert row["topics"] == "[]"
        assert row["primary_topic"] == ""
        assert row["referenced_works_count"] == 0
        assert row["clustering_eligible"] is False

    def test_title_required_for_clustering(self):
        assert pp.build_paper_row(synthetic_work(title=""))["clustering_eligible"] is False

    def test_parse_list_round_trip(self):
        assert pp.parse_list(pp.to_json_list(["a", "b"])) == ["a", "b"]
        assert pp.parse_list("") == []
        assert pp.parse_list(float("nan")) == []


class TestDuplicates:
    def test_identical_duplicate_is_reported(self):
        unique, issues = pp.deduplicate_works([synthetic_work(), synthetic_work()])
        assert len(unique) == 1
        assert issues[0]["issue"] == "duplicate_identical"

    def test_conflicting_duplicate_keeps_first(self):
        first = synthetic_work(cited_by_count=1)
        second = synthetic_work(cited_by_count=9)
        unique, issues = pp.deduplicate_works([first, second])
        assert unique == [first]
        assert issues[0]["issue"] == "duplicate_conflicting"

    def test_differently_formatted_ids_are_the_same_paper(self):
        unique, _ = pp.deduplicate_works(
            [synthetic_work("https://openalex.org/W1"), synthetic_work("W1")]
        )
        assert len(unique) == 1

    def test_invalid_id_is_reported_not_dropped_silently(self):
        unique, issues = pp.deduplicate_works([synthetic_work("bad-id")])
        assert unique == []
        assert issues[0]["issue"] == "invalid_id"


class TestCitationEdges:
    def test_direction_is_citing_to_cited(self):
        records = [synthetic_work("W1", referenced_works=["https://openalex.org/W2"])]
        edges, _ = pp.build_citation_edges(records)
        assert edges.iloc[0]["citing_paper_id"] == "W1"
        assert edges.iloc[0]["cited_paper_id"] == "W2"

    def test_internal_and_external_references(self):
        records = [
            synthetic_work("W1", referenced_works=["W2", "W99"]),
            synthetic_work("W2"),
        ]
        edges, _ = pp.build_citation_edges(records)
        flags = dict(zip(edges["cited_paper_id"], edges["cited_paper_in_sample"]))
        assert flags == {"W2": True, "W99": False}

    def test_repeated_references_become_one_edge(self):
        records = [synthetic_work("W1", referenced_works=["W2", "https://openalex.org/W2"])]
        edges, _ = pp.build_citation_edges(records)
        assert len(edges) == 1

    def test_unusable_reference_is_counted(self):
        records = [synthetic_work("W1", referenced_works=["not-an-id", "W2"])]
        edges, skipped = pp.build_citation_edges(records)
        assert len(edges) == 1
        assert skipped == 1


class TestPaperTopics:
    def test_sources_stay_distinct(self):
        table = pp.build_paper_topics([synthetic_work()])
        by_source = table.groupby("topic_source")["topic"].agg(list).to_dict()
        assert by_source == {
            pp.SOURCE_KEYWORD: ["k one"],
            pp.SOURCE_PRIMARY_TOPIC: ["Topic One"],
            pp.SOURCE_TOPIC: ["Topic Two"],
        }

    def test_keyword_equal_to_topic_is_kept_separately(self):
        work = synthetic_work(keywords=[{"id": "k", "display_name": "Topic One"}])
        table = pp.build_paper_topics([work])
        assert len(table[table["topic"] == "Topic One"]) == 2

    def test_labels_are_not_altered(self):
        work = synthetic_work(keywords=[{"id": "k", "display_name": "BERT Models"}])
        assert "BERT Models" in set(pp.build_paper_topics([work])["topic"])


class TestPipeline:
    @pytest.fixture
    def outputs(self, tmp_path):
        records = [
            synthetic_work("W1", referenced_works=["W2", "W99"]),
            synthetic_work("W2", abstract_inverted_index=None),
            synthetic_work("W2", abstract_inverted_index=None),
        ]
        raw = tmp_path / "raw.jsonl"
        raw.write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")
        output_dir = tmp_path / "processed"
        before = raw.read_bytes()
        report = pp.run_preprocessing(raw, output_dir)
        return output_dir, report, raw, before

    def test_schemas_match_the_data_dictionary(self, outputs):
        output_dir, *_ = outputs
        expected = {
            "papers": pp.PAPERS_COLUMNS,
            "paper_topics": pp.PAPER_TOPICS_COLUMNS,
            "citation_edges": pp.CITATION_EDGES_COLUMNS,
            "clustering_documents": pp.CLUSTERING_COLUMNS,
        }
        for name, columns in expected.items():
            assert list(pd.read_csv(output_dir / f"{name}.csv").columns) == columns

    def test_required_columns_lead_papers(self):
        assert pp.PAPERS_COLUMNS[:9] == [
            "paper_id", "title", "year", "publication_date", "abstract",
            "keywords", "topics", "primary_topic", "cited_by_count",
        ]

    def test_master_keeps_papers_without_abstracts(self, outputs):
        output_dir, report, *_ = outputs
        papers = pd.read_csv(output_dir / "papers.csv", keep_default_na=False)
        assert sorted(papers["paper_id"]) == ["W1", "W2"]
        assert report["duplicate_records"] == 1

    def test_clustering_subset_has_usable_text_only(self, outputs):
        output_dir, *_ = outputs
        documents = pd.read_csv(output_dir / "clustering_documents.csv")
        assert list(documents["paper_id"]) == ["W1"]

    def test_raw_file_is_not_modified(self, outputs):
        _, _, raw, before = outputs
        assert raw.read_bytes() == before
