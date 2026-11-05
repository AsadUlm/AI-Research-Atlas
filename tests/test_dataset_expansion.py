"""Tests for staged collection, provenance, gates and the citation feasibility code.

Every record in this file is SYNTHETIC. None of it is collected research data,
and no test reaches the network.
"""

from __future__ import annotations

import json
import math

import numpy as np
import pandas as pd
import pytest

from src.shared import ai_definition as ai
from src.shared import citation_feasibility as cf
from src.shared import data_validation as dv
from src.shared import dataset_collection as dc
from src.shared import dataset_comparison as cmp
from src.shared import definition_review as dr
from src.shared import preprocessing as pp

INCLUDED = next(iter(ai.INCLUDED_TOPICS))


def work(number, year=2021):
    return {"id": f"https://openalex.org/W{number}", "publication_year": year}


class FakeSampler:
    """Stands in for the client. Hands out prepared draws, one per call."""

    def __init__(self, draws):
        self.draws = list(draws)
        self.calls = []

    def sample_works(self, expression, size, seed):
        self.calls.append({"expression": expression, "size": size, "seed": seed})
        return self.draws.pop(0)[:size]


class TestDrawYear:
    def test_stops_at_quota_with_one_draw(self):
        client = FakeSampler([[work(1), work(2)]])
        held = {"W9"}
        new, log = dc.draw_year(client, 2021, held, 3, 100)
        assert [r["id"][-2:] for r in new] == ["W1", "W2"]
        assert held == {"W1", "W2", "W9"}
        assert len(log) == 1

    def test_tops_up_with_the_next_seed_after_overlap(self):
        client = FakeSampler([[work(1), work(2)], [work(3)]])
        new, log = dc.draw_year(client, 2021, {"W1"}, 3, 100)
        assert [c["seed"] for c in client.calls] == [100, 101]
        assert [c["size"] for c in client.calls] == [2, 1]
        assert len(new) == 2
        assert log[0]["already_held_or_dropped"] == 1

    def test_records_are_kept_unchanged(self):
        record = {**work(1), "title": "kept"}
        new, _ = dc.draw_year(FakeSampler([[record]]), 2021, set(), 1, 100)
        assert new[0] is record

    def test_wrong_year_is_dropped(self):
        client = FakeSampler([[work(1, year=1999)], [work(2)]])
        new, _ = dc.draw_year(client, 2021, set(), 1, 100)
        assert [r["id"][-2:] for r in new] == ["W2"]

    def test_year_filter_is_sent(self):
        client = FakeSampler([[work(1)]])
        dc.draw_year(client, 2021, set(), 1, 100)
        assert "publication_year:2021" in client.calls[0]["expression"]

    def test_unmet_quota_stops_with_an_error(self):
        client = FakeSampler([[], [], []])
        with pytest.raises(dc.OpenAlexError):
            dc.draw_year(client, 2021, set(), 1, 100, max_draws=3)

    def test_no_draw_when_quota_is_already_met(self):
        client = FakeSampler([])
        assert dc.draw_year(client, 2021, {"W1"}, 1, 100) == ([], [])


class TestStages:
    def test_quotas_reach_the_targets(self):
        years = len(ai.YEARS)
        assert dc.STAGES["5k"].per_year * years == 5005
        assert dc.STAGES["20k"].per_year * years == 20006

    def test_seeds_cannot_collide(self):
        reach = range(dc.MAX_DRAWS_PER_YEAR)
        seen = [dc.PILOT_SEED, *dc.DIAGNOSTIC_SEEDS]
        for stage in dc.STAGES.values():
            seen += [stage.base_seed + i for i in reach]
        assert len(seen) == len(set(seen))

    def test_later_stages_build_on_earlier_ones(self):
        assert dc.earlier_raw_files("5k") == [dc.PILOT_JSONL]
        assert dc.earlier_raw_files("20k") == [dc.PILOT_JSONL, dc.STAGES["5k"].raw_path]

    def test_missing_earlier_stage_stops_the_run(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            dc.held_ids_by_year([tmp_path / "absent.jsonl"])

    def test_existing_stage_is_not_replaced(self, tmp_path, monkeypatch):
        stage = dc.Stage("x", 1, 1, tmp_path / "raw.jsonl", tmp_path / "meta.json")
        stage.raw_path.write_text("original\n", encoding="utf-8")
        stage.metadata_path.write_text('{"kept": true}', encoding="utf-8")
        monkeypatch.setitem(dc.STAGES, "5k", stage)
        assert dc.collect_stage(FakeSampler([]), "5k") == {"kept": True}
        assert stage.raw_path.read_text(encoding="utf-8") == "original\n"

    def test_fingerprint_changes_with_the_definition(self, monkeypatch):
        before = dc.definition_fingerprint()
        monkeypatch.setitem(ai.INCLUDED_TOPICS, "T99999", "Machine Learning")
        assert dc.definition_fingerprint() != before


class TestEnglishCheck:
    ENGLISH = " ".join(["the model of the data is used for this task"] * 5)
    FOREIGN = " ".join(["penelitian ini bertujuan untuk mengetahui hasil belajar siswa"] * 6)

    def test_english_passes(self):
        assert pp.abstract_status(self.ENGLISH) == pp.STATUS_OK

    def test_latin_script_foreign_text_is_flagged(self):
        assert pp.abstract_status(self.FOREIGN) == pp.STATUS_NON_ENGLISH

    def test_short_text_stays_too_short(self):
        assert pp.abstract_status("penelitian ini bertujuan") == pp.STATUS_TOO_SHORT

    def test_empty_text_has_no_share(self):
        assert pp.english_word_share("12 34") == 0.0

    def test_flagged_text_leaves_the_clustering_subset(self):
        record = {
            "id": "W1", "title": "T", "publication_year": 2021,
            "abstract_inverted_index": {w: [i] for i, w in enumerate(self.FOREIGN.split())},
        }
        assert pp.build_paper_row(record)["clustering_eligible"] is False


class TestDatasetVersions:
    def test_pilot_cannot_be_rebuilt_in_place(self):
        with pytest.raises(ValueError):
            pp.run_dataset("pilot")
        with pytest.raises(ValueError):
            dv.run_dataset_validation("pilot")

    def test_preprocessing_requires_explicit_paths(self):
        with pytest.raises(TypeError):
            pp.run_preprocessing()

    def test_versions_are_nested(self):
        pilot, five, main = (dict(pp.DATASETS[k].sources) for k in ("pilot", "5k", "main"))
        assert set(pilot) < set(five) < set(main)

    def test_weights_invert_the_sampling_fraction(self):
        metadata = {"per_year": [{"year": 2021, "population_matching_filter": 1000, "collected": 10}]}
        assert pp.sampling_weights(metadata) == {2021: 100.0}

    def test_required_columns_are_unchanged(self):
        assert pp.PAPERS_COLUMNS[0] == "paper_id"
        assert not set(pp.PROVENANCE_COLUMNS) & set(pp.PAPERS_COLUMNS)


class TestRunDataset:
    def test_provenance_manifest_and_verification(self, tmp_path, monkeypatch):
        raws = {"a": tmp_path / "a.jsonl", "b": tmp_path / "b.jsonl"}
        abstract = {w: [i] for i, w in enumerate(("the of and to in " * 8).split())}
        record = {
            "publication_year": 2021, "title": "T", "abstract_inverted_index": abstract,
            "primary_topic": {"id": f"https://openalex.org/{INCLUDED}", "display_name": "P"},
        }
        raws["a"].write_text(json.dumps({"id": "W1", **record}) + "\n", encoding="utf-8")
        raws["b"].write_text(
            "\n".join(json.dumps({"id": f"W{i}", **record}) for i in (1, 2)) + "\n",
            encoding="utf-8",
        )
        meta = tmp_path / "meta.json"
        meta.write_text(
            json.dumps(
                {
                    "definition": {"fingerprint": dc.definition_fingerprint()},
                    "collection_timestamp_utc": "synthetic",
                    "per_year": [
                        {"year": 2021, "population_matching_filter": 200, "collected": 2}
                    ],
                }
            ),
            encoding="utf-8",
        )
        out = tmp_path / "out"
        spec = pp.DatasetSpec("v", (("a", raws["a"]), ("b", raws["b"])), out, meta)
        monkeypatch.setitem(pp.DATASETS, "test", spec)

        report = pp.run_dataset("test")
        papers = pd.read_csv(out / "papers.csv", keep_default_na=False).set_index("paper_id")

        assert report["duplicate_records"] == 1
        assert papers.loc["W1", "sampling_stage"] == "a"
        assert papers.loc["W2", "sampling_stage"] == "b"
        assert set(papers["sampling_weight"]) == {100.0}
        assert cmp.verify_manifest(out) == []

        (out / "papers.csv").write_text("changed", encoding="utf-8")
        assert cmp.verify_manifest(out) == ["papers.csv: hash differs"]

    def test_missing_raw_file_explains_itself(self, tmp_path, monkeypatch):
        spec = pp.DatasetSpec("v", (("a", tmp_path / "absent.jsonl"),), tmp_path, tmp_path / "m")
        monkeypatch.setitem(pp.DATASETS, "test", spec)
        with pytest.raises(FileNotFoundError, match="not tracked by Git"):
            pp.run_dataset("test")


def gate_inputs(**overrides):
    papers = pd.DataFrame({"paper_id": ["W1", "W2"]})
    conformance = {
        "papers_outside_topic_list": 0, "papers_outside_years": 0,
        "papers_with_other_type": 0, "papers_with_other_language": 0, "years_off_quota": {},
    }
    fit = pd.DataFrame(
        [{"abstract_gap_points": 1.0, "topic_fit_p": 0.5, "type_fit_p": 0.5, "references_z": 1.0}]
    )
    repeats = {"papers_in_repeated_abstract_groups_pct": 0.0}
    inputs = {
        "papers": papers, "problems": [], "conformance": conformance, "fit": fit,
        "repeats": repeats, "usable_pct": 75.0,
    }
    inputs.update(overrides)
    return inputs


def failed(**overrides):
    return [g["gate"] for g in dv.stage_gates(**gate_inputs(**overrides)) if not g["passed"]]


class TestGates:
    def test_clean_dataset_passes_every_gate(self):
        assert failed() == []

    def test_each_failure_is_reported(self):
        duplicates = pd.DataFrame({"paper_id": ["W1", "W1"]})
        assert failed(papers=duplicates) == ["unique paper IDs"]
        assert failed(problems=["x"]) == ["schema valid"]
        assert failed(usable_pct=69.0) == ["usable text"]

    def test_fit_gate_uses_the_exact_p_value(self):
        fit = gate_inputs()["fit"].assign(type_fit_p=2 / 2001)
        assert failed(fit=fit) == ["sample fits population"]

    def test_references_gate(self):
        fit = gate_inputs()["fit"].assign(references_z=-3.6)
        assert failed(fit=fit) == ["references match population"]

    def test_year_off_quota_fails(self):
        conformance = {**gate_inputs()["conformance"], "years_off_quota": {2021: 9}}
        assert failed(conformance=conformance) == ["yearly quotas met"]

    def test_paper_outside_definition_fails(self):
        conformance = {**gate_inputs()["conformance"], "papers_outside_topic_list": 1}
        assert failed(conformance=conformance) == ["definition respected"]


class TestRepresentativeness:
    def test_matching_sample_fits(self):
        population = pd.Series({"a": 500, "b": 500})
        observed = pd.Series({"a": 50, "b": 50})
        fit = dv._distribution_fit(observed, population, np.random.default_rng(1))
        assert fit["tvd"] == 0
        assert fit["p_value"] > 0.5

    def test_skewed_sample_is_detected(self):
        population = pd.Series({"a": 500, "b": 500})
        observed = pd.Series({"a": 90, "b": 10})
        fit = dv._distribution_fit(observed, population, np.random.default_rng(1))
        assert fit["tvd"] == pytest.approx(0.4)
        assert fit["p_value"] < 0.01

    def test_group_missing_from_population_is_counted(self):
        population = pd.Series({"a": 1000})
        observed = pd.Series({"a": 9, "z": 1})
        fit = dv._distribution_fit(observed, population, np.random.default_rng(1))
        assert fit["sample_records_outside_population_groups"] == 1


class TestSampleChecks:
    def papers(self):
        return pd.DataFrame(
            {
                "paper_id": ["W1", "W2", "W3"],
                "year": [2021, 2021, 2022],
                "title": ["Same", "same!", "Other"],
                "abstract": ["Repeated text.", "repeated text", "Unique"],
                "abstract_status": ["ok", "ok", "ok"],
                "primary_topic_id": [INCLUDED, INCLUDED, "T1"],
                "publication_type": ["article", "article", "dataset"],
                "language": ["en", "en", "fr"],
            }
        )

    def test_conformance_counts_each_breach(self):
        metadata = {
            "definition": {
                "included_topic_ids": [INCLUDED],
                "publication_types": ["article"],
                "language": "en",
            },
            "per_year": [{"year": 2021, "target": 2}, {"year": 2022, "target": 2}],
        }
        result = dv.definition_conformance(self.papers(), metadata)
        assert result["papers_outside_topic_list"] == 1
        assert result["papers_with_other_type"] == 1
        assert result["papers_with_other_language"] == 1
        assert result["years_off_quota"] == {2022: 1}

    def test_repeats_ignore_case_and_punctuation(self):
        result = dv.text_repeats(self.papers())
        assert result["repeated_abstract_groups"] == 1
        assert result["papers_in_repeated_abstract_groups"] == 2
        assert result["repeated_title_groups"] == 1

    def test_pair_share_never_means_a_single_paper(self):
        baskets = {f"P{i}": {f"a{i}", f"b{i}"} for i in range(100)}
        assert dv._label_view(baskets)["label_pairs_in_at_least_0_1pct_of_papers"] == 0


class TestCitationGraph:
    def records(self):
        return [
            {"id": "W1", "publication_year": 2021, "publication_date": "2021-01-01",
             "referenced_works": ["https://openalex.org/W2", "W2", "W1", "W99"]},
            {"id": "W2", "publication_year": 2019, "publication_date": "2019-01-01",
             "referenced_works": []},
            {"id": "W3", "publication_year": 2020, "publication_date": "2020-01-01",
             "referenced_works": []},
        ]

    def test_references_are_cleaned(self):
        assert cf.references_of(self.records()[0]) == ["W2", "W99"]

    def test_direction_dates_and_outside_count(self):
        nodes, edges, outside = cf.build_graph(self.records())
        assert len(nodes) == 3
        assert outside == 1
        edge = edges.iloc[0]
        assert (edge["citing_paper_id"], edge["cited_paper_id"]) == ("W1", "W2")
        assert (edge["citing_date"], edge["cited_date"]) == ("2021-01-01", "2019-01-01")

    def test_metrics(self):
        nodes, edges, outside = cf.build_graph(self.records())
        metrics = cf.graph_metrics(nodes, edges, outside)
        assert metrics["directed_edges"] == 1
        assert metrics["isolated_nodes"] == 1
        assert metrics["weak_components"] == 2
        assert metrics["largest_component_nodes"] == 2
        assert metrics["density"] == pytest.approx(1 / 6)
        assert metrics["dangling_nodes_no_outgoing"] == 2
        assert metrics["references_outside_graph"] == 1
        assert metrics["share_of_references_inside_pct"] == 50.0
        assert metrics["edges_citing_year_before_cited_year"] == 0

    def test_backward_edge_is_counted_not_dropped(self):
        records = [
            {"id": "W1", "publication_year": 2019, "publication_date": "2019-01-01",
             "referenced_works": ["W2"]},
            {"id": "W2", "publication_year": 2021, "publication_date": "2021-01-01",
             "referenced_works": []},
        ]
        nodes, edges, outside = cf.build_graph(records)
        assert cf.graph_metrics(nodes, edges, outside)["edges_citing_year_before_cited_year"] == 1

    def test_reciprocal_pairs(self):
        records = [
            {"id": "W1", "publication_year": 2021, "referenced_works": ["W2"]},
            {"id": "W2", "publication_year": 2021, "referenced_works": ["W1"]},
        ]
        nodes, edges, outside = cf.build_graph(records)
        assert cf.graph_metrics(nodes, edges, outside)["reciprocal_pairs"] == 1

    def test_snapshot_uses_the_citing_date(self):
        records = [
            {"id": "W1", "publication_year": 2024, "publication_date": "2024-01-01",
             "referenced_works": ["W2"]},
            {"id": "W2", "publication_year": 2020, "publication_date": "2020-01-01",
             "referenced_works": []},
        ]
        nodes, edges, outside = cf.build_graph(records)
        assert cf.graph_metrics(nodes, edges, outside)["edges_as_of_2023_12_31"] == 0

    def test_batches_are_sorted_and_bounded(self):
        chunks = list(cf.batches([f"W{i:03}" for i in range(250, 0, -1)]))
        assert [len(c) for c in chunks] == [100, 100, 50]
        assert chunks[0][0] == "W001"

    @pytest.mark.parametrize(
        ("change", "expected"),
        [
            ({}, True),
            ({"publication_year": 2018}, False),
            ({"type": "dataset"}, False),
            ({"language": "fr"}, False),
            ({"is_retracted": True}, False),
            ({"primary_topic": {"id": "https://openalex.org/T1"}}, False),
            ({"primary_topic": None}, False),
        ],
    )
    def test_definition_membership(self, change, expected):
        record = {
            "publication_year": 2021, "type": "article", "language": "en",
            "is_retracted": False,
            "primary_topic": {"id": f"https://openalex.org/{INCLUDED}"},
        }
        assert cf.in_definition({**record, **change}) is expected

    def test_scale_estimate(self):
        rows = pd.DataFrame(
            {
                "year": [2021, 2021],
                "area": ["Robotics", "Robotics"],
                "references": [10, 10],
                "inside_definition": [2, 2],
                "inside_same_area": [1, 1],
            }
        )
        sample = pd.DataFrame(
            {"year": [2021], "area": ["Robotics"], "referenced_works_count": [10]}
        )
        population = pd.DataFrame({"year": [2021], "population_definition": [1000]})
        summary, table = cf.estimate_scale(rows, sample, population, pd.Series({"Robotics": 500}))
        whole = table.iloc[0]
        assert whole["expected_internal_edges"] == 2000
        assert whole["credits"] == 10
        assert whole["edges_low"] == whole["edges_high"] == 2000
        assert summary["share_of_references_inside_definition_pct"] == 20.0
        assert table.iloc[1]["expected_internal_edges"] == 500

    def test_cross_check_prediction(self):
        seeds = [
            {"publication_year": 2021, "referenced_works": ["W1", "W2"], "id": "W9"},
        ]
        target = {
            "publication_year": 2021, "type": "article", "language": "en",
            "primary_topic": {"id": f"https://openalex.org/{INCLUDED}"},
        }
        sample = pd.DataFrame({"year": [2021], "referenced_works_count": [1000]})
        predicted = cf.predicted_sample_edges(seeds, {"W1": target}, sample, {2021: 0.1})
        assert math.isclose(predicted, 1000 * 0.5 * 0.1)


class TestDefinitionReview:
    def row(self, **overrides):
        base = {
            "topic_id": "T0", "decision": "include", "works_2019_2025": 5000,
            "ai_terms_share": 0.9, "works_all_years": 9000,
        }
        return pd.Series({**base, **overrides})

    def test_nothing_to_flag(self):
        assert dr.coverage_note(self.row()) == ""

    def test_low_share_included_topic_is_flagged(self):
        assert "off-topic" in dr.coverage_note(self.row(ai_terms_share=0.1))

    def test_high_share_excluded_topic_is_flagged(self):
        note = dr.coverage_note(self.row(decision="exclude", ai_terms_share=0.8))
        assert "recall gap" in note

    def test_small_topics_are_not_flagged_by_share(self):
        assert dr.coverage_note(self.row(ai_terms_share=0.1, works_2019_2025=50)) == ""

    def test_empty_topic_is_flagged(self):
        note = dr.coverage_note(self.row(works_2019_2025=0, ai_terms_share=float("nan")))
        assert "No works" in note

    def test_every_included_area_has_a_reason(self):
        assert set(ai.INCLUDED_TOPICS.values()) <= set(dr.INCLUSION_REASONS)

    def test_notes_only_name_reviewed_topics(self):
        assert set(dr.TOPIC_NOTES) <= set(ai.INCLUDED_TOPICS) | set(ai.EXCLUDED_TOPICS)
