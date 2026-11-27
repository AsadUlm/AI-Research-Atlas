from __future__ import annotations

import json
import socket
from html import unescape

import pandas as pd
import pytest
import requests

pytest.importorskip("streamlit")
pytest.importorskip("plotly")

from streamlit.testing.v1 import AppTest

from dashboard.data import (
    GENERAL,
    NLP,
    NLP_DATA,
    PAGERANK,
    ROOT,
    InputError,
    filter_rules,
    record,
    score_sample,
    table,
)
from dashboard.presentation import number, percent

APP = ROOT / "dashboard" / "app.py"


def test_csv_requires_real_schema_and_reports_missing_source(tmp_path):
    with pytest.raises(InputError, match="Install the NLP citation release"):
        table(f"{NLP_DATA}/nodes.csv", ("paper_id",), tmp_path)
    (tmp_path / "table.csv").write_text("wrong_header\nvalue\n", encoding="utf-8")
    with pytest.raises(InputError, match="missing required columns"):
        table("table.csv", ("paper_id",), tmp_path)


def test_different_dataset_versions_remain_distinguishable(tmp_path):
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"version": GENERAL}), encoding="utf-8")
    assert (
        record(manifest.name, ("version",), tmp_path, version=("version", GENERAL))[
            "version"
        ]
        == GENERAL
    )
    with pytest.raises(InputError, match=NLP):
        record(manifest.name, ("version",), tmp_path, version=("version", NLP))


def test_metrics_and_filter_boundaries():
    assert number(465175) == "465,175"
    assert percent(58 / 78, 2) == "74.36%"
    rows = pd.DataFrame(
        {
            "antecedent": ["T1", "T2", "T3"],
            "consequent": ["T4", "T5", "T6"],
            "discovery_support": [0.005, 0.006, 0.005],
            "discovery_confidence": [0.4, 0.39, 0.5],
            "discovery_lift": [3.0, 2.0, 1.5],
            "persistent": [True, True, False],
        }
    )
    assert filter_rules(rows, 0.005, 0.4, 1.5, False).antecedent.tolist() == [
        "T1",
        "T3",
    ]
    assert filter_rules(rows, 0.005, 0.4, 1.5, True).antecedent.tolist() == ["T1"]
    assert filter_rules(rows, 0.01, 0.4, 1.5, False).empty


def test_score_sample_keeps_original_ids_and_is_bounded(tmp_path):
    dest = tmp_path / PAGERANK
    dest.mkdir(parents=True)
    ids = [f"W{10000000 + i}" for i in range(1_900)]
    fixture = pd.DataFrame(
        {
            "paper_id": ids,
            "year": 2023,
            "in_degree": 1,
            "pagerank_beta_0.85": 0.00001,
            "rank_pagerank": list(range(1, 1901)),
            "rank_in_degree": 1,
        }
    )
    fixture.to_csv(dest / "pagerank_scores.csv.gz", index=False)
    actual = score_sample(1900, tmp_path)
    assert len(actual) == 1600
    assert actual.paper_id.iloc[:150].tolist() == ids[:150]
    assert actual.paper_id.iloc[-1] == ids[-1]
    assert actual.paper_id.is_unique


@pytest.fixture
def real_app(monkeypatch):
    if not (ROOT / NLP_DATA / "dataset_manifest.json").exists():
        pytest.skip(
            "Install the frozen NLP release to run dashboard integration tests."
        )

    def unexpected(*args, **kwargs):
        raise AssertionError(
            "Dashboard rendering attempted network access or model fitting."
        )

    monkeypatch.setattr(requests.Session, "request", unexpected)
    monkeypatch.setattr(socket, "create_connection", unexpected)
    try:
        from sklearn.cluster import KMeans
    except ImportError:
        pass  # The viewer itself does not depend on scikit-learn.
    else:
        monkeypatch.setattr(KMeans, "fit", unexpected)
        monkeypatch.setattr(KMeans, "fit_predict", unexpected)
    return AppTest.from_file(str(APP), default_timeout=20).run()


def navigate(app, page):
    app.radio(key="section").set_value(page).run()
    assert not app.exception
    assert not app.error


def visible_explanations(app):
    return unescape("\n".join(element.proto.body for element in app.get("html")))


def test_all_sections_render_offline_without_refitting(real_app):
    assert not real_app.exception and not real_app.error
    for page in [
        "Research clusters",
        "Topic associations",
        "Citation influence",
        "Cross-method insights",
        "Research overview",
    ]:
        navigate(real_app, page)
        copy = visible_explanations(real_app)
        assert "What am I looking at?" in copy
        assert "Key finding" in copy
        assert any(e.label == "How was this calculated?" for e in real_app.expander)


def test_overview_distinguishes_the_corpora_and_chart_scales(real_app):
    copy = visible_explanations(real_app)
    for text in (GENERAL, NLP, "20,006", "465,175", "4,855,398", "2,246,232"):
        assert text in copy
    assert "upper line is flat by design" in copy
    assert "Each panel has its own vertical scale" in copy
    spec = json.loads(real_app.get("plotly_chart")[0].proto.spec)
    assert [trace["name"] for trace in spec["data"]] == [
        "Fixed annual sample quota",
        "Indexed works in 11 NLP topics",
    ]


def test_cluster_control_and_annual_eligible_denominator(real_app):
    navigate(real_app, "Research clusters")
    real_app.selectbox(key="cluster").set_value(1).run()
    assert not real_app.exception
    assert real_app.dataframe[0].value["paper_id"].str.fullmatch(r"W\d+").all()
    copy = visible_explanations(real_app)
    assert "14,990 of 20,006 papers analyzed" in copy
    assert "5,016" in copy and "substantial overlap" in copy
    assert "Model-selection seed ARI" in copy
    assert "Final-model development seed ARI" in copy
    assert "10.6% (210/1,974)" in copy
    assert "18.5% (404/2,187)" in copy
    from dashboard.views import cluster_share_figure

    counts = pd.DataFrame(
        {
            "year": [2019, 2020],
            "cluster_id": [1, 1],
            "count": [10, 12],
            "eligible_documents": [100, 60],
            "sampled_papers": [200, 200],
            "within_year_share": [0.1, 0.2],
        }
    )
    trace = cluster_share_figure(counts, 1, None).data[0]
    assert list(trace.y) == [0.1, 0.2]
    assert trace.customdata.tolist() == [[10, 100], [12, 60]]


def test_rule_empty_state_and_keyword_switch(real_app):
    navigate(real_app, "Topic associations")
    assert "Filter saved discovery rules" in [h.value for h in real_app.header]
    assert "without rerunning Apriori" in visible_explanations(real_app)
    assert real_app.dataframe[1].value["Period"].tolist() == [
        "Discovery · 2019–2023",
        "Held-out · 2024–2025",
    ]
    real_app.toggle(key="persistent_only").set_value(True).run()
    assert "58 matching rules" in [h.value for h in real_app.header]
    assert "58 of 78 topic rules" in visible_explanations(real_app)
    real_app.number_input(key="rule_support").set_value(99.0).run()
    assert not real_app.exception
    assert any("No rules match" in item.value for item in real_app.info)
    real_app.number_input(key="rule_support").set_value(0.0).run()
    real_app.radio(key="label_source").set_value("Keywords").run()
    assert not real_app.exception
    assert any("exploratory" in item.value for item in real_app.info)
    assert "19 matching rules" in [h.value for h in real_app.header]
    assert "discovery_count" in real_app.dataframe[0].value


def test_page_rank_controls_and_paper_identity(real_app):
    navigate(real_app, "Citation influence")
    copy = visible_explanations(real_app)
    for text in (
        "Full-census works",
        "465,175",
        "Historical ranking candidates",
        "254,867",
        "2,246,232",
        "Spearman 0.50508, Precision@100 0.66, NDCG@100 0.41932",
        "Spearman 0.57733, Precision@100 1.00, NDCG@100 0.72119",
    ):
        assert text in copy
    overall_paper = real_app.selectbox(key="citation_paper").value
    real_app.selectbox(key="citation_cohort").set_value("2023").run()
    assert real_app.selectbox(key="top_paper_group").value == "all"
    assert real_app.selectbox(key="citation_paper").value == overall_paper
    assert "66,223 historical candidates" in visible_explanations(real_app)
    real_app.selectbox(key="top_paper_group").set_value("2023").run()
    assert real_app.selectbox(key="citation_cohort").value == "2023"
    real_app.selectbox(key="citation_paper").select_index(1).run()
    assert not real_app.exception
    assert real_app.selectbox(key="citation_paper").value.startswith("W")


def test_cross_method_support_filter(real_app):
    navigate(real_app, "Cross-method insights")
    assert len(real_app.selectbox(key="cross_rule").options) == 10
    copy = visible_explanations(real_app)
    for text in (
        "1,560",
        "20 clusters × 78 topic rules",
        "14,990",
        "40.4 percentage points",
    ):
        assert text in copy
    for text in (
        "Historical candidates</span><strong>50",
        "Eligible held-out tests</span><strong>18",
        "Holm-supported</span><strong>10",
    ):
        assert text in copy
    assert any("Language & speech processing, LMs" in c.value for c in real_app.caption)
    assert "307 / 513 (59.8%)" in real_app.dataframe[0].value["Within cluster"].tolist()
    assert "53 / 273 (19.4%)" in real_app.dataframe[0].value["Other eligible"].tolist()
    real_app.toggle(key="cross_supported").set_value(False).run()
    assert not real_app.exception
    assert len(real_app.selectbox(key="cross_rule").options) > 10
    control = real_app.selectbox(key="cross_rule")
    descriptive = next(
        i
        for i, label in enumerate(control.options)
        if label.startswith("C14 · Bayesian Methods")
    )
    control.select_index(descriptive).run()
    assert "Descriptive only" in visible_explanations(real_app)
    assert "11 / 11 (100.0%)" in real_app.dataframe[0].value["Within cluster"].tolist()


def test_missing_sources_report_action_without_crashing(real_app, monkeypatch):
    from dashboard import views

    original = views.table

    def table_with_missing_rules(relative, required):
        if relative.endswith("temporal_rule_validation.csv"):
            raise InputError(f"Missing {relative}. Restore the saved artifact.")
        return original(relative, required)

    monkeypatch.setattr(views, "table", table_with_missing_rules)
    real_app.radio(key="section").set_value("Topic associations").run()
    assert not real_app.exception
    assert "temporal_rule_validation.csv" in real_app.error[0].value
    assert "dashboard/README.md" in real_app.info[0].value
