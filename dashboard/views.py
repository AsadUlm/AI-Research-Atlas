"""Research views built from verified saved outputs."""

from __future__ import annotations

import math

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from dashboard import presentation as ui
from dashboard.data import (
    APRIORI,
    GENERAL,
    INTEGRATED,
    KMEANS,
    NLP,
    NLP_DATA,
    PAGERANK,
    InputError,
    filter_rules,
    record,
    score_sample,
    table,
)

K_TABLES = f"{KMEANS}/tables"
HISTORICAL = "2019–2023"
LATER = "2024–2025"
CUTOFF = "2023-12-31"
METRICS = {
    "spearman": "Spearman ρ",
    "precision_at_100": "Precision@100",
    "ndcg_at_100": "NDCG@100",
}
RANKINGS = {"pagerank_beta_0.85": "PageRank (β = 0.85)", "in_degree": "In-degree"}
RULE_COLUMNS = (
    "antecedent",
    "consequent",
    "discovery_count",
    "heldout_count",
    "persistent",
    *(
        f"{period}_{metric}"
        for period in ("discovery", "heldout")
        for metric in ("support", "confidence", "lift")
    ),
)
YEARLY_COLUMNS = (
    "year",
    "cluster_id",
    "count",
    "eligible_documents",
    "sampled_papers",
    "within_year_share",
)
CROSS_COLUMNS = (
    "cluster_id",
    "antecedent",
    "consequent",
    "nominated_historical",
    "adequate_heldout",
    "persisted_positive_holm",
    "p_heldout_holm",
    *(
        f"{prefix}{metric}_{period}"
        for prefix in ("", "rest_")
        for period in ("historical", "heldout")
        for metric in (
            "confidence",
            "confidence_ci_low",
            "confidence_ci_high",
            "n_a",
            "n_ab",
        )
    ),
)


def clustering_model() -> dict:
    return record(
        f"{KMEANS}/models/model_card.json",
        ("k", "model_fingerprint"),
        version=("dataset_version", GENERAL),
    )


def apr_summary(base: str) -> dict:
    return record(
        f"{base}/run_summary.json",
        (
            "n_papers",
            "n_rules",
            "n_discovery",
            "n_heldout",
            "n_persistent_rules",
            "config",
        ),
        version=("source_dataset_version", GENERAL),
    )


def citation_inputs() -> tuple[dict, dict]:
    identity = record(
        f"{NLP_DATA}/dataset_manifest.json",
        ("status", "records", "topic_ids"),
        version=("version", NLP),
    )
    if identity["status"] != "complete":
        raise InputError(
            "Install the completed NLP citation census to open this section."
        )
    run = record(
        f"{PAGERANK}/run_summary.json",
        ("graph", "cutoff", "heldout", "reference_beta", "inputs"),
        version=("dataset_version", NLP),
    )
    if (run["graph"], run["cutoff"], run["reference_beta"]) != (
        "nlp_census_2023",
        CUTOFF,
        0.85,
    ):
        raise InputError(
            "Restore the verified strict 2023 PageRank run with reference beta 0.85."
        )
    files = identity.get("files", {})
    expected = (
        "historical_nodes.csv",
        "historical_edges.csv",
        "heldout_reference_edges.csv",
    )
    if any(
        run["inputs"].get(f"{NLP_DATA}/{name}") != files.get(name, {}).get("sha256")
        or name not in files
        for name in expected
    ):
        raise InputError(
            "The historical PageRank input hashes disagree with the installed NLP manifest."
        )
    return identity, run["heldout"]


def heldout() -> pd.DataFrame:
    frame = table(
        f"{PAGERANK}/heldout_evaluation.csv",
        (
            "variant",
            "cutoff",
            "year_group",
            "ranking",
            "n_nodes",
            "n_relevant",
            "n_with_future_citation",
            *METRICS,
        ),
    )
    return frame.loc[
        frame.variant.eq("full")
        & frame.cutoff.eq(CUTOFF)
        & frame.ranking.isin(RANKINGS)
    ].copy()


def performance(frame: pd.DataFrame, group: str) -> pd.DataFrame:
    selection = frame.loc[frame.year_group.eq(group)]
    if sorted(selection.ranking) != sorted(RANKINGS):
        raise InputError(
            f"Restore the PageRank and in-degree evaluation rows for {group}."
        )
    return selection.set_index("ranking").loc[list(RANKINGS)]


def overview() -> None:
    model, topic = clustering_model(), apr_summary(APRIORI)
    manifest, _ = citation_inputs()
    nlp = manifest["records"]
    topic_count = len(manifest["topic_ids"])
    main = performance(heldout(), "all")
    integrated = record(
        f"{INTEGRATED}/reproduction.json",
        ("heldout_persisted_holm",),
        version=("dataset_version", GENERAL),
    )
    cohort = table(f"{K_TABLES}/cluster_yearly_distribution.csv", YEARLY_COLUMNS)
    sample = (
        cohort[["year", "sampled_papers", "eligible_documents"]]
        .drop_duplicates()
        .sort_values("year")
    )
    census = table(f"{NLP_DATA}/coverage_by_year.csv", ("year", "papers"))
    if (
        sample.sampled_papers.sum() != topic["n_papers"]
        or sample.sampled_papers.nunique() != 1
        or census.papers.sum() != nlp["nodes"]
    ):
        raise InputError("Yearly coverage totals disagree with the saved sources.")
    quota = int(sample.sampled_papers.iloc[0])
    eligible = int(sample.eligible_documents.sum())
    quota_label = "Fixed annual sample quota"
    census_label = f"Indexed works in {topic_count} NLP topics"

    intro, visual = st.columns([1, 1.04], gap="large")
    with intro:
        ui.heading(
            "Data mining research · 2019–2025",
            "AI Research Atlas",
            "A year-balanced AI sample supports text clustering and topic associations. "
            "A separate NLP citation census supports network analysis.",
            hero=True,
        )
        st.header("Two datasets, three complementary methods")
        ui.source(
            "The two collections cover different populations and use different collection designs."
        )
    with visual, st.container(border=True):
        st.header("Two corpora across seven years")
        ui.source(
            f"The upper line is flat by design: {quota:,} papers were sampled each year. "
            "The lower line counts indexed NLP works. Each panel has its own vertical scale."
        )
        fig = make_subplots(
            rows=2,
            cols=1,
            shared_xaxes=True,
            subplot_titles=(quota_label, census_label),
            vertical_spacing=0.23,
        )
        fig.add_trace(
            go.Scatter(
                x=sample.year,
                y=sample.sampled_papers,
                mode="lines+markers",
                name=quota_label,
                line={"color": ui.CYAN, "width": 2.5},
                hovertemplate="%{x}: %{y:,} sampled papers<extra></extra>",
            ),
            row=1,
            col=1,
        )
        fig.add_trace(
            go.Scatter(
                x=census.year,
                y=census.papers,
                mode="lines+markers",
                name=census_label,
                line={"color": ui.VIOLET, "width": 2.5},
                fill="tozeroy",
                fillcolor="rgba(182,163,252,.13)",
                hovertemplate="%{x}: %{y:,} census works<extra></extra>",
            ),
            row=2,
            col=1,
        )
        fig.update_yaxes(title_text="Papers", range=[0, quota * 1.2], row=1, col=1)
        fig.update_yaxes(title_text="Works", rangemode="tozero", row=2, col=1)
        fig.update_xaxes(dtick=1)
        fig.update_xaxes(title_text="Publication year", row=2, col=1)
        fig.update_layout(showlegend=False)
        fig.update_annotations(font_size=13)
        ui.chart(fig, "corpus-years", height=276)

    left, right = st.columns(2, gap="medium")
    with left:
        st.header("General AI sample")
        ui.source(f"{GENERAL} · Year-stratified OpenAlex sample")
        ui.metrics(
            [
                (
                    "Sampled papers",
                    ui.number(topic["n_papers"]),
                    f"{quota:,} sampled each year from {sample.year.min()} to {sample.year.max()}.",
                ),
                (
                    "Text clusters",
                    str(model["k"]),
                    f"Groups learned from {eligible:,} papers with usable text.",
                ),
                (
                    "Topic rules",
                    str(topic["n_rules"]),
                    f"Directional topic rules discovered in {HISTORICAL}.",
                ),
            ],
            "atlas-cyan",
        )
    with right:
        st.header("NLP citation census")
        ui.source(f"{NLP} · {topic_count} selected OpenAlex topics")
        ui.metrics(
            [
                (
                    "Census works",
                    ui.number(nlp["nodes"]),
                    "Unique works matching the selected NLP topics.",
                ),
                (
                    "Internal citations",
                    ui.number(nlp["edges"]),
                    "Links between works within the NLP census.",
                ),
                (
                    "Held-out citations",
                    ui.number(nlp["heldout_edges"]),
                    f"Links from {LATER} works used to evaluate historical rankings.",
                ),
            ],
            "atlas-violet",
        )

    ui.evidence(
        "Key finding",
        f"K-Means identified {model['k']} overlapping text themes, and "
        f"{topic['n_persistent_rules']} of {topic['n_rules']} Apriori topic rules persisted. "
        f"On the NLP network, historical in-degree reached Spearman {main.loc['in_degree', 'spearman']:.3f} "
        f"compared with {main.loc['pagerank_beta_0.85', 'spearman']:.3f} for PageRank.",
    )
    with st.expander("How was this calculated?"):
        st.write(
            f"The {GENERAL} sample contributes one fixed quota per publication year. K-Means uses the "
            "usable title and abstract subset, while Apriori uses one label transaction per sampled paper. "
            f"Apriori discovers rules in {HISTORICAL} and checks the same thresholds in {LATER}. "
            f"The combined analysis supported {integrated['heldout_persisted_holm']} cluster-specific "
            "comparisons after Holm correction."
        )
        st.write(
            f"The {NLP} census counts each unique OpenAlex work matching any of {topic_count} selected topics. "
            "Its full graph counts links between those works. PageRank and in-degree use the strict graph through "
            f"December 2023 and are evaluated with citations from {LATER} publications. These counts reflect the "
            "frozen query, metadata and reference coverage."
        )


def cluster_share_figure(
    yearly: pd.DataFrame, selected: int, other: int | None
) -> go.Figure:
    fig = go.Figure()
    for k, color in [(selected, ui.CYAN), (other, ui.VIOLET)]:
        if k is None:
            continue
        rows = yearly.loc[yearly.cluster_id.eq(k)].sort_values("year")
        fig.add_scatter(
            x=rows.year,
            y=rows.within_year_share,
            mode="lines+markers",
            name=f"C{k}",
            customdata=rows[["count", "eligible_documents"]],
            line={"color": color, "width": 3},
            hovertemplate="%{x}: %{y:.1%}<br>%{customdata[0]:,} / %{customdata[1]:,} eligible<extra>%{fullData.name}</extra>",
        )
    fig.add_vrect(
        x0=2023.5,
        x1=2025.3,
        fillcolor=ui.VIOLET,
        opacity=0.08,
        line_width=0,
        layer="below",
    )
    fig.update_xaxes(title_text="Publication year", dtick=1)
    fig.update_yaxes(title_text="Eligible share", tickformat=".0%", rangemode="tozero")
    return fig


def clusters() -> None:
    model = clustering_model()
    columns = (
        "cluster_id",
        "paper_count",
        "suggested_label",
        "label_status",
        "top_primary_topics",
    )
    summary = table(f"{K_TABLES}/cluster_summary.csv", columns).sort_values(
        "cluster_id"
    )
    if summary.cluster_id.nunique() != model["k"] or len(summary) != model["k"]:
        raise InputError(
            "Cluster summary does not match the saved model's cluster inventory."
        )
    yearly = table(f"{K_TABLES}/cluster_yearly_distribution.csv", YEARLY_COLUMNS)
    grid = table(
        f"{K_TABLES}/k_selection_summary.csv",
        (
            "representation",
            "k",
            "selected",
            "silhouette_val_mean",
            "seed_ari_mean",
            "admissible",
        ),
    )
    selected_grid = grid.loc[grid.selected.eq(True)]
    evaluation = record(
        f"{KMEANS}/reports/heldout_evaluation.json",
        ("seed_ari_development", "silhouette_heldout_frozen_model"),
    )
    if len(selected_grid) != 1 or selected_grid.iloc[0].k != model["k"]:
        raise InputError("The selected grid row disagrees with the frozen model.")
    selected_grid = selected_grid.iloc[0]
    labels = {
        r.cluster_id: f"C{r.cluster_id} · {r.suggested_label}"
        for r in summary.itertuples()
    }
    annual = yearly[["year", "sampled_papers", "eligible_documents"]].drop_duplicates()
    sampled = int(annual.sampled_papers.sum())
    eligible = int(summary.paper_count.sum())
    if eligible != annual.eligible_documents.sum() or not 0 < eligible <= sampled:
        raise InputError("Cluster counts disagree with the saved yearly denominators.")

    ui.heading(
        "K-Means · General AI sample",
        "Research clusters",
        f"K-Means grouped {eligible:,} papers with usable title and abstract text into "
        f"{model['k']} recurring vocabulary patterns.",
    )
    ui.metrics(
        [
            ("Papers analyzed", ui.number(eligible), f"Of {sampled:,} sampled papers"),
            (
                "Validation silhouette",
                f"{selected_grid.silhouette_val_mean:.3f}",
                "Cosine separation on the 2023 selection grid",
            ),
            (
                "Model-selection seed ARI",
                f"{selected_grid.seed_ari_mean:.3f}",
                "2023 model-selection grid",
            ),
            (
                "Final-model development seed ARI",
                f"{evaluation['seed_ari_development']['mean']:.3f}",
                "Final model family on 2019–2023",
            ),
        ]
    )
    ui.evidence(
        "Key finding",
        f"The validation silhouette of {selected_grid.silhouette_val_mean:.3f} is close to zero, "
        "indicating substantial overlap. Read the cluster names as approximate descriptions.",
    )
    ui.source(
        f"{eligible:,} of {sampled:,} papers analyzed. The other {sampled - eligible:,} "
        "had missing or unusable text, such as short, placeholder or non-English abstracts."
    )
    c1, c2 = st.columns(2)
    selected = c1.selectbox(
        "Research cluster",
        list(labels),
        format_func=labels.get,
        key="cluster",
        help="Choose a cluster to see its size, yearly share, terms and example papers.",
    )
    other = c2.selectbox(
        "Compare with",
        [None, *(k for k in labels if k != selected)],
        format_func=lambda value: labels.get(value, "No comparison"),
        key="compare_cluster",
        help="Add a second cluster to the size highlights and yearly-share chart.",
    )
    left, right = st.columns(2, gap="medium")
    with left, st.container(border=True):
        st.header("Cluster sizes")
        fig = go.Figure(
            go.Bar(
                x=[f"C{i}" for i in summary.cluster_id],
                y=summary.paper_count,
                marker_color=[
                    ui.CYAN if i == selected else ui.VIOLET if i == other else ui.BLUE
                    for i in summary.cluster_id
                ],
                customdata=summary.suggested_label,
                hovertemplate="%{x} · %{customdata}<br>%{y:,} eligible papers<extra></extra>",
            )
        )
        fig.update_layout(yaxis_title="Eligible papers", xaxis_title="Cluster")
        ui.chart(fig, "cluster-sizes")
    with right, st.container(border=True):
        st.header("Share of eligible papers by year")
        fig = cluster_share_figure(yearly, selected, other)
        ui.chart(fig, "cluster-trend")
        ui.source(
            "Each point is the share of that year's eligible papers assigned to the cluster. "
            "Hover for counts. Shading marks the 2024–2025 held-out period."
        )
        selected_years = yearly.loc[yearly.cluster_id.eq(selected)].sort_values("year")
        first, last = selected_years.iloc[0], selected_years.iloc[-1]
        ui.source(
            f"C{selected} accounted for {first.within_year_share:.1%} ({int(first['count']):,}/{int(first.eligible_documents):,}) "
            f"in {int(first.year)} and {last.within_year_share:.1%} ({int(last['count']):,}/{int(last.eligible_documents):,}) "
            f"in {int(last.year)}. Measuring publication growth requires population counts."
        )

    st.header(labels[selected])
    selected_summary = summary.loc[summary.cluster_id.eq(selected)].iloc[0]
    st.caption(
        f"Leading OpenAlex primary topics among these cluster members · {selected_summary.top_primary_topics}"
    )
    ui.source(
        "Draft interpretation from centroid terms and example papers · Human review pending"
    )
    terms = table(
        f"{K_TABLES}/cluster_top_terms.csv",
        ("cluster_id", "rank", "term", "centroid_weight"),
    )
    reps = table(
        f"{K_TABLES}/cluster_representative_papers.csv",
        (
            "cluster_id",
            "role",
            "rank",
            "paper_id",
            "year",
            "cosine_similarity_to_centroid",
            "title",
        ),
    )
    left, right = st.columns([1, 1.35], gap="medium")
    with left, st.container(border=True):
        st.header("Characteristic TF-IDF terms")
        rows = (
            terms.loc[terms.cluster_id.eq(selected)]
            .sort_values("rank")
            .head(10)
            .iloc[::-1]
        )
        fig = go.Figure(
            go.Bar(
                x=rows.centroid_weight,
                y=rows.term,
                orientation="h",
                marker_color=ui.CYAN,
                hovertemplate="%{y}<br>Centroid weight %{x:.4f}<extra></extra>",
            )
        )
        fig.update_layout(xaxis_title="Centroid TF-IDF weight")
        ui.chart(fig, "cluster-terms", height=320)
        ui.source(
            "Bars show the highest-weighted terms in the cluster's average text vector. "
            "For publication percentages, see the yearly-share chart."
        )
    with right, st.container(border=True):
        st.header("Representative papers")
        ui.source(
            "These training-period papers are closest to the cluster center by cosine similarity."
        )
        rows = reps.loc[
            reps.cluster_id.eq(selected) & reps.role.eq("representative")
        ].sort_values("rank")
        st.dataframe(
            rows[["title", "year", "paper_id", "cosine_similarity_to_centroid"]],
            hide_index=True,
            width="stretch",
            column_config={
                "title": st.column_config.TextColumn("Paper", width="large"),
                "year": "Year",
                "paper_id": "OpenAlex ID",
                "cosine_similarity_to_centroid": st.column_config.NumberColumn(
                    "Cosine similarity", format="%.3f"
                ),
            },
        )
    with st.expander("How was this calculated?"):
        st.write(
            f"Using {GENERAL}, the team compared model settings on 2023 texts after fitting candidates "
            "on 2019–2022. K was selected using cluster size, stability and validation separation. "
            f"The final model was fitted on {HISTORICAL} and assigned {LATER} texts with the same vocabulary "
            "and centers. Cluster IDs are ordered by size in the training period."
        )
        st.write(
            "TF-IDF gives more weight to terms that are frequent in a paper and less common across papers. "
            "Adjusted Rand Index (ARI) measures agreement between two groupings beyond chance. "
            "Its scale measures agreement, rather than the share of papers assigned to the same cluster ID."
        )
        columns = ["k", "silhouette_val_mean", "seed_ari_mean", "admissible"]
        st.dataframe(
            grid.loc[grid.representation.eq("title_abstract_tfidf"), columns].rename(
                columns={
                    "k": "K",
                    "silhouette_val_mean": "Validation silhouette",
                    "seed_ari_mean": "Seed ARI",
                    "admissible": "Admissible",
                }
            ),
            hide_index=True,
        )
        st.write(
            f"Frozen 2024–2025 silhouette: {evaluation['silhouette_heldout_frozen_model']:.3f}. "
            "Each annual denominator includes only eligible sample texts. Text coverage varies by year, "
            "and changes in these shares do not establish global publication growth. The separate exploratory "
            "drift comparison evaluates fits with different exposure to the evaluation papers."
        )


def rule_chart(frame: pd.DataFrame) -> go.Figure:
    fig = go.Figure(
        go.Scatter(
            x=frame.discovery_support,
            y=frame.discovery_lift,
            mode="markers",
            text=frame.antecedent + " → " + frame.consequent,
            customdata=frame[["discovery_confidence", "discovery_count"]],
            marker={
                "size": 10,
                "color": [ui.CYAN if keep else ui.VIOLET for keep in frame.persistent],
                "symbol": [
                    "circle" if keep else "diamond" for keep in frame.persistent
                ],
                "opacity": 0.85,
            },
            hovertemplate="%{text}<br>Support %{x:.2%}<br>Lift %{y:.2f}×"
            "<br>Confidence %{customdata[0]:.1%}<br>Count %{customdata[1]:,}<extra></extra>",
        )
    )
    fig.update_xaxes(title="Discovery support", tickformat=".1%")
    fig.update_yaxes(title="Discovery lift (×)")
    return fig


RULE_HELP = {
    "support": "Share of all papers in the period that contain both A and B.",
    "confidence": "Share of papers with A that also contain B.",
    "lift": "Confidence divided by how common B is overall. Above 1 means positive association.",
}


def associations() -> None:
    ui.heading(
        "Apriori · General AI sample",
        "Topic associations",
        "Apriori finds OpenAlex labels that frequently appear in the same paper. "
        "A → B asks how often papers with label A also carry label B.",
    )
    category = st.radio(
        "Label source", ["Topics", "Keywords"], horizontal=True, key="label_source"
    )
    label_kind = "topic" if category == "Topics" else "keyword"
    base = APRIORI if category == "Topics" else f"{APRIORI}/keywords"
    saved = apr_summary(base)
    rules = table(f"{base}/temporal_rule_validation.csv", RULE_COLUMNS)
    ui.metrics(
        [
            (
                "Discovered rules",
                str(saved["n_rules"]),
                f"{saved['n_discovery']:,} discovery papers",
            ),
            (
                "Persistent rules",
                str(saved["n_persistent_rules"]),
                f"{saved['n_heldout']:,} held-out papers",
            ),
            (
                "Persistence",
                ui.percent(saved["n_persistent_rules"] / saved["n_rules"]),
                "Met the original thresholds again",
            ),
        ]
    )
    ui.source(f"{GENERAL} · {category} · Each sampled paper counts once")
    ui.evidence(
        "Key finding",
        f"{saved['n_persistent_rules']} of {saved['n_rules']} {label_kind} rules "
        f"met their original support, confidence and lift thresholds again in {LATER}.",
    )
    if category == "Keywords":
        st.info(
            "Keyword rules are exploratory. Their low support can produce high lift on small counts."
        )
    st.header("Filter saved discovery rules")
    ui.source(
        f"These controls narrow the saved {HISTORICAL} rules without rerunning Apriori. "
        "The cards summarize the full run and held-out results stay fixed."
    )
    filters = st.columns(4)
    support = filters[0].number_input(
        "Min. support (%)",
        min_value=0.0,
        max_value=100.0,
        value=0.0,
        step=0.05,
        key="rule_support",
        help=RULE_HELP["support"],
    )
    confidence = filters[1].number_input(
        "Min. confidence (%)",
        min_value=0.0,
        max_value=100.0,
        value=0.0,
        step=5.0,
        key="rule_confidence",
        help=RULE_HELP["confidence"],
    )
    lift = filters[2].number_input(
        "Min. lift (×)",
        min_value=0.0,
        value=1.0,
        step=0.5,
        key="rule_lift",
        help=RULE_HELP["lift"],
    )
    only = filters[3].toggle(
        "Persistent only",
        key="persistent_only",
        help=f"Show rules that also met their original thresholds in {LATER}.",
    )
    filtered = filter_rules(rules, support / 100, confidence / 100, lift, only)
    if filtered.empty:
        st.info(
            "No rules match these filters. Lower a threshold or turn off Persistent only."
        )
    else:
        show_rules(filtered)

    with st.expander("How was this calculated?"):
        config = saved["config"]
        st.write(
            f"For {GENERAL}, one paper contributes one set of {label_kind} labels. "
            f"Apriori found frequent label sets and directional rules on {saved['n_discovery']:,} papers "
            f"from {HISTORICAL}. This run used {config['min_support']:.2%} minimum support, "
            f"{config['min_confidence']:.0%} minimum confidence and {config['min_lift']:.1f}× minimum lift."
        )
        st.write(
            f"The team evaluated the same rules and thresholds on {saved['n_heldout']:,} papers from {LATER}. "
            "Persistence records whether the thresholds were met again. Neither persistence nor co-occurrence "
            "establishes statistical significance or a causal relationship. Current OpenAlex labels can reflect "
            "the provider's taxonomy, and high keyword lift can arise from small counts."
        )


def show_rules(filtered: pd.DataFrame) -> None:
    left, right = st.columns([1, 1.2], gap="medium")
    with left, st.container(border=True):
        st.header("Support and lift")
        ui.chart(rule_chart(filtered), "rule-plot")
        ui.source(
            "Cyan circles persisted. Violet diamonds mark other discovery rules. "
            "Reverse directions can share a point."
        )
    with right, st.container(border=True):
        st.header(f"{len(filtered)} matching rules")
        ui.source(
            f"Counts, support, confidence and lift are from discovery ({HISTORICAL})."
        )
        cols = [
            "antecedent",
            "consequent",
            "discovery_count",
            "discovery_support",
            "discovery_confidence",
            "discovery_lift",
            "persistent",
        ]
        st.dataframe(
            filtered[cols],
            hide_index=True,
            width="stretch",
            height=305,
            column_config={
                "antecedent": st.column_config.TextColumn("Antecedent", width=135),
                "consequent": st.column_config.TextColumn("Consequent", width=135),
                "discovery_count": st.column_config.NumberColumn(
                    "Joint papers", width=95
                ),
                "persistent": "Persistent",
                "discovery_support": st.column_config.NumberColumn(
                    "Support", format="percent", help=RULE_HELP["support"]
                ),
                "discovery_confidence": st.column_config.NumberColumn(
                    "Confidence", format="percent", help=RULE_HELP["confidence"]
                ),
                "discovery_lift": st.column_config.NumberColumn(
                    "Lift", format="%.2f", help=RULE_HELP["lift"]
                ),
            },
        )

    choice = st.selectbox(
        "Inspect a rule",
        list(filtered.index),
        format_func=lambda i: (
            f"{filtered.at[i, 'antecedent']} → {filtered.at[i, 'consequent']}"
        ),
        key="rule_detail",
    )
    rule = filtered.loc[choice]
    values = [
        {
            "Period": period,
            "Joint papers": rule[f"{key}_count"],
            "Support": ui.percent(rule[f"{key}_support"], 2),
            "Confidence": ui.percent(rule[f"{key}_confidence"], 2),
            "Lift": f"{rule[f'{key}_lift']:.2f}×",
        }
        for key, period in [
            ("discovery", f"Discovery · {HISTORICAL}"),
            ("heldout", f"Held-out · {LATER}"),
        ]
    ]
    st.dataframe(pd.DataFrame(values), hide_index=True, width="stretch")
    st.caption(
        f"Support. {RULE_HELP['support']} Confidence. {RULE_HELP['confidence']} "
        f"Lift. {RULE_HELP['lift']} Joint occurrence alone provides no causal evidence."
    )


def comparison_figure(rows: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    for key, color in zip(RANKINGS, (ui.VIOLET, ui.CYAN), strict=True):
        values = [rows.loc[key, metric] for metric in METRICS]
        labels = [f"{values[0]:.5f}", f"{values[1]:.2f}", f"{values[2]:.5f}"]
        fig.add_bar(
            x=values,
            y=list(METRICS.values()),
            name=RANKINGS[key],
            orientation="h",
            marker_color=color,
            text=labels,
            textposition="inside",
            insidetextanchor="end",
            textfont={"color": "#081321", "size": 13},
            hovertemplate="%{y}: %{text}<extra>%{fullData.name}</extra>",
        )
    fig.update_layout(barmode="group")
    fig.update_xaxes(title="Metric value", range=[0, 1.03])
    fig.update_yaxes(autorange="reversed")
    return fig


def citations() -> None:
    manifest, history = citation_inputs()
    nlp = manifest["records"]
    outcomes = heldout()
    top = table(
        f"{PAGERANK}/top_papers.csv",
        (
            "group",
            "rank_in_group",
            "paper_id",
            "year",
            "pagerank",
            "in_degree",
            "in_degree_rank_in_group",
            "openalex_url",
            "title",
            "primary_topic",
        ),
    )
    graph = table(
        f"{PAGERANK}/graph_statistics.csv",
        ("cutoff", "variant", "nodes", "edges", "isolated_share", "dangling_share"),
    )
    strict = graph.loc[graph.variant.eq("full") & graph.cutoff.eq(CUTOFF)]
    if (
        len(strict) != 1
        or strict.iloc[0].nodes != history["eligible_nodes"]
        or strict.iloc[0].edges != nlp["historical_edges"]
        or history["summed_outcome"] != nlp["heldout_edges"]
    ):
        raise InputError(
            "Historical graph, evaluated population and NLP manifest counts disagree."
        )
    strict = strict.iloc[0]
    ui.heading(
        "PageRank · NLP citation census",
        "Citation influence",
        "A node represents a paper. A directed edge goes from a citing paper to the work it references.",
    )
    ui.metrics(
        [
            ("Full-census works", ui.number(nlp["nodes"]), f"2019–2025 · {NLP}"),
            (
                "Full-census links",
                ui.number(nlp["edges"]),
                "Links within the full NLP corpus",
            ),
            (
                "Historical ranking candidates",
                ui.number(strict.nodes),
                "Strict cutoff · 31 Dec 2023",
            ),
            (
                "Historical graph links",
                ui.number(strict.edges),
                "Both endpoints on or before cutoff",
            ),
        ],
        "atlas-violet",
    )
    ui.evidence(
        "Historical ranking → Future citation evaluation",
        f"Both methods rank the same {int(strict.nodes):,} papers on the strict graph through December 2023. "
        f"The {history['summed_outcome']:,} citation links from {LATER} publications are reserved for evaluation.",
    )
    full = performance(outcomes, "all")
    pr = full.loc["pagerank_beta_0.85", list(METRICS)]
    degree = full.loc["in_degree", list(METRICS)]
    if degree.gt(pr).all():
        finding = "Across all historical years, in-degree scored higher than PageRank on all three displayed metrics."
    elif pr.gt(degree).all():
        finding = "Across all historical years, PageRank scored higher than in-degree on all three displayed metrics."
    else:
        finding = "The comparison varies by metric on the full historical group."
    ui.evidence("Key finding", finding)
    ui.source(
        "This retrospective comparison depends on network boundaries, publication age and OpenAlex metadata."
    )

    left, right = st.columns([1.4, 1], gap="medium")
    with left, st.container(border=True):
        st.header("How well did each ranking predict later citations?")
        group = st.selectbox(
            "Evaluation cohort",
            outcomes.year_group.drop_duplicates().tolist(),
            format_func=lambda value: (
                "All historical years" if value == "all" else value
            ),
            key="citation_cohort",
            help="Changes the publication-year group used in the metric comparison.",
        )
        rows = performance(outcomes, group)
        ui.chart(comparison_figure(rows), "citation-comparison", height=285)
        ui.source(
            f"{rows.n_nodes.iloc[0]:,} historical candidates · {rows.n_relevant.iloc[0]:,} relevant · "
            f"{rows.n_with_future_citation.iloc[0]:,} received a later citation"
        )
        for ranking, name in RANKINGS.items():
            row = rows.loc[ranking]
            ui.source(
                f"{name} · Spearman {row.spearman:.5f}, Precision@100 {row.precision_at_100:.2f}, "
                f"NDCG@100 {row.ndcg_at_100:.5f}"
            )
    with right, st.container(border=True):
        st.header("How to read the scores")
        st.markdown(
            "**PageRank** weighs incoming citations by the network positions of citing papers.  \n"
            "**In-degree** counts incoming links in the graph."
        )
        st.markdown(
            "**Spearman** measures how closely the ranks agree with the order by later citation counts.  \n"
            "**Precision@100** measures the share of the first 100 in the future top 1%, including boundary ties.  \n"
            "**NDCG@100** rewards placing papers with more later citations earlier in the first 100."
        )

    st.header("Explore the historical ranking")
    ui.source(
        "Choose a ranking list below to browse saved top papers. The evaluation cohort above controls the metric comparison."
    )
    a, b = st.columns([1, 2])
    year = a.selectbox(
        "Ranking list",
        top.group.drop_duplicates().tolist(),
        format_func=lambda value: "Overall" if value == "all" else str(value),
        key="top_paper_group",
        help="Changes which saved top-ranked papers are available below.",
    )
    options = top.loc[top.group.eq(year)].set_index("paper_id")
    key = b.selectbox(
        "Influential paper",
        list(options.index),
        format_func=lambda i: (
            f"{int(options.loc[i, 'rank_in_group'])} · {options.loc[i, 'title']}"
        ),
        key="citation_paper",
    )
    paper = options.loc[key]
    ui.metrics(
        [
            (
                "PageRank position",
                ui.number(int(paper.rank_in_group)),
                "Within the selected group",
            ),
            (
                "In-degree rank",
                ui.number(int(paper.in_degree_rank_in_group)),
                "Ties share rank",
            ),
            (
                "Rank difference",
                f"{int(paper.in_degree_rank_in_group - paper.rank_in_group):+,}",
                "In-degree rank minus PageRank rank. Positive means PageRank placed it higher.",
            ),
            ("PageRank score", f"{paper.pagerank:.6f}", f"{int(paper.year)} · {key}"),
        ]
    )
    if (
        paper.openalex_url == f"https://openalex.org/{key}"
        and key.startswith("W")
        and key[1:].isdigit()
    ):
        st.link_button("Open paper in OpenAlex", paper.openalex_url)
    with st.expander("Top-paper table and rank relationship"):
        cols = [
            "rank_in_group",
            "title",
            "year",
            "in_degree_rank_in_group",
            "in_degree",
        ]
        st.dataframe(options[cols], hide_index=True, width="stretch")
        scatter = score_sample(history["eligible_nodes"])
        fig = go.Figure(
            go.Scatter(
                x=scatter.in_degree + 1,
                y=scatter["pagerank_beta_0.85"],
                mode="markers",
                marker={"size": 5, "color": ui.VIOLET, "opacity": 0.55},
                text=scatter.paper_id,
                hovertemplate="%{text}<br>In-degree + 1: %{x:,}<br>PageRank: %{y:.6f}<extra></extra>",
            )
        )
        fig.update_xaxes(type="log", title="Historical in-degree + 1 (log scale)")
        fig.update_yaxes(type="log", title="PageRank score (log scale)")
        ui.chart(fig, "citation-sample", height=350)
        ui.source(
            f"{len(scatter):,} scores from the whole historical graph. The sample retains the first 150 "
            "PageRank positions and evenly spaced ranks from the rest. Point density reflects this selection."
        )
    with st.expander("How was this calculated?"):
        st.write(
            f"The strict {NLP} graph ends on 31 December 2023. A paper's outcome counts distinct "
            f"{LATER} citing works in the corpus. Evaluation includes candidates with zero later citations "
            "and recomputes relevance within each selected cohort."
        )
        st.write(
            "At β = 0.85, a random walker follows a citation 85% of the time at a node with outgoing links. "
            "The remaining probability and walks from nodes without outgoing links are distributed uniformly. "
            f"Historical isolates account for {ui.percent(strict.isolated_share)} of nodes. "
            f"Nodes with no outgoing links account for {ui.percent(strict.dangling_share)}."
        )
        st.write(
            "Publication dates serve as proxies for citation dates. Current classifications and reference "
            "coverage shape the reconstructed graph. The observed performance difference does not identify its cause."
        )


def cross_chart(row: pd.Series) -> go.Figure:
    fig = go.Figure()
    for prefix, name, color in (
        ("", "Within cluster", ui.CYAN),
        ("rest_", "Other eligible papers", ui.VIOLET),
    ):
        estimate = [
            float(row[f"{prefix}confidence_{p}"]) for p in ("historical", "heldout")
        ]
        high = [
            float(row[f"{prefix}confidence_ci_high_{p}"])
            for p in ("historical", "heldout")
        ]
        low = [
            float(row[f"{prefix}confidence_ci_low_{p}"])
            for p in ("historical", "heldout")
        ]
        fig.add_scatter(
            x=[HISTORICAL, LATER],
            y=estimate,
            name=name,
            mode="markers+lines",
            marker={"size": 10, "color": color},
            line={"color": color, "width": 2},
            error_y={
                "type": "data",
                "symmetric": False,
                "array": [max(0, h - y) for h, y in zip(high, estimate, strict=True)],
                "arrayminus": [
                    max(0, y - lo) for y, lo in zip(estimate, low, strict=True)
                ],
            },
            customdata=list(zip(low, high, strict=True)),
            hovertemplate="%{x}: %{y:.1%}<br>95% Wilson: %{customdata[0]:.1%}–%{customdata[1]:.1%}<extra>%{fullData.name}</extra>",
        )
    fig.update_yaxes(title="Confidence", tickformat=".0%", range=[0, 1.06])
    return fig


def cross_method() -> None:
    ui.heading(
        "Cross-method insights · Two corpora",
        "Where methods meet",
        "Compare how often an OpenAlex topic rule holds inside a K-Means text cluster "
        "and among the other papers with usable text.",
    )
    report = record(
        f"{INTEGRATED}/reproduction.json",
        (
            "rules",
            "cluster_rule_combinations",
            "historical_nominations",
            "heldout_tested",
            "heldout_persisted_holm",
        ),
        version=("dataset_version", GENERAL),
    )
    model = clustering_model()
    overlap = record(f"{INTEGRATED}/overlap.json", ("cluster_assignments",))
    temporal = table(f"{INTEGRATED}/temporal_comparison.csv", CROSS_COLUMNS)
    shared = record(
        f"{NLP_DATA}/overlap.json",
        ("original_20k_and_apriori_transactions", "frozen_cluster_assignments"),
    )
    st.header("From all combinations to held-out support")
    ui.source(
        f"{overlap['cluster_assignments']:,} matched text assignments in {GENERAL}."
    )
    ui.metrics(
        [
            (
                "Cluster–rule combinations",
                ui.number(report["cluster_rule_combinations"]),
                f"{model['k']} clusters × {report['rules']} topic rules",
            ),
            (
                "Historical candidates",
                str(report["historical_nominations"]),
                f"Met the criteria in {HISTORICAL}",
            ),
            (
                "Eligible held-out tests",
                str(report["heldout_tested"]),
                f"Enough observations in {LATER}",
            ),
            (
                "Holm-supported",
                str(report["heldout_persisted_holm"]),
                "Passed the adjusted test",
            ),
        ]
    )
    ui.evidence(
        "Key finding",
        f"{report['heldout_persisted_holm']} comparisons showed higher held-out confidence within the cluster "
        "after Holm correction. The confidence gap and counts show the size and context of each result.",
    )
    ui.source(
        "Holm support means the held-out result passed a correction for multiple comparisons. "
        "Assess practical importance using the gap and sample size. A causal claim would require a different study design."
    )
    candidate = temporal.loc[temporal.nominated_historical.eq(True)].copy()
    candidate["support_status"] = "Descriptive only"
    candidate.loc[candidate.adequate_heldout.eq(True), "support_status"] = "Tested"
    candidate.loc[candidate.persisted_positive_holm.eq(True), "support_status"] = (
        "Holm-supported"
    )
    preferred = st.toggle(
        "Holm-supported comparisons only",
        value=True,
        key="cross_supported",
        help="Turn off to browse all historical candidates, including descriptive comparisons.",
    )
    if preferred:
        candidate = candidate.loc[candidate.persisted_positive_holm.eq(True)]
    candidate = candidate.sort_values(["cluster_id", "antecedent", "consequent"])
    # Charts require four defined confidence intervals. The audit table retains
    # unmeasurable comparisons and flag values for academic interpretation.
    chartable = candidate.loc[
        candidate[
            ["n_a_historical", "rest_n_a_historical", "n_a_heldout", "rest_n_a_heldout"]
        ]
        .gt(0)
        .all(axis=1)
    ]
    if chartable.empty:
        st.info(
            "No comparison with confidence estimates in both periods matches the filter."
        )
    else:
        show_cross_comparison(chartable)
    with st.expander("Historically nominated comparisons"):
        st.dataframe(
            candidate[["cluster_id", "antecedent", "consequent", "support_status"]],
            hide_index=True,
            width="stretch",
        )

    st.header("How the corpora overlap")
    st.write(
        "K-Means and Apriori are integrated by matching paper IDs in the AI sample. "
        "PageRank provides a complementary analysis of the separate NLP citation corpus."
    )
    ui.source(
        f"The NLP census shares {shared['original_20k_and_apriori_transactions']['shared_n']:,} paper IDs "
        f"with the AI sample and {shared['frozen_cluster_assignments']['shared_n']:,} with its frozen cluster assignments."
    )
    with st.expander("How was this calculated?"):
        st.write(
            f"In {HISTORICAL}, a candidate needed at least 30 papers with A in each group and a "
            "confidence gap of at least 10 percentage points in favor of the cluster. The held-out test "
            f"also required at least 30 papers with A in each group in {LATER}."
        )
        st.write(
            "The one-sided Fisher test checks whether B is more common inside the cluster among papers with A. "
            f"Holm correction controls the family-wise error rate across all {report['historical_nominations']} "
            f"historical candidates. The {report['historical_nominations'] - report['heldout_tested']} candidates "
            "below the later count threshold are descriptive and contribute p = 1 to the correction."
        )
        st.write(
            "The comparisons condition on the frozen text model and usable text. OpenAlex classification, "
            "missing-text selection and related papers can influence the estimates."
        )


def show_cross_comparison(chartable: pd.DataFrame) -> None:
    key = st.selectbox(
        "Select a cluster and rule",
        list(chartable.index),
        format_func=lambda i: (
            f"C{chartable.at[i, 'cluster_id']} · {chartable.at[i, 'antecedent']} → {chartable.at[i, 'consequent']}"
        ),
        key="cross_rule",
    )
    row = chartable.loc[key]
    confidence = {
        period: (
            float(row[f"confidence_{period}"]),
            float(row[f"rest_confidence_{period}"]),
        )
        for period in ("historical", "heldout")
    }
    try:
        summary = table(
            f"{K_TABLES}/cluster_summary.csv", ("cluster_id", "suggested_label")
        )
        labels = summary.set_index("cluster_id").suggested_label
        label = labels.get(row.cluster_id)
    except InputError:
        label = None
    a, b = st.columns([1.2, 1], gap="medium")
    with a, st.container(border=True):
        st.header("Confidence inside and outside the cluster")
        ui.source("Confidence = papers with both A and B ÷ papers with A.")
        ui.chart(cross_chart(row), "cross-confidence")
        ui.source(
            "Error bars show 95% Wilson intervals for each proportion. Wider intervals indicate more uncertainty."
        )
    with b, st.container(border=True):
        st.header(f"Cluster C{row.cluster_id}")
        if label:
            st.caption(f"Draft label · {label}")
        stats = []
        for p, period in [("historical", HISTORICAL), ("heldout", LATER)]:
            within, outside = confidence[p]
            stats.append(
                {
                    "Period": period,
                    "Within cluster": f"{int(row[f'n_ab_{p}']):,} / {int(row[f'n_a_{p}']):,} ({within:.1%})",
                    "Other eligible": f"{int(row[f'rest_n_ab_{p}']):,} / {int(row[f'rest_n_a_{p}']):,} ({outside:.1%})",
                }
            )
        st.dataframe(pd.DataFrame(stats), hide_index=True, width="stretch")
        inside_heldout, outside_heldout = confidence["heldout"]
        gap = 100 * (inside_heldout - outside_heldout)
        ui.source(
            f"Held-out confidence gap · {gap:+.1f} percentage points (inside minus outside)."
        )
        if any(1 in pair for pair in confidence.values()):
            ui.source(
                "100% means every observed paper with A also had B. With fewer papers in the denominator, "
                "the same 100% estimate carries more uncertainty."
            )
        if row.adequate_heldout and math.isfinite(float(row.p_heldout_holm)):
            ui.evidence(
                row.support_status,
                f"Holm-adjusted p = {float(row.p_heldout_holm):.3g}.",
            )
        else:
            ui.evidence(
                "Descriptive only",
                "The later comparison falls below the antecedent threshold.",
            )
