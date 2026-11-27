"""Launch from the repository root with python -m streamlit run dashboard/app.py."""

from __future__ import annotations

import streamlit as st

from dashboard import presentation as ui
from dashboard.data import InputError
from dashboard.views import associations, citations, clusters, cross_method, overview

SECTIONS = {
    "Research overview": overview,
    "Research clusters": clusters,
    "Topic associations": associations,
    "Citation influence": citations,
    "Cross-method insights": cross_method,
}


def main() -> None:
    st.set_page_config(
        page_title="AI Research Atlas", layout="wide", initial_sidebar_state="auto"
    )
    st.html(ui.STYLES)
    with st.sidebar:
        st.html(ui.MARK)
        section = st.radio(
            "Research sections",
            list(SECTIONS),
            label_visibility="collapsed",
            key="section",
        )
        st.divider()
        st.caption("2019–2025 · OpenAlex")
        st.caption("Two corpora · Three methods")
    try:
        SECTIONS[section]()
    except InputError as exc:
        st.error(str(exc))
        st.info(
            "See dashboard/README.md for required files and exact installation steps."
        )


if __name__ == "__main__":
    main()
