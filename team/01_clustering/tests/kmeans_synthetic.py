"""Synthetic test data for the K-Means tests.

ALL DATA HERE IS SYNTHETIC: documents are generated from three invented word
lists (vision, language, robotics). They are not OpenAlex records and are
never used to produce research results.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

WORKSPACE = Path(__file__).resolve().parents[1]
TFIDF = {"ngram_range": [1, 2], "min_df": 2, "max_df": 0.9, "max_features": 300, "sublinear_tf": True,
         "norm": "l2", "use_boilerplate_stop_words": True, "boilerplate_stop_words": ["paper"]}

THEMES = {
    "vision": ["image", "convolutional", "segmentation", "detection", "pixels", "camera", "visual", "object"],
    "language": ["text", "language", "translation", "tokens", "sentences", "corpus", "grammar", "speech"],
    "robotics": ["robot", "control", "reinforcement", "policy", "navigation", "motor", "trajectory", "gripper"],
}
SHARED_WORDS = ["evaluation", "benchmark", "framework", "accuracy", "training"]
FUNCTION_WORDS = ["the", "and", "of", "we", "this", "with", "for", "is"]
HELDOUT_ONLY_TERM = "zyxquantumterm"


def make_documents(per_year: int = 18, seed: int = 0) -> pd.DataFrame:
    """Synthetic documents, 2019-2025, three well-separated themes."""
    rng = np.random.default_rng(seed)
    rows, counter = [], 1000
    theme_names = list(THEMES)
    for year in range(2019, 2026):
        for index in range(per_year):
            theme = theme_names[index % 3]
            words = THEMES[theme]
            title = " ".join(rng.choice(words, size=4)).capitalize()
            body = (list(rng.choice(words, size=30)) + list(rng.choice(SHARED_WORDS, size=5))
                    + list(rng.choice(FUNCTION_WORDS, size=12)))
            if year >= 2024 and index < 6:
                body.append(HELDOUT_ONLY_TERM)  # appears only in held-out years
            abstract = " ".join(body)
            rows.append({
                "paper_id": f"W{counter}",
                "year": year,
                "title": title,
                "abstract": abstract,
                "combined_text": f"{title}. {abstract}",
                "theme": theme,
            })
            counter += 1
    return pd.DataFrame(rows)


def make_papers(documents: pd.DataFrame) -> pd.DataFrame:
    """Synthetic papers.csv rows: eligible documents plus two ineligible papers per year."""
    eligible = documents.assign(
        primary_topic=documents["theme"].map({"vision": "Topic V", "language": "Topic L", "robotics": "Topic R"}),
        publication_type="article",
        language="en",
        abstract_status="ok",
        clustering_eligible=True,
    )
    extra = []
    for year in range(2019, 2026):
        for index in range(2):
            extra.append({"paper_id": f"W9{year}{index}", "year": year, "primary_topic": "Topic V",
                          "publication_type": "book-chapter", "language": "en", "abstract_status": "missing",
                          "clustering_eligible": False})
    papers = pd.concat([eligible, pd.DataFrame(extra)], ignore_index=True)
    papers["sampling_weight"] = papers["year"].map(lambda y: 10.0 + (y - 2019))
    return papers[["paper_id", "year", "primary_topic", "publication_type", "language", "abstract_status",
                   "clustering_eligible", "sampling_weight"]]


def write_synthetic_project(tmp_path: Path) -> dict[str, Path]:
    """Write synthetic inputs and a small quick-mode configuration to ``tmp_path``."""
    documents = make_documents()
    docs_path = tmp_path / "clustering_documents.csv"
    papers_path = tmp_path / "papers.csv"
    documents.drop(columns="theme").to_csv(docs_path, index=False)
    make_papers(documents).to_csv(papers_path, index=False)
    default = json.loads((WORKSPACE / "config" / "default.json").read_text(encoding="utf-8"))
    default["modes"] = {"quick": {
        "dataset": {"expected_version": None, "documents_path": str(docs_path), "papers_path": str(papers_path),
                    "manifest_path": None, "population_by_year_path": str(tmp_path / "missing.csv")},
        "output_dir": str(tmp_path / "results"),
        "kmeans": {"k_values": [2, 3, 4], "seeds": [1, 2], "n_init": 2},
        "tfidf": {"min_df": 2, "max_features": 500},
        "evaluation": {"silhouette_sample_size": 40, "baseline_repeats": 2, "resample_seeds": [5, 6]},
        "selection": {"max_interpretable_k": 4},
        "trends": {"permutations": 30},
        "sensitivity": {"tfidf_variants": {"unigrams_only": {"ngram_range": [1, 1]}}},
    }}
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps(default), encoding="utf-8")
    return {"config": config_path, "documents": docs_path, "papers": papers_path, "results": tmp_path / "results"}
