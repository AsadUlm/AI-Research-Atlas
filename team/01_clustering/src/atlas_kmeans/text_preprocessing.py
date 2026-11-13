"""Transparent text normalisation and tokenisation for scientific abstracts.

Design choices (documented in docs/methodology.md):

* Lowercase only. No stemming or lemmatisation: technical terms such as
  "transformer"/"transformers" are left as written, so top terms stay readable.
* LaTeX commands (``\\mathcal``, ``\\textit``) and literal escape sequences
  (``\\n``) are removed, because they are markup rather than vocabulary.
* Tokens start with a letter and have at least two characters, optionally
  followed by a hyphenated number, so ``gpt-4``, ``covid-19``, ``yolov5``,
  ``word2vec``, ``llm`` and ``nlp`` survive. Tokens such as ``3d`` and ``5g``
  (digits followed by letters) are kept. Pure numbers are dropped.
* Stop words: scikit-learn's English list plus a short, configurable list of
  academic boilerplate words ("paper", "proposed", "results"), chosen from the
  measured document frequencies of the training corpus.
"""

from __future__ import annotations

import re
from collections.abc import Iterable

import pandas as pd
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

LATEX_COMMAND = re.compile(r"\\[a-zA-Z]+")
TOKEN_PATTERN = r"(?u)\b[a-z][a-z0-9]+(?:-\d+)?\b|\b\d+[a-z][a-z0-9]*\b"
TOKEN_REGEX = re.compile(TOKEN_PATTERN)
TEXT_SOURCES = {"title": "title", "combined": "combined_text"}


def normalize_text(text: object) -> str:
    """Lowercase, strip LaTeX commands and collapse whitespace. Missing -> ''."""
    if not isinstance(text, str) or not text:
        return ""
    cleaned = LATEX_COMMAND.sub(" ", text).lower()
    return " ".join(cleaned.split())


def tokenize(text: str) -> list[str]:
    """Tokenise already-normalised text with the project token pattern."""
    return TOKEN_REGEX.findall(text)


def build_stop_words(extra: Iterable[str] = ()) -> list[str]:
    """scikit-learn English stop words plus project-specific additions, sorted."""
    return sorted(set(ENGLISH_STOP_WORDS) | {word.lower() for word in extra})


def document_texts(documents: pd.DataFrame, source: str) -> list[str]:
    """Return the raw text for a representation: ``title`` or ``combined``.

    ``combined`` uses the shared ``combined_text`` column (title and abstract
    joined by the shared preprocessing, URLs removed) so that this workspace
    does not duplicate the shared preprocessing logic.
    """
    if source not in TEXT_SOURCES:
        raise ValueError(f"Unknown text source {source!r}; use one of {list(TEXT_SOURCES)}")
    column = TEXT_SOURCES[source]
    return documents[column].fillna("").astype(str).tolist()
