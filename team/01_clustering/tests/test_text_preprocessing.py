"""Text normalisation and tokenisation tests (synthetic strings)."""

import pandas as pd
import pytest
from atlas_kmeans.text_preprocessing import build_stop_words, document_texts, normalize_text, tokenize


def test_normalize_handles_missing_values():
    assert normalize_text(None) == ""
    assert normalize_text(float("nan")) == ""
    assert normalize_text("") == ""


def test_normalize_lowercases_strips_latex_and_whitespace():
    assert normalize_text("A \\mathcal{L}  Loss\n\twith \\textit{BERT}") == "a {l} loss with {bert}"


def test_technical_terms_survive_tokenisation():
    tokens = tokenize(normalize_text("GPT-4 vs LLM, NLP, CNN and Transformer; COVID-19, 3D, YOLOv5, word2vec"))
    for term in ["gpt-4", "llm", "nlp", "cnn", "transformer", "covid-19", "3d", "yolov5", "word2vec"]:
        assert term in tokens


def test_pure_numbers_and_single_letters_are_dropped():
    assert tokenize("we used 2023 data and 100 samples x y") == ["we", "used", "data", "and", "samples"]


def test_stop_words_include_boilerplate_but_keep_domain_terms():
    stops = build_stop_words(["Paper", "proposed"])
    assert {"the", "paper", "proposed"} <= set(stops)
    assert "learning" not in stops and "neural" not in stops
    assert stops == sorted(stops)


def test_document_texts_selects_representation():
    frame = pd.DataFrame({"title": ["T"], "combined_text": ["T. abstract"]})
    assert document_texts(frame, "title") == ["T"]
    assert document_texts(frame, "combined") == ["T. abstract"]
    with pytest.raises(ValueError):
        document_texts(frame, "abstract")
