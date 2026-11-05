"""Operational definition of "AI research" used for data collection.

The definition is an allow-list of existing OpenAlex Topics, matched against a
work's ``primary_topic``. No labels are invented: this module only records
which OpenAlex Topics are in scope and why the others are not.

Rationale, inclusion criteria and measured coverage: docs/data_collection.md.
"""

from __future__ import annotations

YEARS = tuple(range(2019, 2026))

SUBFIELD_AI = "1702"  # Artificial Intelligence
SUBFIELD_CV = "1707"  # Computer Vision and Pattern Recognition

PUBLICATION_TYPES = ("article", "conference-paper", "preprint", "review", "book-chapter")

# Applied to every definition so comparisons share one base population.
BASE_FILTERS = (
    f"type:{'|'.join(PUBLICATION_TYPES)}",
    "language:en",
    "is_retracted:false",
)

# OpenAlex topic ID -> research area. Topic names are fetched from the API
# when the decision table is written, so they cannot drift from the source.
INCLUDED_TOPICS: dict[str, str] = {
    # Machine learning methods
    "T10320": "Machine Learning",
    "T12535": "Machine Learning",
    "T12072": "Machine Learning",
    "T12676": "Machine Learning",
    "T11307": "Machine Learning",
    "T11689": "Machine Learning",
    "T12026": "Machine Learning",
    "T11273": "Machine Learning",
    "T11652": "Machine Learning",
    "T11612": "Machine Learning",
    "T12611": "Machine Learning",
    "T10637": "Machine Learning",
    "T11512": "Machine Learning",
    "T12761": "Machine Learning",
    "T11303": "Machine Learning",
    "T11901": "Machine Learning",
    "T12814": "Machine Learning",
    "T13904": "Machine Learning",
    "T13373": "Machine Learning",
    "T10203": "Machine Learning",
    # Natural language processing and language models
    "T10181": "NLP and Language Models",
    "T10028": "NLP and Language Models",
    "T10664": "NLP and Language Models",
    "T11550": "NLP and Language Models",
    "T13083": "NLP and Language Models",
    "T12262": "NLP and Language Models",
    "T12380": "NLP and Language Models",
    "T13629": "NLP and Language Models",
    "T10201": "NLP and Language Models",
    "T12031": "NLP and Language Models",
    "T11714": "NLP and Language Models",
    # Computer vision
    "T10036": "Computer Vision",
    "T10331": "Computer Vision",
    "T10531": "Computer Vision",
    "T10824": "Computer Vision",
    "T10627": "Computer Vision",
    "T10775": "Computer Vision",
    "T11448": "Computer Vision",
    "T10057": "Computer Vision",
    "T10812": "Computer Vision",
    "T10444": "Computer Vision",
    "T12549": "Computer Vision",
    "T11605": "Computer Vision",
    "T10601": "Computer Vision",
    "T11439": "Computer Vision",
    # Robotics, including topics outside subfields 1702 and 1707
    "T10462": "Robotics",
    "T10586": "Robotics",
    "T10653": "Robotics",
    "T10191": "Robotics",
    "T10709": "Robotics",
    "T13382": "Robotics",
    "T11615": "Robotics",
    "T10879": "Robotics",
    "T12784": "Robotics",
    # Agents, reasoning and knowledge
    "T10456": "Agents and Knowledge",
    "T10906": "Agents and Knowledge",
    "T11574": "Agents and Knowledge",
    "T11010": "Agents and Knowledge",
    "T10215": "Agents and Knowledge",
    # Study of AI itself
    "T10883": "AI Ethics and Society",
}

EXCLUSION_REASONS = {
    "unrelated": "Not AI research; placed in this subfield by the taxonomy",
    "domain_application": "Domain is the primary subject, with AI as a tool",
    "optimization": "General optimization or soft computing, outside the target areas",
    "image_processing": "Classical image or signal processing, not AI-specific",
}

# Every topic in subfields 1702 and 1707 not in INCLUDED_TOPICS has a reason.
EXCLUDED_TOPICS: dict[str, str] = {
    **dict.fromkeys(
        (
            "T10126", "T10020", "T10237", "T10639", "T10682", "T11130", "T10951",
            "T11276", "T12157", "T11269", "T11424", "T11598", "T13398", "T13623",
            "T13018", "T13650", "T13734", "T13674", "T14381", "T13898", "T12805",
            "T13935", "T14351", "T13514", "T14064", "T14413", "T13062", "T10711",
            "T12131", "T10764", "T11349", "T10638", "T10799", "T10388", "T10888",
            "T11017", "T12292", "T12357",
        ),
        "unrelated",
    ),
    **dict.fromkeys(
        (
            "T10862", "T11902", "T12128", "T12260", "T14335", "T13702", "T13559",
            "T13851", "T13567", "T10052", "T12874", "T14319",
        ),
        "domain_application",
    ),
    **dict.fromkeys(("T10100", "T10820", "T11975", "T14175"), "optimization"),
    **dict.fromkeys(
        ("T10901", "T10688", "T11019", "T11105", "T11165", "T12923", "T14339", "T13579"),
        "image_processing",
    ),
}

# Phrase probes used to measure how much of each target area a definition
# reaches. They match title and abstract text, so they also catch applied work.
AREA_PROBES: dict[str, str] = {
    "Machine Learning": '"machine learning"',
    "Natural Language Processing": '"natural language processing"',
    "Large Language Models": '"large language model" OR "large language models"',
    "Computer Vision": '"computer vision"',
    "Robotics": "robotics",
    "AI Agents": '"AI agent" OR "AI agents" OR "intelligent agent" OR "intelligent agents"',
}

# Text proxy for precision: does a work mention AI in its title or abstract?
AI_TERMS_PROBE = (
    '"machine learning" OR "deep learning" OR "neural network" OR "neural networks" '
    'OR "artificial intelligence" OR "language model" OR "computer vision" '
    'OR "natural language" OR robot OR robots OR robotics OR "reinforcement learning"'
)


def base_filter(year_expr: str) -> str:
    """Filters shared by all definitions, for a year or ``2019-2025`` range."""
    return ",".join((f"publication_year:{year_expr}", *BASE_FILTERS))


def atlas_filter(year_expr: str) -> str:
    """The project's collection filter for a year or year range."""
    return f"{base_filter(year_expr)},primary_topic.id:{'|'.join(INCLUDED_TOPICS)}"


def subfield_filter(year_expr: str, *subfields: str) -> str:
    """A plain subfield filter on the same base, for comparison."""
    return f"{base_filter(year_expr)},primary_topic.subfield.id:{'|'.join(subfields)}"
