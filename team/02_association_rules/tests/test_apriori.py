"""Tests run via pytest team/02_association_rules/tests -q from the repo root."""
import importlib.util
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("team2_apriori", ROOT / "src" / "apriori_pipeline.py")
import sys
MOD = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = MOD
SPEC.loader.exec_module(MOD)


def test_apriori_support_confidence_lift():
    trans = [frozenset(x) for x in [("a", "b"), ("a", "b"), ("a", "c"), ("b", "c"), ("a", "b", "c")]]
    counts = MOD.mine_frequent_itemsets(trans, .4, 3)
    assert counts[("a", "b")] == 3
    assert ("a", "b", "c") not in counts  # count 1, below minimum 2
    rules = MOD.generate_rules(counts, len(trans), .5, 0)
    r = next(r for r in rules if r["antecedent"] == "a" and r["consequent"] == "b")
    assert abs(r["support"] - .6) < 1e-10
    assert abs(r["confidence"] - .75) < 1e-10
    assert abs(r["lift"] - .9375) < 1e-10


def test_baseline_preserves_both_margins():
    trans = [frozenset(x) for x in [("a", "b", "c"), ("a", "c", "d"),
                                    ("b", "c", "d"), ("a", "b", "d"), ("b", "d")]]
    shuffled = MOD.randomize_transactions(trans, 42, swaps_per_label=40)
    assert [len(t) for t in shuffled] == [len(t) for t in trans]
    assert Counter(x for tr in shuffled for x in tr) == Counter(x for tr in trans for x in tr)
    assert shuffled == MOD.randomize_transactions(trans, 42, swaps_per_label=40)


def test_no_future_data_in_discovery_or_input_mutation():
    tx = [frozenset(["a", "b"]), frozenset(["a", "c"]), frozenset(["b", "c"])]
    before = tx.copy()
    result = MOD.mine_frequent_itemsets(tx, 1/3, 3)
    assert tx == before
    assert result[("a", "b")] == 1
    metric = MOD.evaluate_rule([frozenset(["a", "b"]), frozenset(["c"])], ("a",), ("b",))
    assert metric["support"] == .5
    assert metric["confidence"] == 1.0
    assert metric["lift"] == 2.0


def test_pilot_input_loads():
    pilot = MOD.REPO_ROOT / "data" / "processed" / "pilot_700"
    if pilot.is_dir():
        papers = MOD.load_papers(pilot, "topics")
        assert len(papers) == 700
        assert len([p for p in papers if p.year in MOD.DISCOVERY_YEARS]) == 500
        assert len([p for p in papers if p.year in MOD.HOLDOUT_YEARS]) == 200
        assert all(len(p.labels) == 3 for p in papers)
