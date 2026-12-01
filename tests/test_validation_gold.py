"""Tests for validation/gold.py with a fake store (no ChromaDB)."""

import json
from types import SimpleNamespace

import pytest

from acheron.validation import gold

SUBTI_TEXT = (
    "Gene: sigB\n"
    "  - Interacts with RsbW, RsbV (anti-sigma factor partnership)\n"
    "  - Regulated by RsbU (sigma factor, positive): activates sigB\n"
)


class FakeCollection:
    def __init__(self, rows):
        self.rows = rows

    def get(self, include=None):
        return {
            "ids": [r[0] for r in self.rows],
            "documents": [r[1] for r in self.rows],
            "metadatas": [r[2] for r in self.rows],
        }


def _store():
    rows = [
        (f"c{i}", SUBTI_TEXT, {"paper_id": f"subtiwiki:gene:g{i}", "source": "subtiwiki",
                               "organism": "B. subtilis", "title": f"g{i}"})
        for i in range(4)
    ] + [
        ("lit1", "Nothing parameter-like here.",
         {"paper_id": "pm1", "source": "pubmed", "title": "t"}),
        ("lit2", "Also nothing.", {"paper_id": "pm2", "source": "pubmed", "title": "t"}),
    ]
    return SimpleNamespace(collection=FakeCollection(rows))


def test_sample_is_seeded_stratified_and_includes_empty_chunks():
    a = gold.sample_gold_set(_store(), 4, seed=1)
    b = gold.sample_gold_set(_store(), 4, seed=1)
    assert [i["chunk_id"] for i in a["items"]] == [i["chunk_id"] for i in b["items"]]
    assert a["manifest_sha256"] == b["manifest_sha256"]
    assert {i["source"] for i in a["items"]} == {"subtiwiki", "pubmed"}
    assert any(not i["extracted"] for i in a["items"])  # zero-record chunk kept for recall
    assert all(i["missed_facts"] is None for i in a["items"])
    assert a["labeller"].startswith("FILL IN")


def test_sample_errors():
    with pytest.raises(ValueError):
        gold.sample_gold_set(_store(), 0)
    empty = SimpleNamespace(collection=FakeCollection([]))
    with pytest.raises(ValueError):
        gold.sample_gold_set(empty, 3)


def _label(g, labeller, correct=True, missed=0):
    g = json.loads(json.dumps(g))
    g["labeller"] = labeller
    for it in g["items"]:
        it["missed_facts"] = missed
        for e in it["extracted"]:
            e["correct"] = correct
    return g


def _write(tmp_path, name, g):
    p = tmp_path / name
    p.write_text(json.dumps(g), encoding="utf-8")
    return p


def test_unlabelled_file_is_refused(tmp_path):
    g = gold.sample_gold_set(_store(), 4, seed=1)
    with pytest.raises(ValueError):
        gold.score_gold([_write(tmp_path, "blank.json", g)])


def test_score_single_labeller(tmp_path):
    g = gold.sample_gold_set(_store(), 6, seed=2)
    n_rec = sum(len(i["extracted"]) for i in g["items"])
    assert n_rec > 0
    res = gold.score_gold([_write(tmp_path, "a.json", _label(g, "Alice", True, 0))])
    o = res["per_labeller"][0]["overall"]
    assert o["precision"] == 1.0 and o["recall"] == 1.0 and o["tp"] == n_rec
    res2 = gold.score_gold([_write(tmp_path, "b.json", _label(g, "Bob", False, 1))])
    o2 = res2["per_labeller"][0]["overall"]
    assert o2["precision"] == 0.0 and o2["recall"] == 0.0


def test_two_labellers_kappa_and_guards(tmp_path):
    g = gold.sample_gold_set(_store(), 6, seed=2)
    a = _write(tmp_path, "a.json", _label(g, "Alice", True))
    b = _write(tmp_path, "b.json", _label(g, "Bob", True))
    res = gold.score_gold([a, b])
    assert res["agreement"]["n_records_compared"] > 0
    assert res["agreement"]["missed_facts_exact_agreement"] == 1.0
    same = _write(tmp_path, "c.json", _label(g, "Alice", True))
    with pytest.raises(ValueError):
        gold.score_gold([a, same])
    other = gold.sample_gold_set(_store(), 6, seed=99)
    d = _write(tmp_path, "d.json", _label(other, "Carol", True))
    if other["manifest_sha256"] != g["manifest_sha256"]:
        with pytest.raises(ValueError):
            gold.score_gold([a, d])
    with pytest.raises(ValueError):
        gold.score_gold([])
