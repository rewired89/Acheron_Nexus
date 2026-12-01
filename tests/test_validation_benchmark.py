"""Tests for validation/benchmark.py.

Offline. The end-to-end tests run the real GRN backend (libRoadRunner) on
synthetic ParameterRecords and are skipped if it isn't installed.
"""

import json
from datetime import date

import pytest

from acheron.extraction.parameter_extractor import ConfidenceTier, ParameterRecord
from acheron.validation import benchmark as bm


def _rec(subject, rtype, obj, paper_date, rate="UNKNOWN", evidence=None, rid=None,
         tier=ConfidenceTier.MEDIUM, score=0.5):
    return ParameterRecord(
        record_id=rid or f"param-{subject}-{rtype}-{obj}",
        subject=subject, relationship_type=rtype, object=obj,
        rate_or_affinity=rate, evidence_text=evidence or f"{subject} {rtype} {obj}",
        organism="B. subtilis", source_type="curated_db", source="subtiwiki",
        paper_id=f"p-{subject}", chunk_id=f"c-{subject}",
        confidence_tier=tier, confidence_score=score, paper_date=paper_date,
    )


def _case(**kw):
    base = dict(
        case_id="c1", organism="B. subtilis", perturbation_gene="geneA",
        readout_gene="geneB", experiment_date="2020-06-01",
        source_citation="doi:10.0000/test-fixture", observed_direction="decrease",
        outcome_quote="test-fixture quote",
    )
    base.update(kw)
    return bm.BenchmarkCase(**base)


# ---- cases ------------------------------------------------------------------
def test_template_does_not_load(tmp_path):
    p = tmp_path / "t.json"
    p.write_text(json.dumps(bm.case_template()))
    with pytest.raises(Exception):
        bm.load_cases(p)


def test_case_requires_citation_quote_and_valid_direction():
    with pytest.raises(Exception):
        _case(source_citation="  ")
    with pytest.raises(Exception):
        _case(outcome_quote="FILL IN: x")
    with pytest.raises(Exception):
        _case(observed_direction="up")


def test_load_cases_rejects_duplicates_and_empty(tmp_path):
    good = _case().model_dump(mode="json")
    p = tmp_path / "c.json"
    p.write_text(json.dumps([good, good]))
    with pytest.raises(ValueError):
        bm.load_cases(p)
    p.write_text("[]")
    with pytest.raises(ValueError):
        bm.load_cases(p)
    p.write_text(json.dumps([good]))
    assert len(bm.load_cases(p)) == 1


def test_prediction_input_has_no_outcome_fields():
    fields = set(bm.PredictionInput.model_fields)
    assert not fields & {"observed_direction", "outcome_quote", "source_citation"}
    assert set(_case().prediction_input().model_dump()) == fields


# ---- temporal holdout -----------------------------------------------------------
def test_latest_possible_date():
    assert bm.latest_possible_date("2019-03-04") == date(2019, 3, 4)
    assert bm.latest_possible_date("2019-02") == date(2019, 2, 28)
    assert bm.latest_possible_date("2019-12") == date(2019, 12, 31)
    assert bm.latest_possible_date("2019") == date(2019, 12, 31)
    assert bm.latest_possible_date("") is None
    assert bm.latest_possible_date("n.d.") is None


def test_freeze_is_strict_conservative_and_hashes():
    recs = [
        _rec("a", "activates", "b", "2019-01-01", rid="r1"),
        _rec("a", "activates", "c", "2020", rid="r2"),          # 2020 not provably < 2020-06-01
        _rec("a", "activates", "d", "2020-06-01", rid="r3"),    # same day: excluded
        _rec("a", "activates", "e", "", rid="r4"),              # undated: excluded
        _rec("a", "activates", "f", "2020-05", rid="r5"),       # May 2020 ok
    ]
    kept, info = bm.freeze_corpus(recs, date(2020, 6, 1))
    assert {r.record_id for r in kept} == {"r1", "r5"}
    assert info["n_excluded_undated"] == 1 and info["n_excluded_not_before_cutoff"] == 2
    _, again = bm.freeze_corpus(recs, date(2020, 6, 1))
    assert info["corpus_sha256"] == again["corpus_sha256"]
    changed = [r.model_copy(update={"rate_or_affinity": "9 nM"}) if r.record_id == "r1" else r
               for r in recs]
    assert bm.freeze_corpus(changed, date(2020, 6, 1))[1]["corpus_sha256"] != info["corpus_sha256"]


# ---- end to end (real GRN backend) -------------------------------------------------
def test_end_to_end_predicts_direction_and_respects_holdout():
    pytest.importorskip("roadrunner")
    pytest.importorskip("antimony")
    early = _rec("geneA", "activates", "geneB", "2019-01-01", rid="param-early")
    # Same edge only available AFTER the cutoff must not be used.
    late_only = [_rec("geneA", "activates", "geneB", "2021-01-01", rid="param-late")]

    pred = bm.predict_case(_case().prediction_input(), [early])
    assert pred["predicted_direction"] == "decrease"
    assert pred["confidence_tier"] == "low"      # sign cited, rate not -> no cited rate
    assert pred["freeze"]["n_kept"] == 1

    held_out = bm.predict_case(_case().prediction_input(), late_only)
    assert held_out["predicted_direction"] is None
    assert "frozen corpus" in held_out["abstain_reason"]


def test_readout_not_in_network_abstains():
    pytest.importorskip("roadrunner")
    pytest.importorskip("antimony")
    recs = [_rec("geneA", "activates", "geneB", "2019-01-01")]
    pred = bm.predict_case(_case(readout_gene="geneZ").prediction_input(), recs)
    assert pred["predicted_direction"] is None
    assert "not in the simulated network" in pred["abstain_reason"]


def test_keyword_baseline():
    recs = [_rec("geneA", "inhibits", "geneB", "2019-01-01")]
    assert bm.keyword_baseline(_case().prediction_input(), recs) == "increase"
    act = [_rec("geneA", "activates", "geneB", "2019-01-01")]
    assert bm.keyword_baseline(_case().prediction_input(), act) == "decrease"
    unsigned = [_rec("geneA", "interacts_with", "geneB", "2019-01-01")]
    assert bm.keyword_baseline(_case().prediction_input(), unsigned) is None
    reverse = [_rec("geneB", "activates", "geneA", "2019-01-01")]
    assert bm.keyword_baseline(_case().prediction_input(), reverse) is None


# ---- scoring (fake predictions; no backend) -------------------------------------------
def _pred(case_id, direction, tier="high", score=0.9, kw=None):
    return {"case_id": case_id, "predicted_direction": direction, "abstain_reason": None,
            "confidence_tier": tier, "confidence_score": score, "keyword_baseline": kw,
            "freeze": {"corpus_sha256": "x", "n_kept": 1}}


def test_scoring_accuracy_baselines_and_small_n_warning():
    cases = [_case(case_id="a", observed_direction="decrease"),
             _case(case_id="b", observed_direction="increase"),
             _case(case_id="c", observed_direction="no_change"),
             _case(case_id="d", observed_direction="decrease")]
    preds = [_pred("a", "decrease", "high", 0.9, kw="decrease"),
             _pred("b", "decrease", "low", 0.1),
             _pred("c", None, "low", 0.0),
             _pred("d", "decrease", "high", 0.8, kw="increase")]
    rep = bm.score_predictions(cases, preds)
    m = rep["model"]
    assert m["n_answered"] == 3 and m["coverage"] == 0.75
    assert m["accuracy_abstain_counts_wrong"] == 0.5          # 2 of 4
    assert m["accuracy_answered_only"] == pytest.approx(2 / 3)
    assert rep["baselines"]["always_no_change"] == 0.25
    assert rep["baselines"]["random_sign_expected"] == pytest.approx(3 / 8)
    assert rep["baselines"]["keyword_only"] == {"n_answered": 2, "accuracy_answered_only": 0.5}
    assert rep["calibration"]["tier_ordering_holds"] is True
    assert rep["calibration"]["reliability_by_tier"]["high"]["n"] == 2
    assert "small_n_warning" in rep and rep["small_n_warning"]
    assert rep["banner"] == bm.BANNER and "NOT THE LEDGER" in rep["banner"]


# ---- orchestration: predictions on disk first, ledger untouched -----------------------
def test_run_benchmark_writes_files_and_never_touches_ledger(tmp_path):
    seen = {}

    def fake_sim(**kw):
        seen["kwargs"] = kw
        raise ValueError("no records")

    cases = [_case()]
    report, pred_path, report_path = bm.run_benchmark(cases, [], tmp_path / "validation", fake_sim)
    assert pred_path.exists() and report_path.exists()
    assert "observed" not in pred_path.read_text()          # outcomes never in the predictions file
    assert "decrease" not in json.dumps(seen["kwargs"], default=str)
    assert pred_path.stat().st_mtime_ns <= report_path.stat().st_mtime_ns
    assert report["model"]["n_answered"] == 0
    assert not (tmp_path / "ledger").exists()
