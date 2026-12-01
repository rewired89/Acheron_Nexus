"""Tests for validation/sensitivity.py (real GRN backend + SALib; skipped if absent)."""

import pytest

pytest.importorskip("roadrunner")
pytest.importorskip("antimony")
pytest.importorskip("SALib")

from acheron.extraction.parameter_extractor import ConfidenceTier, ParameterRecord, ParameterStore
from acheron.validation.sensitivity import run_sensitivity


def _store(tmp_path, rate):
    store = ParameterStore(tmp_path)
    for i, (s, o) in enumerate([("geneA", "geneB"), ("geneB", "geneC")]):
        store.save(ParameterRecord(
            record_id=f"param-{i}", subject=s, relationship_type="activates", object=o,
            rate_or_affinity=rate, evidence_text=f"{s} activates {o}", organism="B. subtilis",
            source="subtiwiki", paper_id=f"p{i}", chunk_id=f"c{i}",
            confidence_tier=ConfidenceTier.MEDIUM, confidence_score=0.5,
        ))
    return tmp_path


def test_uncited_network_is_sensitive_to_placeholder_dial(tmp_path):
    d = _store(tmp_path, "UNKNOWN")
    res = run_sensitivity("B. subtilis", "geneA", method="morris", n=6, params_dir=d)
    assert res["network"]["n_uncited_edges"] == 2
    assert res["indices"]["placeholder_rate_constant"]["mu_star"] > 0
    assert res["n_model_evaluations"] == 6 * 4
    assert "INTERNAL-CONSISTENCY" in res["banner"]


def test_fully_cited_network_ignores_placeholder_dial(tmp_path):
    d = _store(tmp_path, "5 nM")
    res = run_sensitivity("B. subtilis", "geneA", method="morris", n=6, params_dir=d)
    assert res["network"]["n_uncited_edges"] == 0
    assert res["indices"]["placeholder_rate_constant"]["mu_star"] == pytest.approx(0.0, abs=1e-9)


def test_sobol_runs_and_bad_method_rejected(tmp_path):
    d = _store(tmp_path, "UNKNOWN")
    res = run_sensitivity("B. subtilis", "geneA", method="sobol", n=8, readout_gene="geneC",
                          params_dir=d)
    assert "ST" in res["indices"]["decay_rate"]
    with pytest.raises(ValueError):
        run_sensitivity("B. subtilis", "geneA", method="nope", params_dir=d)
    with pytest.raises(ValueError):
        run_sensitivity("B. subtilis", "geneA", readout_gene="geneZ", n=4, params_dir=d)
