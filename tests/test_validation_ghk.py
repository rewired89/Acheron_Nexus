"""Tests for validation/ghk.py. Pure physics plus a fake BETSE result; no BETSE run."""

from types import SimpleNamespace

import pytest

from acheron.validation import ghk

INPUTS = {
    "ion_profile": "basic",
    "ions_included": ["Na", "K"],
    "conc_out_mM": {"Na": 145.0, "K": 5.0},
    "conc_in_mM": {"Na": 12.0, "K": 139.0},
    "perm": {"Na": 2e-18, "K": 1e-18},
    "temperature_K": 310.0,
    "active_dynamic_dm": {"Na": 0.0, "K": 6e-18},
}


def test_single_ion_ghk_equals_nernst():
    v = ghk.ghk_vmem_mV({"K": 1.0}, {"K": 5.0}, {"K": 139.0}, 310.0)
    assert v == pytest.approx(ghk.nernst_mV("K", 5.0, 139.0, 310.0), abs=1e-9)
    assert v == pytest.approx(-89.0, abs=1.0)  # sanity: textbook-scale K+ Nernst at 310 K


def test_chloride_is_anion_sign():
    v = ghk.ghk_vmem_mV({"Cl": 1.0}, {"Cl": 115.0}, {"Cl": 4.0}, 310.0)
    assert v == pytest.approx(ghk.nernst_mV("Cl", 115.0, 4.0, 310.0), abs=1e-9)


def test_rejects_divalent():
    with pytest.raises(ValueError):
        ghk.ghk_vmem_mV({"Ca": 1.0}, {"Ca": 2.0}, {"Ca": 1e-4}, 310.0)


def test_blocking_na_hyperpolarizes_and_blocking_k_depolarizes():
    assert ghk.ghk_expected_shift(INPUTS, "Na", 0.5)["delta_mV"] < 0
    assert ghk.ghk_expected_shift(INPUTS, "K", 0.5)["delta_mV"] > 0
    assert ghk.ghk_expected_shift(INPUTS, "Na", 1.0)["delta_mV"] == pytest.approx(0.0)


def test_ghk_input_validation():
    with pytest.raises(ValueError):
        ghk.ghk_expected_shift(INPUTS, "Ca", 0.5)
    with pytest.raises(ValueError):
        ghk.ghk_expected_shift(INPUTS, "Na", 1.5)


def _fake(delta):
    return SimpleNamespace(
        baseline_vmem_mV=-40.0, perturbed_vmem_mV=-40.0 + delta, delta_vmem_mV=delta
    )


def test_compare_sign_agreement_and_zero_flag():
    ok = ghk.compare_with_betse(INPUTS, _fake(-3.0), "Na", 0.5)
    assert ok["sign_agrees"] is True
    bad = ghk.compare_with_betse(INPUTS, _fake(+3.0), "Na", 0.5)
    assert bad["sign_agrees"] is False
    zero = ghk.compare_with_betse(INPUTS, _fake(0.0), "Na", 0.5)
    assert zero["betse_delta_is_zero"] is True and zero["sign_agrees"] is False
    assert any("sign" in c.lower() for c in ok["caveats"])


def test_variant_b_na_has_no_active_channel_so_no_shift_and_k_depolarizes_when_cut():
    na = ghk.ghk_expected_shift(INPUTS, "Na", 0.5)["variant_b_active_channels"]
    assert na["delta_mV"] == pytest.approx(0.0)
    k = ghk.ghk_expected_shift(INPUTS, "K", 0.5)["variant_b_active_channels"]
    assert k["delta_mV"] > 0
    assert k["baseline_mV"] < 0  # with the leak open, resting Vm is negative


def test_zero_tolerance_and_variant_b_agreement_flag():
    k = ghk.compare_with_betse(INPUTS, _fake(+20.0), "K", 0.5)
    assert k["sign_agrees"] is True and k["sign_agrees_variant_b"] is True
    na = ghk.compare_with_betse(INPUTS, _fake(+26.0), "Na", 0.5)
    assert na["sign_agrees"] is False and na["sign_agrees_variant_b"] is False
    tiny = ghk.compare_with_betse(INPUTS, _fake(-0.001), "Na", 1.0)
    assert tiny["betse_delta_is_zero"] is True


def test_run_ghk_check_null_control_uses_injected_simulator(monkeypatch):
    from acheron.simulation import betse_model

    monkeypatch.setattr(betse_model, "_generate_config", lambda w, label: w / "x.yaml")
    monkeypatch.setattr(ghk, "betse_config_inputs", lambda p: INPUTS)
    calls = []

    def sim(channel_class, max_dm_fraction):
        calls.append(max_dm_fraction)
        return _fake(0.0 if max_dm_fraction == 1.0 else 20.0)

    out = ghk.run_ghk_check("K", 0.5, simulate=sim, null_control=True)
    assert calls == [0.5, 1.0]
    assert out["null_control_ok"] is True and out["sign_agrees"] is True
