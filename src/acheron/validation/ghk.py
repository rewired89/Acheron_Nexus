"""Independent physics check on the bioelectric leg: Goldman-Hodgkin-Katz.

The GHK voltage equation is closed-form physics that neither this codebase nor
an LLM wrote or tuned, so it can disagree with BETSE for real. For monovalent
ions:

    Vm = (RT/F) * ln( (sum P_cation*[C]out + sum P_anion*[A]in)
                      / (sum P_cation*[C]in  + sum P_anion*[A]out) )

WHAT IS COMPARED, AND WHAT IS NOT:
  - The analytic side scales the RESTING membrane permeability (the
    `Dm_<ion>` values in BETSE's default tissue profile) of one ion class.
  - `betse_model.simulate_bioelectric` instead scales `max Dm` of the DYNAMIC
    (voltage-gated / leak) channel entries of that class. A gated channel that
    is mostly closed at rest contributes little to resting Vm, so a small or
    zero BETSE delta for a gated-only class is a real, expected divergence,
    not a bug in either side. Only the SIGN of the shift is a robust
    prediction (blocking Na hyperpolarizes, blocking K depolarizes, for any
    physiological gradient); magnitude agreement is reported but never
    asserted.
  - BETSE's default `ion profile` is 'basic' (no Cl-, no Ca2+), whose
    concentrations are not in the config file. The analytic side therefore
    uses the config's `customized ion profile` template values and the
    default tissue `Dm_*` values, and says so in every result.
  - Two analytic variants are reported. (A) scales the resting Dm_<ion> only.
    (B) keeps resting Dm fixed and scales only the DYNAMIC channels of that
    class that are "init active" in the config (they set resting Vm in BETSE,
    e.g. a K leak), treating each as fully open at its `max Dm`. B mirrors what
    betse_model actually perturbs but rests on that fully-open assumption, so it
    is an approximation, not ground truth.
  - Only monovalent ions are handled (Na, K, Cl). Ca2+ is divalent and this
    module refuses it rather than approximate.
"""

from __future__ import annotations

import math
import shutil
import tempfile
from pathlib import Path

R_GAS = 8.314462618  # J/(mol K), CODATA 2018
FARADAY = 96485.33212  # C/mol, CODATA 2018

_VALENCE = {"Na": +1, "K": +1, "Cl": -1}


def ghk_vmem_mV(
    perm: dict[str, float],
    conc_out: dict[str, float],
    conc_in: dict[str, float],
    temperature_K: float,
) -> float:
    """GHK resting potential in mV for monovalent ions in `_VALENCE`."""
    num = den = 0.0
    for ion, p in perm.items():
        z = _VALENCE.get(ion)
        if z is None:
            raise ValueError(f"GHK check supports only monovalent Na/K/Cl, got '{ion}'")
        if z > 0:
            num += p * conc_out[ion]
            den += p * conc_in[ion]
        else:
            num += p * conc_in[ion]
            den += p * conc_out[ion]
    if num <= 0 or den <= 0:
        raise ValueError("GHK needs positive net permeability-weighted concentrations")
    return 1000.0 * (R_GAS * temperature_K / FARADAY) * math.log(num / den)


def nernst_mV(ion: str, c_out: float, c_in: float, temperature_K: float) -> float:
    z = _VALENCE[ion]
    return 1000.0 * (R_GAS * temperature_K / (z * FARADAY)) * math.log(c_out / c_in)


def betse_config_inputs(config_path: Path) -> dict:
    """Read the analytic inputs from a real generated BETSE config. Raises
    KeyError if the file lacks a key rather than substituting a default."""
    from ruamel.yaml import YAML

    cfg = YAML().load(Path(config_path).read_text(encoding="utf-8"))
    prof = cfg["general options"]["customized ion profile"]
    dm = cfg["tissue profile definition"]["tissue"]["default"]["diffusion constants"]
    profile = str(cfg["general options"]["ion profile"])
    # BETSE's 'basic' / 'basic_Ca' profiles contain no Cl-, so Cl must not
    # enter the analytic baseline for them.
    ions = ("Na", "K") if profile in ("basic", "basic_Ca") else ("Na", "K", "Cl")
    return {
        "ion_profile": profile,
        "ions_included": list(ions),
        "conc_out_mM": {i: float(prof[f"extracellular {i}+ concentration"] if i != "Cl"
                                 else prof["extracellular Cl- concentration"]) for i in ions},
        "conc_in_mM": {i: float(prof[f"cytosolic {i}+ concentration"] if i != "Cl"
                                else prof["cytosolic Cl- concentration"]) for i in ions},
        "perm": {i: float(dm[f"Dm_{i}"]) for i in ions},
        "temperature_K": float(cfg["variable settings"]["temperature"]),
        # init-active dynamic channels, summed per class (max Dm, m2/s)
        "active_dynamic_dm": _active_dynamic_dm(cfg, ions),
    }


def _active_dynamic_dm(cfg, ions) -> dict:
    out = {i: 0.0 for i in ions}
    for ch in (cfg.get("general network") or {}).get("channels") or []:
        cls = ch.get("channel class")
        if cls in out and bool(ch.get("init active")):
            out[cls] += float(ch["max Dm"])
    return out


def ghk_expected_shift(inputs: dict, channel_class: str, fraction: float) -> dict:
    """Analytic Vm before/after scaling one ion's resting permeability."""
    if channel_class not in ("Na", "K"):
        raise ValueError("only Na and K are checked (matches betse_model's scope)")
    if not (0.0 <= fraction <= 1.0):
        raise ValueError("fraction must be between 0 and 1")
    args = (inputs["conc_out_mM"], inputs["conc_in_mM"], inputs["temperature_K"])
    base = ghk_vmem_mV(inputs["perm"], *args)
    scaled = dict(inputs["perm"])
    scaled[channel_class] *= fraction
    after = ghk_vmem_mV(scaled, *args)
    out = {"baseline_mV": base, "perturbed_mV": after, "delta_mV": after - base}
    # Variant B: only init-active dynamic channels of this class are scaled.
    dyn = inputs.get("active_dynamic_dm") or {}
    if dyn:
        eff = {i: inputs["perm"][i] + dyn.get(i, 0.0) for i in inputs["perm"]}
        eff_after = dict(eff)
        base_dm = inputs["perm"][channel_class]
        eff_after[channel_class] = base_dm + fraction * dyn.get(channel_class, 0.0)
        b0 = ghk_vmem_mV(eff, *args)
        b1 = ghk_vmem_mV(eff_after, *args)
        out["variant_b_active_channels"] = {
            "baseline_mV": b0, "perturbed_mV": b1, "delta_mV": b1 - b0,
            "active_dynamic_dm_in_class": dyn.get(channel_class, 0.0),
        }
    return out


def compare_with_betse(inputs: dict, betse_result, channel_class: str, fraction: float) -> dict:
    """Sign/magnitude comparison of a real BETSE result with the GHK shift."""
    exp = ghk_expected_shift(inputs, channel_class, fraction)
    b = float(betse_result.delta_vmem_mV)
    def sgn(x: float, tol: float = 0.05) -> int:  # BETSE logs Vmem to 1e-3 mV
        return (x > tol) - (x < -tol)

    sign_expected = sgn(exp["delta_mV"])
    sign_betse = sgn(b)
    vb = exp.get("variant_b_active_channels")
    return {
        "channel_class": channel_class,
        "fraction": fraction,
        "ghk": exp,
        "betse": {
            "baseline_mV": betse_result.baseline_vmem_mV,
            "perturbed_mV": betse_result.perturbed_vmem_mV,
            "delta_mV": b,
        },
        "baseline_gap_mV": betse_result.baseline_vmem_mV - exp["baseline_mV"],
        "sign_agrees": sign_expected == sign_betse,
        "sign_agrees_variant_b": (sgn(vb["delta_mV"]) == sign_betse) if vb else None,
        "betse_delta_is_zero": sign_betse == 0,
        "ion_profile_used_by_betse": inputs["ion_profile"],
        "caveats": [
            "Analytic side scales resting Dm_<ion>; BETSE scales dynamic-channel max Dm. "
            "Only the sign is a robust prediction. Magnitude is informational.",
            "BETSE default profile is 'basic'; GHK used the config's customized ion "
            "profile template and default tissue Dm values.",
            "Agreement validates the physics, not any biological claim.",
        ],
    }


def run_ghk_check(
    channel_class: str, fraction: float, simulate=None, null_control: bool = False
) -> dict:
    """Generate a real BETSE default config, run the real BETSE perturbation,
    and compare to GHK. `simulate` is injectable for tests. With
    `null_control=True` a fraction=1.0 run (no real change) is added: its
    delta must be ~0 or the perturbation plumbing itself is shifting Vmem."""
    from acheron.simulation import betse_model

    simulate = simulate or betse_model.simulate_bioelectric
    work = Path(tempfile.mkdtemp(prefix="acheron_ghk_"))
    try:
        cfg = betse_model._generate_config(work, "ghk")
        inputs = betse_config_inputs(cfg)
    finally:
        shutil.rmtree(work, ignore_errors=True)
    result = simulate(channel_class=channel_class, max_dm_fraction=fraction)
    out = compare_with_betse(inputs, result, channel_class, fraction)
    if null_control:
        ctrl = simulate(channel_class=channel_class, max_dm_fraction=1.0)
        out["null_control_delta_mV"] = float(ctrl.delta_vmem_mV)
        out["null_control_ok"] = abs(float(ctrl.delta_vmem_mV)) <= 0.05
    return out
