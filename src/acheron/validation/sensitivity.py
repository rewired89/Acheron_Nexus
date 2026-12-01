"""Global sensitivity analysis of the GRN leg's engineering dials (SALib).

Question answered: when the simulated knockdown effect is large, is that
because of cited data, or because of a dial nobody measured? The inputs varied
are exactly the quantities `simulation/grn_model.py` documents as engineering
placeholders, never as cited values:

  - `decay_rate`                 (one structural constant for every gene)
  - `knockdown_fraction`         (how hard the perturbed gene is held down)
  - `placeholder_rate_constant`  (rate for every UNCITED edge only; cited
                                  edges keep their verbatim cited value)

Ranges are explicit ENGINEERING ranges (decay and placeholder rate swept over
two decades on a log scale around their defaults, knockdown over [0, 0.5]).
They are not biological claims; pass your own via `bounds` if you have a
reason. Cited rate constants are held at their cited values and are NOT varied
here, so this answers "how much does the uncited part of the model matter",
not "how uncertain is each cited measurement".

Output metric: the readout gene's final deviation from baseline (signed) if
`readout_gene` is given, else the mean absolute final deviation across all
non-perturbed genes in the simulated network.

If the network has zero uncited edges the placeholder dial cannot matter; that
is reported as a sanity result, not hidden.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Callable, Optional

DEFAULT_BOUNDS = {
    # name: (low, high, scale)
    "decay_rate": (0.01, 1.0, "log10"),
    "knockdown_fraction": (0.0, 0.5, "linear"),
    "placeholder_rate_constant": (0.1, 10.0, "log10"),
}


class SensitivityBackendUnavailable(RuntimeError):
    def __init__(self) -> None:
        super().__init__(
            "Sensitivity analysis requires SALib. Install with: pip install SALib "
            "(or: pip install -e \".[validation]\")"
        )


def _problem(bounds: dict) -> dict:
    names = list(bounds)
    out_bounds = []
    for n in names:
        lo, hi, scale = bounds[n]
        out_bounds.append([math.log10(lo), math.log10(hi)] if scale == "log10" else [lo, hi])
    return {"num_vars": len(names), "names": names, "bounds": out_bounds}


def _to_params(names: list[str], row, bounds: dict) -> dict:
    return {
        n: (10 ** float(v) if bounds[n][2] == "log10" else float(v))
        for n, v in zip(names, row)
    }


def run_sensitivity(
    organism: str,
    perturbation_gene: str,
    *,
    method: str = "morris",
    n: int = 32,
    readout_gene: Optional[str] = None,
    bounds: Optional[dict] = None,
    params_dir: Optional[Path] = None,
    simulator: Optional[Callable] = None,
    seed: int = 0,
) -> dict:
    try:
        import numpy as np
        from SALib.analyze import morris as morris_analyze
        from SALib.analyze import sobol as sobol_analyze
        from SALib.sample import morris as morris_sample
        from SALib.sample import sobol as sobol_sample
    except ImportError as exc:
        raise SensitivityBackendUnavailable() from exc

    if method not in ("morris", "sobol"):
        raise ValueError("method must be 'morris' or 'sobol'")
    if simulator is None:
        from acheron.simulation.grn_model import simulate_grn as simulator

    bounds = bounds or DEFAULT_BOUNDS
    problem = _problem(bounds)
    names = problem["names"]

    if method == "morris":
        X = morris_sample.sample(problem, N=n, num_levels=4, seed=seed)
    else:
        X = sobol_sample.sample(problem, N=n, calc_second_order=False, seed=seed)

    wanted = "".join(c for c in (readout_gene or "").lower() if c.isalnum())
    n_uncited = n_total = None
    Y = np.empty(len(X))
    for i, row in enumerate(X):
        res = simulator(
            organism=organism,
            perturbation_gene=perturbation_gene,
            params_dir=params_dir,
            **_to_params(names, row, bounds),
        )
        n_total = res.n_total_edges
        n_uncited = res.n_total_edges - res.n_cited_edges
        if wanted:
            series = next((v for k, v in res.trajectories.items()
                           if "".join(c for c in k.lower() if c.isalnum()) == wanted), None)
            if series is None:
                raise ValueError(f"readout gene '{readout_gene}' not in the simulated network")
            Y[i] = series[-1] - 1.0
        else:
            others = [v[-1] for k, v in res.trajectories.items()
                      if "".join(c for c in k.lower() if c.isalnum())
                      != "".join(c for c in perturbation_gene.lower() if c.isalnum())]
            if not others:
                raise ValueError("no downstream genes in the simulated network to measure")
            Y[i] = sum(abs(x - 1.0) for x in others) / len(others)

    if method == "morris":
        a = morris_analyze.analyze(problem, X, Y, num_levels=4, seed=seed)
        indices = {nm: {"mu": float(a["mu"][j]), "mu_star": float(a["mu_star"][j]),
                        "sigma": float(a["sigma"][j])} for j, nm in enumerate(names)}
        total = sum(v["mu_star"] for v in indices.values())
        share = {nm: (v["mu_star"] / total if total > 0 else None) for nm, v in indices.items()}
        share_label = "mu_star share of total (screening, not a variance fraction)"
    else:
        a = sobol_analyze.analyze(problem, Y, calc_second_order=False, seed=seed)
        indices = {nm: {"S1": float(a["S1"][j]), "S1_conf": float(a["S1_conf"][j]),
                        "ST": float(a["ST"][j]), "ST_conf": float(a["ST_conf"][j])}
                   for j, nm in enumerate(names)}
        share = {nm: v["ST"] for nm, v in indices.items()}
        share_label = "Sobol total-order index ST"

    return {
        "banner": "INTERNAL-CONSISTENCY CHECK on engineering dials, not a biological validation.",
        "method": method,
        "n_model_evaluations": int(len(X)),
        "metric": f"final deviation of '{readout_gene}'" if readout_gene
                  else "mean absolute final deviation across downstream genes",
        "bounds": {k: list(v) for k, v in bounds.items()},
        "network": {"n_edges": n_total, "n_uncited_edges": n_uncited},
        "indices": indices,
        "importance": share,
        "importance_label": share_label,
        "output_mean": float(Y.mean()),
        "output_std": float(Y.std()),
        "reading_guide": (
            "If `placeholder_rate_constant` (or decay_rate) dominates, the headline effect is "
            "driven by an unmeasured dial. If n_uncited_edges is 0, the placeholder dial should "
            "show ~0 importance; anything else indicates a bug."
        ),
    }
