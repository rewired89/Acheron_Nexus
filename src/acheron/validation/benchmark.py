"""Retrospective benchmark for MODE 6's GRN leg: blind, temporally-held-out
predictions scored against published perturbation outcomes.

THIS IS NOT THE TRACK RECORD. The only figure this project may present as its
real predictive accuracy is `acheron report --accuracy` (forward-tested,
ledger-logged predictions). Everything produced here carries `BANNER`, is
written under `data_dir/validation/`, and never touches `rag/ledger.py`.

Why the numbers can be trusted as a retrospective test:
  - Cases are supplied by a person from published experiments. Each must carry
    a source citation and a verbatim outcome quote; this module ships NO cases
    (inventing them would break the project's no-invented-facts rule).
  - Temporal holdout: for each case the parameter corpus is frozen to records
    whose own `paper_date` is strictly earlier than the case's experiment date.
    Records with no parseable date are excluded (earliness can't be proven).
    A SHA-256 over the frozen records is stored with every prediction.
  - Blind by construction: phase 1 (`predict_case`) receives a `PredictionInput`
    that does not contain the observed outcome. Predictions are written to disk
    before phase 2 joins them to outcomes.
  - Baselines: always-"no_change", expected accuracy of a random guess, and a
    keyword-only baseline that reads a cited sign straight off a directly
    linking record, so MODE 6 must beat something.
  - Calibration: per-tier accuracy with Wilson intervals, and whether tier
    ordering holds. Small-n results are flagged.

Scope: the gene-expression leg only (does knocking down gene A move gene B up,
down, or not at all). The bioelectric leg has no published-outcome mapping here;
see `validation/ghk.py` for its independent physics check.

Direction rule: the readout's final simulated deviation from the 1.0 baseline.
`NO_CHANGE_BAND` is an engineering dial (not biology): a final deviation within
the band is called "no_change".
"""

from __future__ import annotations

import hashlib
import json
import tempfile
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Callable, Optional

from pydantic import BaseModel, field_validator

from acheron.extraction.parameter_extractor import ParameterRecord, ParameterStore
from acheron.validation.stats import (
    SMALL_N_THRESHOLD,
    brier_score,
    reliability_by_group,
    tier_ordering_holds,
    wilson_interval,
)

BANNER = (
    "RETROSPECTIVE BENCHMARK, NOT THE LEDGER TRACK RECORD. Cases were scored "
    "against already-published outcomes. The only real predictive accuracy "
    "figure is `acheron report --accuracy`."
)

DIRECTIONS = ("increase", "decrease", "no_change")
NO_CHANGE_BAND = 0.05
_PLACEHOLDER_PREFIX = "FILL IN"


# ======================================================================
# Cases
# ======================================================================
class PredictionInput(BaseModel):
    """Everything a prediction may see. Deliberately has no outcome fields."""

    case_id: str
    organism: str
    perturbation_gene: str
    readout_gene: str
    experiment_date: date
    knockdown_fraction: float = 0.1


class BenchmarkCase(PredictionInput):
    source_citation: str
    observed_direction: str
    outcome_quote: str

    @field_validator("source_citation", "outcome_quote", "case_id", "organism",
                     "perturbation_gene", "readout_gene")
    @classmethod
    def _filled(cls, v: str) -> str:
        v = (v or "").strip()
        if not v or v.upper().startswith(_PLACEHOLDER_PREFIX):
            raise ValueError("must be filled in with real, cited information")
        return v

    @field_validator("observed_direction")
    @classmethod
    def _direction(cls, v: str) -> str:
        if v not in DIRECTIONS:
            raise ValueError(f"observed_direction must be one of {DIRECTIONS}")
        return v

    def prediction_input(self) -> PredictionInput:
        return PredictionInput(**{k: getattr(self, k) for k in PredictionInput.model_fields})


def case_template() -> list[dict]:
    """One deliberately-invalid skeleton; loading it fails until a person
    replaces every FILL IN field with real, cited information."""
    return [{
        "case_id": f"{_PLACEHOLDER_PREFIX}: short unique id",
        "organism": f"{_PLACEHOLDER_PREFIX}: e.g. B. subtilis or S. mediterranea",
        "perturbation_gene": f"{_PLACEHOLDER_PREFIX}",
        "readout_gene": f"{_PLACEHOLDER_PREFIX}",
        "experiment_date": "YYYY-MM-DD (publication date of the experiment's paper)",
        "knockdown_fraction": 0.1,
        "source_citation": f"{_PLACEHOLDER_PREFIX}: DOI or PMID of the experiment",
        "observed_direction": "increase | decrease | no_change",
        "outcome_quote": f"{_PLACEHOLDER_PREFIX}: verbatim sentence stating the result",
    }]


def load_cases(path: Path) -> list[BenchmarkCase]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, list) or not data:
        raise ValueError("cases file must be a non-empty JSON list")
    cases = [BenchmarkCase(**item) for item in data]
    ids = [c.case_id for c in cases]
    if len(set(ids)) != len(ids):
        raise ValueError("case_id values must be unique")
    return cases


# ======================================================================
# Temporal holdout
# ======================================================================
def latest_possible_date(raw: str) -> Optional[date]:
    """Parse YYYY-MM-DD / YYYY-MM / YYYY to the LATEST day it could mean, so a
    vague date can never sneak a record in under a cutoff. None if unparseable."""
    raw = (raw or "").strip()
    try:
        parts = [int(p) for p in raw[:10].split("-") if p]
    except ValueError:
        return None
    if not parts or not (1 <= parts[0] <= 9999):
        return None
    try:
        if len(parts) >= 3:
            return date(parts[0], parts[1], parts[2])
        if len(parts) == 2:
            nxt = date(parts[0] + (parts[1] == 12), 1 if parts[1] == 12 else parts[1] + 1, 1)
            return date.fromordinal(nxt.toordinal() - 1)
        return date(parts[0], 12, 31)
    except ValueError:
        return None


def freeze_corpus(
    records: list[ParameterRecord], cutoff: date
) -> tuple[list[ParameterRecord], dict]:
    """Records whose date is provably strictly before `cutoff`."""
    kept: list[ParameterRecord] = []
    undated = 0
    too_late = 0
    for r in records:
        d = latest_possible_date(r.paper_date)
        if d is None:
            undated += 1
        elif d < cutoff:
            kept.append(r)
        else:
            too_late += 1
    return kept, {
        "cutoff": cutoff.isoformat(),
        "n_kept": len(kept),
        "n_excluded_undated": undated,
        "n_excluded_not_before_cutoff": too_late,
        "corpus_sha256": corpus_hash(kept),
    }


def corpus_hash(records: list[ParameterRecord]) -> str:
    lines = sorted(
        f"{r.record_id}:{hashlib.sha256(r.model_dump_json().encode()).hexdigest()}"
        for r in records
    )
    return hashlib.sha256("\n".join(lines).encode()).hexdigest()


# ======================================================================
# Phase 1: predict (blind to outcomes)
# ======================================================================
Simulator = Callable[..., object]


def _default_simulator(**kwargs):
    from acheron.simulation.grn_model import simulate_grn

    return simulate_grn(**kwargs)


def _direction_from_final(value: float) -> str:
    dev = value - 1.0
    if abs(dev) <= NO_CHANGE_BAND:
        return "no_change"
    return "increase" if dev > 0 else "decrease"


def _norm(name: str) -> str:
    return "".join(ch for ch in name.lower() if ch.isalnum())


def predict_case(
    inp: PredictionInput,
    records: list[ParameterRecord],
    simulator: Optional[Simulator] = None,
) -> dict:
    """Predict one case from the frozen corpus. `inp` has no outcome fields."""
    simulator = simulator or _default_simulator
    frozen, freeze_info = freeze_corpus(records, inp.experiment_date)
    pred: dict = {
        "case_id": inp.case_id,
        "freeze": freeze_info,
        "predicted_direction": None,
        "abstain_reason": None,
        "confidence_tier": None,
        "confidence_score": None,
        "readout_final": None,
        "keyword_baseline": keyword_baseline(inp, frozen),
        "predicted_at": datetime.now(timezone.utc).isoformat(),
    }
    with tempfile.TemporaryDirectory(prefix="acheron_bench_") as tmp:
        store = ParameterStore(Path(tmp))
        store.save_all(frozen)
        try:
            result = simulator(
                organism=inp.organism,
                perturbation_gene=inp.perturbation_gene,
                knockdown_fraction=inp.knockdown_fraction,
                params_dir=Path(tmp),
            )
        except ValueError as exc:
            pred["abstain_reason"] = f"no usable frozen corpus: {exc}"
            return pred
    wanted = _norm(inp.readout_gene)
    series = next((v for k, v in result.trajectories.items() if _norm(k) == wanted), None)
    if series is None:
        pred["abstain_reason"] = (
            f"readout gene '{inp.readout_gene}' is not in the simulated network "
            f"(no cited path within the hop limit in the frozen corpus)"
        )
        pred["confidence_tier"] = result.confidence_tier.value
        pred["confidence_score"] = result.confidence_score
        return pred
    pred["readout_final"] = series[-1]
    pred["predicted_direction"] = _direction_from_final(series[-1])
    pred["confidence_tier"] = result.confidence_tier.value
    pred["confidence_score"] = result.confidence_score
    return pred


def keyword_baseline(inp: PredictionInput, frozen: list[ParameterRecord]) -> Optional[str]:
    """Direction read straight off a directly-linking record's CITED sign.
    None (abstain) if no direct record, the regulator runs the other way, or
    the sign was not stated in the evidence text."""
    from acheron.simulation.grn_model import _edge_from_record

    p, r = _norm(inp.perturbation_gene), _norm(inp.readout_gene)
    for rec in frozen:
        edge = _edge_from_record(rec)
        if edge is None:
            continue
        if _norm(edge["source_gene"]) == p and _norm(edge["target_gene"]) == r:
            if not edge["sign_cited"]:
                continue
            return "decrease" if edge["sign"] == "activation" else "increase"
    return None


# ======================================================================
# Phase 2: score
# ======================================================================
def score_predictions(cases: list[BenchmarkCase], predictions: list[dict]) -> dict:
    by_id = {p["case_id"]: p for p in predictions}
    rows = []
    for c in cases:
        p = by_id[c.case_id]
        pd_ = p["predicted_direction"]
        rows.append({
            "case_id": c.case_id,
            "observed": c.observed_direction,
            "predicted": pd_,
            "correct": (pd_ == c.observed_direction) if pd_ is not None else None,
            "tier": p["confidence_tier"],
            "confidence_score": p["confidence_score"],
            "abstain_reason": p["abstain_reason"],
            "keyword_baseline": p["keyword_baseline"],
            "corpus_sha256": p["freeze"]["corpus_sha256"],
            "n_frozen_records": p["freeze"]["n_kept"],
            "source_citation": c.source_citation,
        })
    n = len(rows)
    answered = [r for r in rows if r["predicted"] is not None]
    k_all = sum(1 for r in rows if r["correct"])
    ci_all = wilson_interval(k_all, n)
    ci_ans = wilson_interval(k_all, len(answered))

    kw_answered = [r for r in rows if r["keyword_baseline"] is not None]
    kw_correct = sum(1 for r in kw_answered if r["keyword_baseline"] == r["observed"])

    reliability = reliability_by_group(
        [r["tier"] for r in answered],
        [bool(r["correct"]) for r in answered],
        [r["confidence_score"] for r in answered],
    ) if answered else {}

    brier = brier_score(
        [r["confidence_score"] for r in answered],
        [1 if r["correct"] else 0 for r in answered],
    ) if answered else None

    return {
        "banner": BANNER,
        "n_cases": n,
        "small_n_warning": (
            f"n={n} < {SMALL_N_THRESHOLD}: the interval is too wide to claim anything "
            f"beyond 'consistent / inconsistent with chance'."
        ) if n < SMALL_N_THRESHOLD else None,
        "model": {
            "n_answered": len(answered),
            "coverage": len(answered) / n if n else None,
            "accuracy_abstain_counts_wrong": k_all / n if n else None,
            "wilson_95_abstain_counts_wrong": list(ci_all) if ci_all else None,
            "accuracy_answered_only": (k_all / len(answered)) if answered else None,
            "wilson_95_answered_only": list(ci_ans) if ci_ans else None,
        },
        "baselines": {
            "always_no_change": sum(1 for r in rows if r["observed"] == "no_change") / n,
            "random_3_class_expected": 1 / 3,
            "random_sign_expected": sum(1 for r in rows if r["observed"] != "no_change") / (2 * n),
            "keyword_only": {
                "n_answered": len(kw_answered),
                "accuracy_answered_only": (kw_correct / len(kw_answered)) if kw_answered else None,
            },
        },
        "calibration": {
            "reliability_by_tier": reliability,
            "tier_ordering_holds": tier_ordering_holds(reliability) if reliability else None,
            "brier_score": brier,
            "brier_caveat": (
                "confidence_score is the cited-edge fraction, not a probability of "
                "being correct by construction. Brier here only tests whether it carries "
                "ranking information; do not read it as a calibrated probability."
            ),
        },
        "cases": rows,
    }


# ======================================================================
# Orchestration
# ======================================================================
def run_benchmark(
    cases: list[BenchmarkCase],
    records: list[ParameterRecord],
    out_dir: Path,
    simulator: Optional[Simulator] = None,
) -> tuple[dict, Path, Path]:
    """Phase 1 (blind predictions, written to disk) then phase 2 (scoring).
    Returns (report, predictions_path, report_path)."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")

    predictions = [predict_case(c.prediction_input(), records, simulator) for c in cases]
    pred_path = out_dir / f"benchmark-predictions-{stamp}.json"
    pred_path.write_text(
        json.dumps({"banner": BANNER, "predictions": predictions}, indent=2, default=str),
        encoding="utf-8",
    )

    report = score_predictions(cases, predictions)
    report_path = out_dir / f"benchmark-report-{stamp}.json"
    report_path.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    return report, pred_path, report_path
