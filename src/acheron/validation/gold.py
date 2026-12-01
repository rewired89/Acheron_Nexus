"""Human-labelled gold set for the parameter-extraction layer.

`extraction/parameter_extractor.py` turns indexed chunks into
`(subject) -[relationship]-> (object)` records. Nothing currently measures how
often those records are RIGHT or how many stated facts they MISS. This module
makes that measurable, with one rule: the labels must come from a person, never
from this codebase or an LLM. `sample_gold_set` produces a blank labelling file;
`score_gold` refuses a file that still has unlabelled items.

Sampling is uniform over chunks (seeded, stratified round-robin across
sources) INCLUDING chunks that yielded zero records, because recall is
unmeasurable without them.

Labels, per chunk:
  - `correct` for each extracted record: true only if the chunk text really
    states that relationship between those entities (and, when a rate/affinity
    is shown, that exact value).
  - `missed_facts`: how many separate, extractable relationships the chunk
    states that the extractor did not return.

Metrics: precision = TP/(TP+FP); recall = TP/(TP+missed); both per source with
Wilson intervals, a numeric-value-only precision (records that carry a cited
rate/affinity), and Cohen's kappa on `correct` when two labellers are scored.
"""

from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path

from acheron.extraction.parameter_extractor import (
    UNKNOWN,
    _reconstruct_chunk,
    extract_from_chunk,
)
from acheron.validation.stats import cohens_kappa, precision_recall, wilson_interval

SCHEMA_VERSION = 1


def sample_gold_set(store, n: int, seed: int = 0) -> dict:
    """Draw `n` chunks from an indexed VectorStore into a blank labelling file."""
    if n <= 0:
        raise ValueError("n must be positive")
    raw = store.collection.get(include=["documents", "metadatas"])
    items_by_source: dict[str, list] = {}
    rows = zip(raw.get("ids", []), raw.get("documents", []), raw.get("metadatas", []))
    for cid, doc, meta in rows:
        chunk = _reconstruct_chunk(cid, doc, meta or {})
        src = str((meta or {}).get("source", "")) or "unknown"
        items_by_source.setdefault(src, []).append(chunk)
    if not items_by_source:
        raise ValueError("the vector store has no chunks to sample")

    rng = random.Random(seed)
    for lst in items_by_source.values():
        lst.sort(key=lambda c: c.chunk_id)
        rng.shuffle(lst)
    order = sorted(items_by_source)
    picked = []
    while len(picked) < n and any(items_by_source[s] for s in order):
        for s in order:
            if items_by_source[s] and len(picked) < n:
                picked.append(items_by_source[s].pop())

    items = []
    for chunk in picked:
        recs = extract_from_chunk(chunk)
        items.append({
            "chunk_id": chunk.chunk_id,
            "source": str((chunk.metadata or {}).get("source", "")) or "unknown",
            "organism": chunk.organism,
            "text": chunk.text,
            "extracted": [{
                "subject": r.subject,
                "relationship_type": r.relationship_type,
                "object": r.object,
                "rate_or_affinity": r.rate_or_affinity,
                "evidence_text": r.evidence_text,
                "correct": None,  # LABELLER: true / false
            } for r in recs],
            "missed_facts": None,  # LABELLER: integer >= 0
        })
    ids = [i["chunk_id"] for i in items]
    return {
        "schema_version": SCHEMA_VERSION,
        "seed": seed,
        "n_requested": n,
        "n_sampled": len(items),
        "manifest_sha256": hashlib.sha256("\n".join(sorted(ids)).encode()).hexdigest(),
        "labeller": "FILL IN: name of the human labeller",
        "instructions": __doc__,
        "items": items,
    }


def write_gold_set(gold: dict, path: Path) -> None:
    Path(path).write_text(json.dumps(gold, indent=2), encoding="utf-8")


def _validate(gold: dict) -> None:
    if str(gold.get("labeller", "")).upper().startswith("FILL IN") or not gold.get("labeller"):
        raise ValueError("labeller name is not filled in")
    for it in gold["items"]:
        if it.get("missed_facts") is None or not isinstance(it["missed_facts"], int) \
                or it["missed_facts"] < 0:
            raise ValueError(f"chunk {it['chunk_id']}: missed_facts must be an integer >= 0")
        for k, e in enumerate(it["extracted"]):
            if not isinstance(e.get("correct"), bool):
                raise ValueError(
                    f"chunk {it['chunk_id']} record {k}: 'correct' must be true or false"
                )


def _score_one(gold: dict) -> dict:
    _validate(gold)
    per_src: dict[str, dict] = {}
    tot = {"tp": 0, "fp": 0, "fn": 0}
    num = {"tp": 0, "fp": 0}
    for it in gold["items"]:
        s = per_src.setdefault(it["source"], {"tp": 0, "fp": 0, "fn": 0, "chunks": 0})
        s["chunks"] += 1
        s["fn"] += it["missed_facts"]
        tot["fn"] += it["missed_facts"]
        for e in it["extracted"]:
            key = "tp" if e["correct"] else "fp"
            s[key] += 1
            tot[key] += 1
            if e["rate_or_affinity"] != UNKNOWN:
                num[key] += 1

    def block(d: dict) -> dict:
        pr = precision_recall(d["tp"], d["fp"], d["fn"])
        ci_p = wilson_interval(d["tp"], d["tp"] + d["fp"])
        ci_r = wilson_interval(d["tp"], d["tp"] + d["fn"])
        return {**d, **pr,
                "precision_wilson_95": list(ci_p) if ci_p else None,
                "recall_wilson_95": list(ci_r) if ci_r else None}

    numeric_n = num["tp"] + num["fp"]
    return {
        "labeller": gold["labeller"],
        "overall": block(tot),
        "by_source": {k: block(v) for k, v in sorted(per_src.items())},
        "numeric_value_records": {
            "n": numeric_n,
            "precision": (num["tp"] / numeric_n) if numeric_n else None,
            "note": "records whose rate_or_affinity is a cited value, not UNKNOWN",
        },
    }


def score_gold(files: list[Path]) -> dict:
    """Score one or two labelled files. Two files must cover the same chunks."""
    if not files or len(files) > 2:
        raise ValueError("pass one or two labelled gold files")
    golds = [json.loads(Path(f).read_text(encoding="utf-8")) for f in files]
    out = {"per_labeller": [_score_one(g) for g in golds]}
    if len(golds) == 2:
        a, b = golds
        if a["manifest_sha256"] != b["manifest_sha256"]:
            raise ValueError("the two files were not drawn from the same sample")
        if a["labeller"] == b["labeller"]:
            raise ValueError("both files have the same labeller name; need two people")
        la = [e["correct"] for it in a["items"] for e in it["extracted"]]
        lb = [e["correct"] for it in b["items"] for e in it["extracted"]]
        out["agreement"] = {
            "n_records_compared": len(la),
            "cohens_kappa_correct": cohens_kappa(la, lb),
            "missed_facts_exact_agreement": (
                sum(1 for x, y in zip(a["items"], b["items"])
                    if x["missed_facts"] == y["missed_facts"]) / len(a["items"])
                if a["items"] else None
            ),
        }
    return out
