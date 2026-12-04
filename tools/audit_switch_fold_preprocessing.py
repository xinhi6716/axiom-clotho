#!/usr/bin/env python3
"""Audit a pinned whole-wafer out-of-fold preprocessing plan and its receipts.

Both documents are declarations, not a proof of actual feature provenance.
TRAIN_FULL stages must declare every training chip and wafer; STATELESS
stages must declare no fitting inputs. Their ordered features must exactly
match the pinned chain. In this outer-CV contract each wafer is held once.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import re

if __package__:
    from .audit_paired_current_dwell import unique_fields
else:
    from audit_paired_current_dwell import unique_fields

MAX_BYTES = 2_000_000
MAX_CHIPS = 4096
MAX_FOLDS = 128
MAX_STAGES = 32
MAX_FEATURES = 512
IDENT = re.compile(r"[A-Za-z0-9_.:-]{1,80}\Z")


def _is_id(value):
    return type(value) is str and IDENT.fullmatch(value) is not None


def _fields(value, keys, label):
    if type(value) is not dict or value.keys() != keys:
        raise ValueError(f"unexpected {label} fields")
    return value


def _load(raw, pin, keys, label):
    if type(raw) is not bytes or not 0 < len(raw) <= MAX_BYTES:
        raise ValueError(f"invalid {label} receipt size")
    if sha256(raw).hexdigest() != pin:
        raise ValueError(f"{label} SHA-256 mismatch")
    return _fields(json.loads(raw.decode("utf-8"), object_pairs_hook=unique_fields), keys, label)


def _ids(seq, cap, label, min_size=0):
    if (type(seq) is not list or not min_size <= len(seq) <= cap
            or not all(_is_id(x) for x in seq) or len(set(seq)) != len(seq)):
        raise ValueError(f"invalid or repeated {label} identifiers")
    return seq


def _plan(raw, pin):
    p = _load(raw, pin, {"chips", "folds", "stages", "oof_required"}, "plan")
    chips = p["chips"]
    if (type(chips) is not dict or not 2 <= len(chips) <= MAX_CHIPS
            or not all(_is_id(x) and _is_id(y) for x, y in chips.items())):
        raise ValueError("expected a named physical chip-to-wafer roster")
    wafers = set(chips.values())
    folds = p["folds"]
    if (type(folds) is not dict or not 2 <= len(folds) <= MAX_FOLDS
            or not all(_is_id(k) for k in folds)):
        raise ValueError("expected named outer folds")
    assigned = set()
    for names in folds.values():
        held = set(_ids(names, MAX_CHIPS, "held wafer", 1))
        if held & assigned or not held <= wafers:
            raise ValueError("held wafers must be known and assigned exactly once")
        assigned |= held
    if assigned != wafers:
        raise ValueError("outer fold plan omits physical wafers")
    stages = p["stages"]
    if type(stages) is not list or not 1 <= len(stages) <= MAX_STAGES:
        raise ValueError("expected a bounded nonempty preprocessing chain")
    seen, preceding = set(), None
    for s in stages:
        _fields(s, {"id", "input", "output", "fit"}, "plan stage")
        if not _is_id(s["id"]) or s["id"] in seen or s["fit"] not in ("TRAIN_FULL", "STATELESS"):
            raise ValueError("invalid stage ID, duplicate stage or fitting policy")
        seen.add(s["id"])
        inputs = _ids(s["input"], MAX_FEATURES, "input feature", 1)
        if preceding is not None and inputs != preceding:
            raise ValueError("adjacent preprocessing feature chains disagree")
        preceding = _ids(s["output"], MAX_FEATURES, "output feature", 1)
    if type(p["oof_required"]) is not bool:
        raise ValueError("oof_required must be boolean")
    return chips, folds, stages, p["oof_required"]


def audit(plan_raw, manifest_raw, *, expected_plan_sha256, expected_manifest_sha256):
    chips, folds, stages, oof_required = _plan(plan_raw, expected_plan_sha256)
    m = _load(manifest_raw, expected_manifest_sha256, {"folds"}, "manifest")["folds"]
    if type(m) is not dict or m.keys() != folds.keys():
        raise ValueError("manifest must cover exactly the pinned outer folds")
    results = []
    for fold in sorted(folds):
        row = _fields(m[fold], {"train_chips", "held_chips", "stages", "predictions"}, "fold")
        held_wafers = set(folds[fold])
        held = {chip for chip, wafer in chips.items() if wafer in held_wafers}
        train = chips.keys() - held
        train_wafers = {chips[c] for c in train}
        for label, expected in (("train_chips", train), ("held_chips", held)):
            if set(_ids(row[label], MAX_CHIPS, label)) != expected:
                raise ValueError(f"{fold}: {label} differs from the whole-wafer roster")
        manifests = row["stages"]
        if type(manifests) is not list or len(manifests) != len(stages):
            raise ValueError(f"{fold}: incomplete transform chain")
        for spec, r in zip(stages, manifests):
            _fields(r, {"id", "input", "output", "fit", "fit_chips", "fit_wafers"}, "stage receipt")
            if any(r[k] != spec[k] for k in spec):
                raise ValueError(f"{fold}: stage metadata or ordered feature dimensions differ")
            fit = set(_ids(r["fit_chips"], MAX_CHIPS, "fit chip"))
            fw = set(_ids(r["fit_wafers"], MAX_CHIPS, "fit wafer"))
            if fit & held or fw & held_wafers:
                raise ValueError(f"{fold}/{spec['id']}: held identity used for fitting statistics")
            should_fit = spec["fit"] == "TRAIN_FULL"
            if fit != (train if should_fit else set()) or fw != (train_wafers if should_fit else set()):
                raise ValueError(f"{fold}/{spec['id']}: fitted roster differs from pinned policy")
        pred = row["predictions"]
        if pred is None and oof_required:
            raise ValueError(f"{fold}: pinned OOF roster is required")
        if pred is not None and set(_ids(pred, MAX_CHIPS, "OOF prediction chip")) != held:
            raise ValueError(f"{fold}: OOF prediction roster differs from held chips")
        results.append({"fold_id": fold, "train_chips": len(train), "held_chips": len(held),
                        "train_wafers": len(train_wafers), "held_wafers": len(held_wafers),
                        "oof_roster_checked": pred is not None})
    return {"scope": "PINNED_DECLARED_WHOLE_WAFER_FOLDS_AND_PREPROCESSING_NOT_TRACE_PROVENANCE",
            "plan_sha256": expected_plan_sha256, "manifest_sha256": expected_manifest_sha256,
            "status": "PASS_DECLARED_CHAIN", "stages": len(stages), "folds": results,
            "oof_complete": all(row["oof_roster_checked"] for row in results)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("plan", "manifest"):
        parser.add_argument(name, type=Path)
        parser.add_argument(f"--expected-{name}-sha256", required=True)
    args = parser.parse_args(argv)
    try:
        with args.plan.open("rb") as handle:
            plan = handle.read(MAX_BYTES+1)
        with args.manifest.open("rb") as handle:
            manifest = handle.read(MAX_BYTES+1)
        out = audit(plan, manifest, expected_plan_sha256=args.expected_plan_sha256,
                    expected_manifest_sha256=args.expected_manifest_sha256)
    except (OSError, ValueError, RecursionError) as exc:
        parser.exit(2, f"switch fold preprocessing audit unavailable: {exc}\n")
    print(json.dumps(out, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
