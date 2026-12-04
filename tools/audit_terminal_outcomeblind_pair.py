#!/usr/bin/env python3
"""Admit one outcome-blind attained-voltage pair under a frozen plan.

Calibrate a finite repeatability ceiling only from prespecified engineering
sham clusters in a separate receipt. Apply its smaller finite ceiling to the
complete common-clock voltage uncertainty tubes, plus the independent
preregistered L1 bound. A peak cap can never be relaxed by sham results.
Do not submit response/current outcomes or treatment/history labels here.

The three SHA-256 pins identify bytes, not chronology. The configuration,
clock qualification and waveform provenance are external declarations.
This is a voltage comparison under the declared interpolation/uncertainty
model, not a guarantee of analog matching, sham exchangeability, or
device mechanism. Do not use terminal means in place of the full traces.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import re

if __package__:
    from .audit_paired_current_dwell import unique_fields
    from . import (audit_terminal_pwl_uncertainty_match as match,
                   audit_terminal_sham_tolerance as shams)
else:
    from audit_paired_current_dwell import unique_fields
    import audit_terminal_pwl_uncertainty_match as match
    import audit_terminal_sham_tolerance as shams

MAX_BYTES = 2_000_000
SHA = re.compile(r"[a-f0-9]{64}\Z")
BASIS = "DECLARED_EXTERNALLY_VERIFIED_COMMON_CLOCK"


def _digest(x):
    if type(x) is not str or not SHA.fullmatch(x):
        raise ValueError("expected exact SHA-256")
    return x


def _doc(raw, expected):
    if type(raw) is not bytes or not 0 < len(raw) <= MAX_BYTES:
        raise ValueError("receipt is not nonempty bounded bytes")
    if sha256(raw).hexdigest() != expected:
        raise ValueError("receipt SHA-256 mismatch")
    return json.loads(raw.decode(), object_pairs_hook=unique_fields)


def _schema(doc, fields):
    if type(doc) is not dict or doc.keys() != set(fields.split()):
        raise ValueError("unexpected plan or evidence fields, or outcomes included")


def audit(raw_plan, plan_sha, raw_sham, sham_sha, raw_pair, pair_sha):
    if len({_digest(plan_sha), _digest(sham_sha), _digest(pair_sha)}) != 3:
        raise ValueError("plan, sham and blinded voltage exports must identify distinct bytes")
    plan, sham, pair = [_doc(b,h) for b,h in ((raw_plan,plan_sha),(raw_sham,sham_sha),
                                            (raw_pair,pair_sha))]
    _schema(plan, "fixture_signature_sha256 clock_basis clock_receipt_sha256 alpha "
                  "hard_budget_v planned_cluster_ids window_s max_gap_a_s max_gap_b_s "
                  "max_abs_integral_vs")
    _schema(sham, "fixture_signature_sha256 evidence")
    _schema(pair, "fixture_signature_sha256 clock_receipt_sha256 trace_a_sha256 "
                  "trace_b_sha256 observed_a observed_b")
    fixture = _digest(plan["fixture_signature_sha256"])
    clock = _digest(plan["clock_receipt_sha256"])
    if plan["clock_basis"] != BASIS or pair["clock_receipt_sha256"] != clock:
        raise ValueError("no matching external common-clock qualification")
    if sham["fixture_signature_sha256"] != fixture or pair["fixture_signature_sha256"] != fixture:
        raise ValueError("shams and voltage pair must match frozen fixture configuration")
    evidence_ids = [_digest(pair[k]) for k in ("trace_a_sha256","trace_b_sha256")]
    if len({plan_sha,sham_sha,pair_sha,fixture,clock,*evidence_ids}) != 7:
        raise ValueError("configuration, clock and input files must not alias these receipts")

    calibration = shams.audit({**sham, **{k:plan[k] for k in ("alpha","hard_budget_v",
                                                               "planned_cluster_ids")}})
    out = {"scope":"OUTCOME_BLIND_VOLTAGE_GATE_UNDER_DECLARED_TUBES",
           "plan_sha256":plan_sha, "sham_sha256":sham_sha, "pair_sha256":pair_sha,
           "fixture_signature_sha256":fixture, "clock_receipt_sha256":clock,
           "shams":calibration}
    if calibration["status"] != "PASS":
        return {**out,"status":"HOLD","reason":"SHAM_THRESHOLD_NOT_RELEASED"}
    threshold = calibration["threshold_v"]
    if threshold is None:
        raise ValueError("passed sham result must supply a finite threshold")
    observed = match.audit({k:pair[k] for k in ("observed_a","observed_b")} |
                           {k:plan[k] for k in ("window_s","max_gap_a_s","max_gap_b_s",
                                                "max_abs_integral_vs")} |
                           {"max_linf_v":threshold})
    return {**out,"status":observed["status"],"voltage_pair":observed}


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("plan","sham","pair"):
        p.add_argument(name,type=Path)
        p.add_argument("--expected-"+name+"-sha256",required=True)
    ns=p.parse_args(argv)
    try:
        args=[]
        for name in ("plan","sham","pair"):
            with getattr(ns,name).open("rb") as f:
                args.extend((f.read(MAX_BYTES+1),getattr(ns,"expected_"+name+"_sha256")))
        out=audit(*args)
    except (OSError,ValueError,TypeError,KeyError,RecursionError,ArithmeticError) as exc:
        out={"status":"HOLD","reason":str(exc)}
    print(json.dumps(out,sort_keys=True))
    return 0 if out["status"] == "PASS" else 2


if __name__=="__main__":
    raise SystemExit(main())
