#!/usr/bin/env python3
"""Release a sham repeatability tolerance only within a frozen technical budget.

Freeze one ID and one prespecified scalar absolute terminal voltage residual
summary per physical session/fixture cluster, without treatment labels.
For each qualified cluster the supplied value must upper-bound its latent
summary. Explicitly missing/unqualified clusters stay in the roster with
a mathematically infinite upper bound. Do not shrink the roster.

For n registered clusters, k=ceil((n+1)(1-alpha)). Their kth upper bound
dominates the kth latent residual and gives a marginal prediction rule for
one future exchangeable cluster with the same frozen summary/measurement
regime, if these assumptions are justified externally. If k>n or the
selected upper bound is infinite, the threshold cannot be released. A
finite bound exceeding the engineering budget is not clipped or released.
The rank does not establish conditional coverage given release, nor the
physical independence, exchangeability or upper-bound validity of any data.

CLI requires two independently pinned files. Plan fields: alpha,
hard_budget_v, fixture_signature_sha256, planned_cluster_ids. Evidence file
fields: fixture_signature_sha256, evidence. The hashes verify bytes and
agreement, not chronology or the physical fixture.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import re

if __package__:
    from .audit_paired_current_dwell import number, unique_fields
else:
    from audit_paired_current_dwell import number, unique_fields

PLAN = {"alpha", "hard_budget_v", "fixture_signature_sha256", "planned_cluster_ids"}
EVIDENCE = {"fixture_signature_sha256", "evidence"}
DIGEST = re.compile(r"[a-f0-9]{64}\Z")
ID = re.compile(r"[A-Za-z0-9_.:-]{1,80}\Z")
MAX_ROWS = 10000
MAX_BYTES = 2000000


def _id(value):
    if type(value) is not str or ID.fullmatch(value) is None:
        raise ValueError("expected an explicit physical cluster ID")
    return value


def audit(payload):
    """Verify complete roster and return a conditional sham threshold decision."""
    if type(payload) is not dict or payload.keys() != PLAN | EVIDENCE:
        raise ValueError("unexpected sham design/evidence fields")
    fixture = payload["fixture_signature_sha256"]
    if type(fixture) is not str or DIGEST.fullmatch(fixture) is None:
        raise ValueError("expected declared fixture signature SHA-256")
    alpha, hard_budget = (number(payload[key]) for key in ("alpha", "hard_budget_v"))
    if not 0 < alpha < 1 or hard_budget < 0:
        raise ValueError("require 0 < alpha < 1 and nonnegative engineering budget")
    raw_roster = payload["planned_cluster_ids"]
    if type(raw_roster) is not list or not 1 <= len(raw_roster) <= MAX_ROWS:
        raise ValueError("expected a nonempty bounded sham cluster roster")
    roster = set(map(_id, raw_roster))
    if len(roster) != len(raw_roster):
        raise ValueError("duplicate planned physical cluster")

    rows = payload["evidence"]
    if type(rows) is not list or len(rows) != len(roster):
        raise ValueError("one explicit status row is required for every planned cluster")
    seen = set()
    finite = []
    counts = dict.fromkeys(("QUALIFIED", "UNQUALIFIED", "MISSING"), 0)
    for row in rows:
        if type(row) is not dict or row.keys() != {"cluster_id", "status", "upper_residual_v"}:
            raise ValueError("invalid sham row fields")
        cluster, status = _id(row["cluster_id"]), row["status"]
        if cluster not in roster or cluster in seen:
            raise ValueError("unplanned or repeated evidence cluster")
        if type(status) is not str or status not in counts:
            raise ValueError("unknown evidence status")
        upper = row["upper_residual_v"]
        if status == "QUALIFIED":
            upper = number(upper)
            if upper < 0:
                raise ValueError("absolute residual upper bound cannot be negative")
            finite.append((upper, cluster))
        elif upper is not None:
            raise ValueError("missing/unqualified evidence must not provide a finite upper bound")
        counts[status] += 1
        seen.add(cluster)

    n = len(roster)
    rank = (n + 1) * (1 - alpha)
    k = -(-rank.numerator // rank.denominator)
    candidate = binding_cluster = None
    if k > n:
        reason = "INSUFFICIENT_PLANNED_CLUSTERS_FOR_FINITE_RANK"
    elif k > len(finite):
        reason = "UNKNOWN_EVIDENCE_AT_REQUIRED_RANK"
    else:
        candidate, binding_cluster = sorted(finite)[k - 1]
        reason = "WITHIN_HARD_BUDGET" if candidate <= hard_budget else "ABOVE_HARD_BUDGET"
    released = reason == "WITHIN_HARD_BUDGET"
    return {
        "status": "PASS" if released else "HOLD",
        "reason": reason,
        "scope": "MARGINAL_ONE_FUTURE_EXCHANGEABLE_CLUSTER_NOT_CONDITIONAL_ON_RELEASE",
        "fixture_signature_sha256": fixture,
        "alpha": str(alpha),
        "hard_budget_v": str(hard_budget),
        "n_clusters": n,
        "rank": k,
        "cluster_counts": counts,
        "rank_cluster_id": binding_cluster,
        "candidate_threshold_v": None if candidate is None else str(candidate),
        "threshold_v": str(candidate) if released else None,
    }


def _load(path, digest, fields):
    with path.open("rb") as f:
        raw = f.read(MAX_BYTES + 1)
    if not 0 < len(raw) <= MAX_BYTES or sha256(raw).hexdigest() != digest:
        raise ValueError("empty/oversized receipt or external SHA-256 mismatch")
    doc = json.loads(raw.decode("utf-8"), object_pairs_hook=unique_fields)
    if type(doc) is not dict or doc.keys() != fields:
        raise ValueError("unexpected receipt fields")
    return doc


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("plan", type=Path)
    p.add_argument("receipt", type=Path)
    p.add_argument("--expected-plan-sha256", required=True)
    p.add_argument("--expected-receipt-sha256", required=True)
    args = p.parse_args(argv)
    try:
        plan = _load(args.plan, args.expected_plan_sha256, PLAN)
        receipt = _load(args.receipt, args.expected_receipt_sha256, EVIDENCE)
        if plan["fixture_signature_sha256"] != receipt["fixture_signature_sha256"]:
            raise ValueError("plan and evidence fixture signatures differ")
        out = audit({**plan, **receipt})
        out["plan_sha256"] = args.expected_plan_sha256
        out["receipt_sha256"] = args.expected_receipt_sha256
    except (ValueError, OSError, RecursionError) as exc:
        out = {"status": "HOLD", "reason": str(exc), "threshold_v": None}
    print(json.dumps(out, sort_keys=True))
    return 0 if out["status"] == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
