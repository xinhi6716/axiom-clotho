#!/usr/bin/env python3
"""Counterfactual minimum training-only quarantine across pinned worlds.

Deleting a training trace cannot change evidence membership among surviving
traces or modify other splits. A training endpoint with a route to held
containing no other training trace must be removed: its route is unaffected
by deleting any other training vertices. Conversely any surviving exposure
route has a last training vertex, which would have been mandatory. Hence
the union of those mandatory endpoints across worlds is the unique smallest
quarantine. This neither mutates splits nor voids evidence of exposure.
"""
import argparse
from collections import deque
import csv
import json
from pathlib import Path

if __package__:
    from .audit_trace_provenance_scenarios import fused, load_scenarios
else:
    from audit_trace_provenance_scenarios import fused, load_scenarios


def _boundary(training, held, groups):
    """Held-rooted BFS that records, but never expands, training vertices."""
    by_trace = {}
    normalized = {}
    for key, members in sorted(groups.items()):
        members = sorted(set(members))
        if len(members) < 2:
            continue
        normalized[key] = members
        for t in members:
            if t not in training:
                by_trace.setdefault(t, []).append(key)
    found = {t: (0, None, None) for t in sorted(held)}
    queue = deque(found)
    expanded = set()
    while queue:
        t = queue.popleft()
        for key in by_trace.get(t, ()):
            if key in expanded:
                continue
            expanded.add(key)
            for u in normalized[key]:
                if u in found:
                    continue
                found[u] = (found[t][0] + 1, t, key)
                if u not in training:
                    queue.append(u)
    return found


def quarantine(training, held, scenarios):
    training, held = set(training), set(held)
    if not scenarios or not training or not held or training & held:
        raise ValueError("require worlds and disjoint nonempty training and held traces")
    by_training = {t: [] for t in sorted(training)}
    forests = {}
    for sid, groups in sorted(scenarios.items()):
        found = _boundary(training, held, groups)
        included = set()
        for t in sorted(training & found.keys()):
            by_training[t].append(sid)
            cur = t
            while cur is not None and cur not in included:
                included.add(cur)
                cur = found[cur][1]
        forests[sid] = [
            {"trace_id":t, "distance_to_held":found[t][0],
             "next_trace_id":found[t][1],
             "evidence":None if found[t][2] is None else
             {"kind":found[t][2][0],"key_parts":list(found[t][2][1:])}}
            for t in sorted(included)]
    return by_training, forests


def audit(split_raw, split_pin, scenario_raw, scenario_pin, training_split, held_split):
    _, training, held, scenarios, pins = load_scenarios(
        split_raw, split_pin, scenario_raw, scenario_pin, training_split, held_split)
    mandatory, forests = quarantine(training, held, scenarios)
    remove = [t for t in mandatory if mandatory[t]]
    return {
        "scope":"FIXED_TRAINING_ONLY_COUNTERFACTUAL_NOT_PROOF_OF_PHYSICAL_IDENTITY_OR_HISTORIC_ACCESS",
        "split_manifest_sha256":split_pin, "scenario_policy_sha256":scenario_pin,
        "scenario_manifest_sha256":pins, "training_split":training_split, "held_split":held_split,
        "original_any_coherent_scenario_reaches_held":bool(remove),
        "mandatory_training_trace_ids":remove,
        "kept_training_trace_ids":[t for t in mandatory if not mandatory[t]],
        "mandatory_witness_scenarios":{t:mandatory[t] for t in remove},
        "world_witness_forests":forests,
    }


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("splits", "scenarios"):
        p.add_argument("--"+name,type=Path,required=True)
        p.add_argument("--"+name+"-sha256",required=True)
    p.add_argument("--training-split",required=True)
    p.add_argument("--held-split",required=True)
    a = p.parse_args(argv)
    try:
        result = audit(fused.read_bounded(a.splits),a.splits_sha256,
                       fused.read_bounded(a.scenarios),a.scenarios_sha256,
                       a.training_split,a.held_split)
    except (OSError,ValueError,csv.Error,RecursionError) as exc:
        p.exit(2,f"training-only provenance quarantine unavailable: {exc}\n")
    print(json.dumps(result,sort_keys=True))
    return int(result["original_any_coherent_scenario_reaches_held"])


if __name__ == "__main__":
    raise SystemExit(main())
