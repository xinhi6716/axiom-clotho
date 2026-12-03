#!/usr/bin/env python3
"""Condition complete pinned provenance worlds on confirmed labeled edge facts.

An observation pins a trace pair within one named evidence group, not a
physical device identity. Definite conclusions hold only over declared worlds
remaining after conditioning, and do not prove historic data use or its absence.
"""
import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path

if __package__:
    from .audit_trace_provenance_scenarios import _unique, fused, load_scenarios
else:
    from audit_trace_provenance_scenarios import _unique, fused, load_scenarios


MAX_FACTS = 256
MAX_FACT_BYTES = 256 * 1024
KINDS = {"digest": 1, "device": 2, "root": 1}


def _facts(data, scored):
    if not isinstance(data, list) or len(data) > MAX_FACTS:
        raise ValueError("observations must be a JSON array of up to 256 signed edge facts")
    scored = set(scored)
    out, seen = [], set()
    for item in data:
        if not isinstance(item, dict) or item.keys() != {"trace_pair", "evidence", "present"}:
            raise ValueError("each observation needs trace_pair, evidence and boolean present")
        pair, key, present = item["trace_pair"], item["evidence"], item["present"]
        if (not isinstance(pair, list) or len(pair) != 2
                or not all(isinstance(t, str) and t in scored for t in pair)
                or pair[0] == pair[1]):
            raise ValueError("trace_pair must contain two different traces from the pinned roster")
        if (not isinstance(key, list) or not key or not all(isinstance(k, str) and k for k in key)
                or KINDS.get(key[0]) != len(key) - 1 or type(present) is not bool):
            raise ValueError("invalid evidence group key or signed edge fact")
        edge = (*sorted(pair), tuple(key))
        if edge in seen:
            raise ValueError("duplicate or contradictory observations for one labeled edge")
        seen.add(edge)
        out.append((*edge, present))
    return out


def _certificates(excludes):
    """Best sorted fact indices for each union of excluded worlds."""
    states = {0: ()}
    used_exclusions = set()
    for i, mask in enumerate(excludes):
        if not mask or mask in used_exclusions:
            continue  # An identical earlier fact wins the deterministic tiebreak.
        used_exclusions.add(mask)
        for covered, chosen in tuple(states.items()):
            merged = covered | mask
            if merged == covered:
                continue
            proposal = (*chosen, i)
            old = states.get(merged)
            if old is None or (len(proposal), proposal) < (len(old), old):
                states[merged] = proposal
    return states


def condition_worlds(scored, training, held, scenarios, data):
    worlds = sorted(scenarios)
    if not worlds or len(worlds) > 12:
        raise ValueError("require 1 to 12 declared worlds")
    facts = _facts(data, scored)
    masks = [0 for _ in facts]
    hits = {t: 0 for t in held}
    for i, sid in enumerate(worlds):
        bit = 1 << i
        groups = {key: set(members) for key, members in scenarios[sid].items()}
        for j, (a, b, key, expected) in enumerate(facts):
            members = groups.get(key, ())
            if (a in members and b in members) != expected:
                masks[j] |= bit
        adjacency = {t: [] for t in scored}
        groups = {key: sorted(members) for key, members in sorted(groups.items()) if len(members) >= 2}
        for key, members in groups.items():
            for t in members:
                adjacency[t].append(key)
        reached = fused._routes(groups, adjacency, sorted(training))
        for t in hits.keys() & reached.keys():
            hits[t] |= bit

    excluded = 0
    for mask in masks:
        excluded |= mask
    full = (1 << len(worlds)) - 1
    remaining = full ^ excluded
    if not remaining:
        raise ValueError("confirmed observations contradict every declared world")

    def names(mask):
        return [sid for i, sid in enumerate(worlds) if mask & (1 << i)]

    states = _certificates(masks)
    cache = {}
    rows = []
    for t, polluted in sorted(hits.items()):
        hits_remaining = polluted & remaining
        if not hits_remaining:
            label, target = "DEFINITELY_CLEAN_IN_RETAINED_WORLDS", polluted
        elif hits_remaining == remaining:
            label, target = "DEFINITELY_POLLUTED_IN_RETAINED_WORLDS", full ^ polluted
        else:
            label, target = "UNRESOLVED_MIXED_IN_RETAINED_WORLDS", None
        if target is not None and target not in cache:
            cache[target] = min((chosen for mask, chosen in states.items() if mask & target == target),
                                key=lambda chosen: (len(chosen), chosen))
        rows.append({
            "trace_id": t, "classification": label,
            "clean_witness_worlds": names(remaining ^ hits_remaining),
            "polluted_witness_worlds": names(hits_remaining),
            "minimum_certificate_observation_indices": None if target is None else list(cache[target]),
        })
    return {
        "retained_worlds": names(remaining),
        "excluded_worlds": names(excluded),
        "observation_excluded_worlds": [names(mask) for mask in masks],
        "held_traces": rows,
        "any_retained_world_reaches_held": any(mask & remaining for mask in hits.values()),
    }


def audit(split_raw, split_pin, scenario_raw, scenario_pin, obs_raw, obs_pin, training_split, held_split):
    scored, training, held, scenarios, pins = load_scenarios(
        split_raw, split_pin, scenario_raw, scenario_pin, training_split, held_split)
    if (type(obs_raw) is not bytes or len(obs_raw) > MAX_FACT_BYTES
            or sha256(obs_raw).hexdigest() != obs_pin):
        raise ValueError("observations size or SHA-256 mismatch")
    data = json.loads(obs_raw.decode("utf-8"), object_pairs_hook=_unique)
    return {
        "scope": "CONDITIONED_DECLARED_WORLDS_NOT_PHYSICAL_IDENTITY_OR_HISTORIC_ACCESS",
        "split_manifest_sha256": split_pin, "scenario_policy_sha256": scenario_pin,
        "scenario_manifest_sha256": pins, "observations_sha256": obs_pin,
        "training_split": training_split, "held_split": held_split,
        **condition_worlds(scored, training, held, scenarios, data),
    }


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("splits", "scenarios", "observations"):
        p.add_argument("--" + name, type=Path, required=True)
        p.add_argument("--" + name + "-sha256", required=True)
    p.add_argument("--training-split", required=True)
    p.add_argument("--held-split", required=True)
    a = p.parse_args(argv)
    try:
        result = audit(fused.read_bounded(a.splits), a.splits_sha256,
                       fused.read_bounded(a.scenarios), a.scenarios_sha256,
                       fused.read_bounded(a.observations), a.observations_sha256,
                       a.training_split, a.held_split)
    except (OSError, ValueError, csv.Error, RecursionError) as exc:
        p.exit(2, f"conditioned provenance audit unavailable: {exc}\n")
    print(json.dumps(result, sort_keys=True))
    return int(result["any_retained_world_reaches_held"])


if __name__ == "__main__":
    raise SystemExit(main())
