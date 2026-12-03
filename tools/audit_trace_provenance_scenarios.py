#!/usr/bin/env python3
"""Audit coherent alternative trace provenance without pooling incompatible edges.

Each alternative pins three complete evidence manifests against one immutable
split roster. Union-only paths mix declarations, and are not coherent evidence.
Neither reachability nor its absence proves actual access or physical identity.
"""
import argparse
from collections import defaultdict
import csv
from hashlib import sha256
import json
from pathlib import Path
import re

if __package__:
    from . import audit_trace_fused_exposure as fused
else:
    import audit_trace_fused_exposure as fused

LAYERS = ("ancestry", "digests", "devices")
MAX_SCENARIOS = 12
MAX_MEMBERSHIPS = 30_000
MAX_BYTES = 4 * 1024 * 1024
SCENARIO_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,47}")


def _unique(items):
    out = {}
    for key, value in items:
        if key in out:
            raise ValueError("duplicate JSON field")
        out[key] = value
    return out


def scenario_reachability(scored, training, held, scenarios):
    """Reachability in each hypergraph and in the union of complete edges."""
    scored, training, held = sorted(scored), sorted(training), sorted(held)
    by_scenario, union_groups = {}, {}
    union_by_trace = {t: [] for t in scored}
    for name, groups in sorted(scenarios.items()):
        by_trace = {t: [] for t in scored}
        for group, members in sorted(groups.items()):
            if len(members) < 2:
                continue
            # Namespacing by scenario prevents fabricating a clique from
            # memberships in two different declarations with the same key.
            alternative = (name, *group)
            union_groups[alternative] = sorted(members)
            for trace in members:
                by_trace[trace].append(group)
                union_by_trace[trace].append(alternative)
        result = fused._routes(groups, by_trace, held)
        by_scenario[name] = [t for t in training if t in result]
    reached = {key: set(value) for key, value in by_scenario.items()}
    union_routes = fused._routes(union_groups, union_by_trace, held)
    result, witnesses = [], set()
    for trace in training:
        keys = [name for name, hits in reached.items() if trace in hits]
        union = trace in union_routes
        if len(keys) == len(scenarios):
            label = "EVERY_COHERENT_SCENARIO"
        elif keys:
            label = "SOME_COHERENT_SCENARIOS"
        elif union:
            label = "MIXED_EDGE_UNION_ONLY"
            node = trace
            while node is not None and node not in witnesses:
                witnesses.add(node)
                node = union_routes[node][1]
        else:
            label = "NOT_REACHED_IN_DECLARATIONS"
        result.append({"trace_id": trace, "reached_scenarios": keys,
                       "reached_in_edge_union": union, "classification": label})
    forest = []
    for node in sorted(witnesses):
        distance, successor, edge = union_routes[node]
        forest.append({"trace_id": node, "distance_to_held": distance,
                       "next_trace_id": successor, "evidence": None if edge is None else
                       {"scenario_id": edge[0], "kind": edge[1], "key_parts": list(edge[2:])}})
    return by_scenario, result, forest


def load_scenarios(split_raw, split_pin, scenario_raw, scenario_pin, training_split, held_split):
    """Validate all declarations once, then expose the pinned hypergraphs."""
    anc, prov = fused.ancestry, fused.provenance
    if (type(scenario_raw) is not bytes or len(scenario_raw) > MAX_BYTES
            or sha256(scenario_raw).hexdigest() != scenario_pin):
        raise ValueError("scenario policy size or SHA-256 mismatch")
    raw = json.loads(scenario_raw.decode("utf-8"), object_pairs_hook=_unique)
    if not isinstance(raw, dict) or not 1 <= len(raw) <= MAX_SCENARIOS:
        raise ValueError("declare 1 to 12 complete coherent scenarios")
    fixed = anc._rows(split_raw, split_pin, anc.SPLIT_HEADER, anc.NODE_CAP)
    roster = {tuple(row) for row in fixed}
    scored = sorted(t for _, t in roster)
    training = [t for s, t in roster if s == training_split]
    held = [t for s, t in roster if s == held_split]
    if training_split == held_split or not training or not held:
        raise ValueError("select distinct declared training and held splits")
    scenarios, manifest_pins = {}, {}
    count = 0
    for sid, item in sorted(raw.items()):
        if not SCENARIO_ID.fullmatch(sid) or not isinstance(item, dict) or item.keys() != set(LAYERS):
            raise ValueError("invalid scenario identifier or manifest layers")
        manifests, pins = {}, {}
        for layer, manifest in item.items():
            if (not isinstance(manifest, dict) or manifest.keys() != {"csv", "sha256"}
                    or not isinstance(manifest["csv"], str) or not isinstance(manifest["sha256"], str)):
                raise ValueError("each manifest needs csv text and SHA-256")
            manifests[layer], pins[layer] = manifest["csv"].encode("utf-8"), manifest["sha256"]
        graph, digest, device = (manifests[x] for x in LAYERS)
        gp, dp, vp = (pins[x] for x in LAYERS)
        anc.audit(split_raw, split_pin, graph, gp)
        prov.audit(digest, dp, device, vp)
        digest_at = {(s, t): d for s, t, d in prov._validated_rows(digest)}
        device_at = {(s, t): (ns, d) for s, t, ns, d in prov._validated_rows(device)}
        if roster != digest_at.keys() or roster != device_at.keys():
            raise ValueError("scenario manifests must exactly match the fixed scored roster")
        groups = defaultdict(list)

        def add(trace, key):
            nonlocal count
            count += 1
            if count > MAX_MEMBERSHIPS:
                raise ValueError("all scenarios exceed exact membership budget")
            groups[key].append(trace)

        for s, t in sorted(roster):
            add(t, ("digest", digest_at[s, t]))
            add(t, ("device", *device_at[s, t]))
        for t, key in fused._root_groups(graph, gp, scored):
            add(t, key)
        manifest_pins[sid] = pins
        scenarios[sid] = groups
    return scored, training, held, scenarios, manifest_pins


def audit(split_raw, split_pin, scenario_raw, scenario_pin, training_split, held_split):
    scored, training, held, scenarios, manifest_pins = load_scenarios(
        split_raw, split_pin, scenario_raw, scenario_pin, training_split, held_split)
    by_scenario, traces, forest = scenario_reachability(scored, training, held, scenarios)
    return {
        "scope": "ALTERNATIVE_DECLARED_PROVENANCE_NOT_PHYSICAL_IDENTITY_OR_ACCESS_HISTORY",
        "split_manifest_sha256": split_pin,
        "scenario_policy_sha256": scenario_pin,
        "scenario_manifest_sha256": manifest_pins,
        "training_split": training_split, "held_split": held_split,
        "training_reached_by_coherent_scenario": by_scenario,
        "training_traces": traces,
        "mixed_edge_union_only_witness_forest": forest,
        "any_coherent_scenario_reaches_held": any(by_scenario.values()),
    }


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("splits", "scenarios"):
        p.add_argument("--" + name, type=Path, required=True)
        p.add_argument("--" + name + "-sha256", required=True)
    p.add_argument("--training-split", required=True)
    p.add_argument("--held-split", required=True)
    a = p.parse_args(argv)
    try:
        result = audit(fused.read_bounded(a.splits), a.splits_sha256,
                       fused.read_bounded(a.scenarios), a.scenarios_sha256,
                       a.training_split, a.held_split)
    except (OSError, ValueError, csv.Error, RecursionError) as exc:
        p.exit(2, f"provenance scenario audit unavailable: {exc}\n")
    print(json.dumps(result, sort_keys=True))
    return int(result["any_coherent_scenario_reaches_held"])


if __name__ == "__main__":
    raise SystemExit(main())
