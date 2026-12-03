#!/usr/bin/env python3
"""Distinguish reachability in every audited world from a common labeled route.

Same trace-pair, evidence kind and evidence key must be declared in every
world for an edge on the common route. This is not physical identity, proof
of exposure, or a statement about omitted worlds.
"""
import argparse
import csv
import json
from pathlib import Path

if __package__:
    from .audit_trace_provenance_scenarios import fused, load_scenarios
else:
    from audit_trace_provenance_scenarios import fused, load_scenarios


def _world_routes(scored, held, groups):
    by_trace = {t: [] for t in scored}
    groups = {key: sorted(members) for key, members in sorted(groups.items()) if len(members) > 1}
    for key, members in groups.items():
        for t in members:
            by_trace[t].append(key)
    return fused._routes(groups, by_trace, sorted(held))


def edge_consensus(scored, training, held, scenarios):
    """Intersect labeled cliques without materializing all their pair edges."""
    worlds = sorted(scenarios)
    if not worlds:
        raise ValueError("at least one coherent scenario is required")
    common = {key: set(members) for key, members in scenarios[worlds[0]].items()}
    distances = {}
    for sid in worlds:
        groups = scenarios[sid]
        distances[sid] = _world_routes(scored, held, groups)
        for key in tuple(common):
            common[key].intersection_update(groups.get(key, ()))
            if len(common[key]) < 2:
                del common[key]
    common_routes = _world_routes(scored, held, common)
    rows, forest_nodes = [], set()
    for t in sorted(training):
        hits = {sid: distances[sid][t][0] if t in distances[sid] else None for sid in worlds}
        individual_count = sum(d is not None for d in hits.values())
        if t in common_routes:
            label = "COMMON_LABELED_ROUTE"
            d_common = common_routes[t][0]
            cur = t
            while cur is not None and cur not in forest_nodes:
                forest_nodes.add(cur)
                cur = common_routes[cur][1]
        else:
            d_common = None
            label = ("ALL_WORLDS_REACH_NO_COMMON_LABELED_ROUTE"
                     if individual_count == len(worlds) else
                     "SOME_WORLDS_REACH" if individual_count else "NO_WORLD_REACHES")
        rows.append({"trace_id": t, "classification": label,
                     "scenario_shortest_distances": hits, "common_shortest_distance": d_common})
    forest = []
    for t in sorted(forest_nodes):
        d, successor, key = common_routes[t]
        forest.append({"trace_id": t, "distance_to_held": d, "next_trace_id": successor,
                       "evidence": None if key is None else
                       {"kind": key[0], "key_parts": list(key[1:])}})
    return rows, forest


def audit(split_raw, split_pin, scenario_raw, scenario_pin, training_split, held_split):
    scored, training, held, scenarios, pins = load_scenarios(
        split_raw, split_pin, scenario_raw, scenario_pin, training_split, held_split)
    rows, forest = edge_consensus(scored, training, held, scenarios)
    return {
        "scope": "ALL_DECLARED_WORLDS_COMMON_LABELED_ROUTE_NOT_PHYSICAL_IDENTITY_OR_EXPOSURE",
        "split_manifest_sha256": split_pin, "scenario_policy_sha256": scenario_pin,
        "scenario_manifest_sha256": pins, "training_split": training_split, "held_split": held_split,
        "training_traces": rows, "common_witness_forest": forest,
        "any_coherent_scenario_reaches_held": any(
            any(d is not None for d in r["scenario_shortest_distances"].values()) for r in rows),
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
        p.exit(2, f"common provenance path audit unavailable: {exc}\n")
    print(json.dumps(result, sort_keys=True))
    return int(result["any_coherent_scenario_reaches_held"])


if __name__ == "__main__":
    raise SystemExit(main())
