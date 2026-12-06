#!/usr/bin/env python3
"""Find trace roots shared by splits from two externally pinned v1 manifests.

Split CSV: split,trace_id (each scored trace has exactly one split).
Ancestry CSV: trace_id,parent_trace_id (empty parent explicitly declares a
root, otherwise each row declares one edge; no implied roots). Trace IDs
are logical keys, never opened. A clean result cannot verify provenance,
raw-byte identity, independent devices, or omitted edges.

Optional independently pinned root_trace_id,origin_split CSV declares
exactly one owning split for each root, including unscored roots. Every
scored descendant must be in that root's split. This strict partition
contract is not for intentionally shared references or proof that root
origin labels are physically correct.

Optional independently pinned root_trace_id,root_sha256 CSV covers all
declared roots. Distinct logical roots whose declared content digests
agree may still leak via different scored descendants. This compares
declared content identities only; it does not open root data or detect
different renditions of the same measurement.

For strict held-device evaluation, an optional independently pinned CSV
root_trace_id,device_id,device_split covers every declared root. Different
acquisitions from the same device may have different bytes and root IDs:
every root's device must have one owning split, and every scored descendant
must be in that split. Device IDs must be globally unambiguous within the
study; this checks the supplied registry, not physical device identity.

With that registry, an optional independently pinned split,device_id CSV
requires exact coverage of the planned scored-device cohort in each
split. Dormant roots do not count as scored coverage, repeated traces from
one device count once, and unexpected devices are not silently admitted.
This checks device membership, not counts, physical identity, or whether
all planned observations for an included device were scored.

A stronger optional trace_id,device_id manifest fixes the attribution of
every scored trace to exactly one device. All declared raw roots of each
scored trace must resolve to its planned device; roots of other devices
(including the same split), unresolved roots, and substitution of a
different target all prevent acceptance. This scope is for per-device
scoring, not intentionally multi-device aggregate traces.

An optional independently pinned trace_id,root_trace_id manifest requires
exact raw-root membership per scored trace, including multiple planned
roots where appropriate. A same-device acquisition is not interchangeable
with a different root. This compares transitive root reachability, not
intermediate transformation versions, raw content, or physical identity.

Optional independently pinned scored_trace_id,forbidden_ancestor_trace_id
pairs forbid a declared intermediate dependency even when available raw
roots are identical (for example an eval-informed refinement of a
training artifact). A missing endpoint does not demonstrate exclusion.
The audit follows declared edges; it cannot determine how a transform
really used its inputs or attest that any dependency was recorded.

Optional independently pinned scored_trace_id,required_ancestor_trace_id
pairs require reachability of named non-root intermediates. For example, a
trace cannot bypass its declared calibration version and reach the same raw
inputs through a shortcut. This is a minimum declared dependency contract,
not exact intermediate membership, a requirement that all paths traverse
the intermediate, or verification of artifact bytes or transform behavior.

An optional independently pinned scored_trace_id,mandatory_ancestor_trace_id,
root_trace_id policy identifies a specific raw root whose every declared
path from the scored trace must pass through the named intermediate.
This is nonvacuous: the root must actually feed the score. Other roots
may reach the scored trace through other routes. This cannot establish
undeclared physical input use, graph completeness, or artifact bytes.
"""
import argparse
from collections import Counter, defaultdict, deque
import csv
import hashlib
import io
import json
from pathlib import Path

if __package__:
    from .audit_trace_split_digests import HEX, MAX_BYTES, SPLIT, read_bounded, valid_key
else:
    from audit_trace_split_digests import HEX, MAX_BYTES, SPLIT, read_bounded, valid_key


SPLIT_HEADER = ["split", "trace_id"]
GRAPH_HEADER = ["trace_id", "parent_trace_id"]
ORIGIN_HEADER = ["root_trace_id", "origin_split"]
DIGEST_HEADER = ["root_trace_id", "root_sha256"]
DEVICE_HEADER = ["root_trace_id", "device_id", "device_split"]
SCORED_DEVICE_HEADER = ["split", "device_id"]
SCORED_TRACE_DEVICE_HEADER = ["trace_id", "device_id"]
SCORED_TRACE_ROOT_HEADER = ["trace_id", "root_trace_id"]
FORBIDDEN_HEADER = ["scored_trace_id", "forbidden_ancestor_trace_id"]
REQUIRED_HEADER = ["scored_trace_id", "required_ancestor_trace_id"]
ROUTE_HEADER = ["scored_trace_id", "mandatory_ancestor_trace_id", "root_trace_id"]
NODE_CAP = 2048
EDGE_ROW_CAP = 8192
SPLIT_CAP = 32


def _rows(raw, pin, header, cap):
    if not isinstance(raw, bytes) or len(raw) > MAX_BYTES:
        raise ValueError("expected bounded manifest bytes")
    if not isinstance(pin, str) or not HEX.fullmatch(pin):
        raise ValueError("external manifest pin must be lowercase SHA-256")
    if hashlib.sha256(raw).hexdigest() != pin:
        raise ValueError("manifest SHA-256 does not match external pin")
    rows = csv.reader(io.StringIO(raw.decode("utf-8-sig"), newline=""), strict=True)
    if next(rows, None) != header:
        raise ValueError("expected header: " + ",".join(header))
    for i, row in enumerate(rows):
        if i >= cap or len(row) != len(header):
            raise ValueError("invalid manifest row width or cap exceeded")
        yield row


def _check_root_origins(roots, witnesses, raw, pin):
    origins = {}
    for root, split in _rows(raw, pin, ORIGIN_HEADER, NODE_CAP):
        if not valid_key(root) or not SPLIT.fullmatch(split) or root in origins:
            raise ValueError("invalid root/split origin or repeated root assignment")
        origins[root] = split
    declared = set(roots)
    missing = sorted(declared - origins.keys())
    unexpected = sorted(origins.keys() - declared)
    violations = []
    for i, roles in sorted(witnesses.items()):
        root = roots[i]
        if root not in origins:
            continue
        observed = {split: trace for split, trace in sorted(roles.items()) if split != origins[root]}
        if observed:
            violations.append({"root_trace_id": root, "origin_split": origins[root],
                               "out_of_origin_witness_by_split": observed})
    return {"root_origin_manifest_sha256": pin, "root_origins_complete": not (missing or unexpected),
            "root_origin_missing_roots": missing, "root_origin_unexpected_roots": unexpected,
            "root_origin_violations": violations,
            "declared_root_origin_partition_holds": not (missing or unexpected or violations)}


def _check_root_digests(roots, witnesses, raw, pin):
    digests = {}
    for root, digest in _rows(raw, pin, DIGEST_HEADER, NODE_CAP):
        if not valid_key(root) or not HEX.fullmatch(digest) or root in digests:
            raise ValueError("invalid root/digest or repeated root digest declaration")
        digests[root] = digest
    missing = sorted(set(roots) - digests.keys())
    unexpected = sorted(digests.keys() - set(roots))
    groups = defaultdict(dict)
    for i, roles in sorted(witnesses.items()):
        root = roots[i]
        if root in digests:
            groups[digests[root]][root] = dict(sorted(roles.items()))
    aliases = [
        {"root_sha256": digest, "witness_trace_by_root_and_split": members}
        for digest, members in sorted(groups.items())
        if len(members) > 1 and len({role for roles in members.values() for role in roles}) > 1
    ]
    return {"root_digest_manifest_sha256": pin, "root_digests_complete": not (missing or unexpected),
            "root_digest_missing_roots": missing, "root_digest_unexpected_roots": unexpected,
            "cross_split_root_digest_aliases": aliases,
            "declared_root_digest_partition_holds": not (missing or unexpected or aliases)}


def _check_root_devices(roots, witnesses, raw, pin):
    registry = {}
    assignments = defaultdict(set)
    for root, device, split in _rows(raw, pin, DEVICE_HEADER, NODE_CAP):
        if (not valid_key(root) or not valid_key(device) or not SPLIT.fullmatch(split)
                or root in registry):
            raise ValueError("invalid root/device/split or repeated root device declaration")
        registry[root] = device, split
        assignments[device].add(split)
    missing = sorted(set(roots) - registry.keys())
    unexpected = sorted(registry.keys() - set(roots))
    conflicts = [{"device_id": device, "declared_splits": sorted(splits)}
                 for device, splits in sorted(assignments.items()) if len(splits) > 1]
    violations = []
    for i, roles in sorted(witnesses.items()):
        root = roots[i]
        if root in registry:
            device, owner = registry[root]
            outside = {split: trace for split, trace in sorted(roles.items()) if split != owner}
            if outside:
                violations.append({"root_trace_id": root, "device_id": device, "device_split": owner,
                                   "out_of_device_split_witness_by_split": outside})
    return registry, {"root_device_manifest_sha256": pin,
            "root_devices_complete": not (missing or unexpected),
            "root_device_missing_roots": missing, "root_device_unexpected_roots": unexpected,
            "root_device_assignment_conflicts": conflicts,
            "root_device_partition_violations": violations,
            "declared_root_device_partition_holds": not (missing or unexpected or conflicts or violations)}


def _check_scored_device_roster(roots, witnesses, registry, raw, pin):
    planned = {}
    for split, device in _rows(raw, pin, SCORED_DEVICE_HEADER, NODE_CAP):
        if not SPLIT.fullmatch(split) or not valid_key(device) or device in planned:
            raise ValueError("invalid planned split/device or repeated planned device")
        planned[device] = split
    if not 2 <= len(set(planned.values())) <= SPLIT_CAP:
        raise ValueError("require two to 32 nonempty planned scored-device splits")

    observed = defaultdict(dict)
    unresolved = []
    for i, roles in witnesses.items():
        if roots[i] not in registry:
            unresolved.append(roots[i])
            continue
        device, _ = registry[roots[i]]
        for split, trace in roles.items():
            observed[split][device] = min(observed[split].get(device, trace), trace)
    expected = defaultdict(set)
    for device, split in planned.items():
        expected[split].add(device)
    missing, unexpected = {}, {}
    for split in sorted(expected.keys() | observed.keys()):
        got = observed.get(split, {})
        want = expected.get(split, set())
        absent = sorted(want - got.keys())
        extra = {device: got[device] for device in sorted(got.keys() - want)}
        if absent:
            missing[split] = absent
        if extra:
            unexpected[split] = extra
    return {"scored_device_roster_sha256": pin,
            "observed_scored_devices_by_split": {k: len(v) for k, v in sorted(observed.items())},
            "scored_device_roster_missing_by_split": missing,
            "scored_device_roster_unexpected_witness_by_split": unexpected,
            "scored_device_roster_unresolved_roots": sorted(unresolved),
            "declared_scored_device_roster_matches": not (missing or unexpected or unresolved)}


def _check_scored_trace_devices(roots, support, roster, registry, raw, pin):
    planned = {}
    for trace, device in _rows(raw, pin, SCORED_TRACE_DEVICE_HEADER, NODE_CAP):
        if not valid_key(trace) or not valid_key(device) or trace in planned:
            raise ValueError("invalid scored trace/target device or repeated trace")
        planned[trace] = device
    missing = sorted(roster.keys() - planned.keys())
    unexpected = sorted(planned.keys() - roster.keys())
    device_masks = defaultdict(int)
    resolved_mask = 0
    for i, root in enumerate(roots):
        if root in registry:
            bit = 1 << i
            device_masks[registry[root][0]] |= bit
            resolved_mask |= bit

    def first_root(mask):
        return None if not mask else roots[(mask & -mask).bit_length() - 1]

    violations = []
    for trace in sorted(planned.keys() & roster.keys()):
        target = planned[trace]
        bits = support[trace]
        other = first_root(bits & resolved_mask & ~device_masks.get(target, 0))
        unresolved = first_root(bits & ~resolved_mask)
        if other is not None or unresolved is not None:
            violations.append({"trace_id": trace, "split": roster[trace], "target_device": target,
                               "foreign_root_witness": other,
                               "foreign_device": None if other is None else registry[other][0],
                               "unresolved_root_witness": unresolved})
    return {"scored_trace_device_manifest_sha256": pin,
            "scored_trace_device_missing_traces": missing,
            "scored_trace_device_unexpected_traces": unexpected,
            "scored_trace_device_violations": violations,
            "declared_scored_trace_device_attribution_holds": not (missing or unexpected or violations)}


def _check_scored_trace_roots(roots, support, roster, raw, pin):
    planned = defaultdict(set)
    for trace, root in _rows(raw, pin, SCORED_TRACE_ROOT_HEADER, EDGE_ROW_CAP):
        if not valid_key(trace) or not valid_key(root) or root in planned[trace]:
            raise ValueError("invalid scored trace/root or repeated membership")
        planned[trace].add(root)
    root_bits = {root: 1 << i for i, root in enumerate(roots)}
    missing = sorted(roster.keys() - planned.keys())
    unexpected = sorted(planned.keys() - roster.keys())
    violations = []
    for trace in sorted(roster.keys() & planned.keys()):
        observed = support[trace]
        expected = sum(root_bits.get(root, 0) for root in planned[trace])
        extras = observed & ~expected
        absent = [root for root in planned[trace] if not observed & root_bits.get(root, 0)]
        if absent or extras:
            first_extra = None if not extras else roots[(extras & -extras).bit_length() - 1]
            violations.append({"trace_id": trace, "split": roster[trace],
                               "missing_root_count": len(absent),
                               "first_missing_root": min(absent, default=None),
                               "unexpected_root_count": extras.bit_count(),
                               "first_unexpected_root": first_extra})
    return {"scored_trace_root_manifest_sha256": pin,
            "scored_trace_root_missing_traces": missing,
            "scored_trace_root_unexpected_traces": unexpected,
            "scored_trace_root_violations": violations,
            "declared_scored_trace_root_membership_holds": not (missing or unexpected or violations)}



def _check_forbidden_dependencies(parent_sets, roster, raw, pin):
    planned = defaultdict(set)
    for scored, forbidden in _rows(raw, pin, FORBIDDEN_HEADER, EDGE_ROW_CAP):
        if (not valid_key(scored) or not valid_key(forbidden) or scored == forbidden
                or forbidden in planned[scored]):
            raise ValueError("invalid or repeated forbidden dependency pair")
        planned[scored].add(forbidden)
    if not planned:
        raise ValueError("forbidden dependency policy requires a nonempty pair roster")

    sorted_parents = {node: sorted(parents - {""}) for node, parents in parent_sets.items()}
    unresolved, violations = [], []
    for scored, blocked in sorted(planned.items()):
        unobserved = blocked - parent_sets.keys() if scored in roster else blocked
        for forbidden in sorted(unobserved):
            unresolved.append({"scored_trace_id": scored, "forbidden_ancestor_trace_id": forbidden,
                               "scored_trace_missing": scored not in roster,
                               "forbidden_ancestor_missing": forbidden not in parent_sets})
        targets = blocked - unobserved
        if not targets:
            continue

        # One BFS per scored target: shortest paths first; sorting immediate
        # parents makes the first discovery lexical among paths of equal length.
        first_hop = {scored: None}
        queue = deque([scored])
        remaining = set(targets)
        while queue and remaining:
            node = queue.popleft()
            for parent in sorted_parents[node]:
                if parent not in first_hop:
                    first_hop[parent] = node
                    queue.append(parent)
                    remaining.discard(parent)
        for forbidden in sorted(targets & first_hop.keys()):
            path = [forbidden]
            while path[-1] != scored:
                path.append(first_hop[path[-1]])
            violations.append({"scored_trace_id": scored, "split": roster[scored],
                               "forbidden_ancestor_trace_id": forbidden,
                               "shortest_witness_path": path[::-1]})
    return {"forbidden_dependency_policy_sha256": pin,
            "forbidden_dependency_unresolved_pairs": unresolved,
            "forbidden_dependency_violations": violations,
            "declared_forbidden_dependencies_absent": not (unresolved or violations)}


def _check_required_dependencies(parent_sets, roster, topological, raw, pin):
    planned = set()
    for scored, required in _rows(raw, pin, REQUIRED_HEADER, EDGE_ROW_CAP):
        if (not valid_key(scored) or not valid_key(required) or scored == required
                or (scored, required) in planned):
            raise ValueError("invalid or repeated required dependency pair")
        planned.add((scored, required))
    if not planned:
        raise ValueError("required dependency policy requires a nonempty pair roster")

    # Propagate all requested, declared intermediate identities once. A
    # target's bit is introduced locally but a pair can never be reflexive.
    targets = {required for _, required in planned
               if required in parent_sets and parent_sets[required] != {""}}
    bits = {node: 1 << i for i, node in enumerate(sorted(targets))}
    ancestors = {}
    for node in topological:
        reach = bits.get(node, 0)
        for parent in parent_sets[node] - {""}:
            reach |= ancestors[parent]
        ancestors[node] = reach

    unresolved, violations = [], []
    for scored, required in sorted(planned):
        if scored not in roster or required not in targets:
            unresolved.append({
                "scored_trace_id": scored, "required_ancestor_trace_id": required,
                "scored_trace_missing": scored not in roster,
                "required_ancestor_missing": required not in parent_sets,
                "required_ancestor_is_root": parent_sets.get(required) == {""},
            })
        elif not ancestors[scored] & bits[required]:
            violations.append({"scored_trace_id": scored, "split": roster[scored],
                               "required_ancestor_trace_id": required})
    return {"required_dependency_policy_sha256": pin,
            "required_dependency_unresolved_pairs": unresolved,
            "required_dependency_violations": violations,
            "declared_required_dependencies_present": not (unresolved or violations)}



def _required_between_dominators(sorted_parents, topological, scored, via_bits):
    """Only propagate policy-relevant dominators in the scored-to-root DAG.

    Every path to a parent arrives from a scored-reachable child followed by
    one edge. Intersect the child dominators, then include the parent itself.
    Reverse topological order finalizes that intersection before propagation.
    """
    dominators = {scored: 0}
    for node in reversed(topological):
        if node not in dominators:
            continue
        common = dominators[node]
        for parent in sorted_parents[node]:
            bit = via_bits.get(parent, 0)
            dominators[parent] = (dominators[parent] & common if parent in dominators
                                  else common) | bit
    return dominators


def _check_mandatory_routes(parent_sets, roots, support, roster, topological, raw, pin):
    planned = defaultdict(set)
    for scored, via, root in _rows(raw, pin, ROUTE_HEADER, EDGE_ROW_CAP):
        group = scored, via
        if (not all(map(valid_key, (scored, via, root))) or len({scored, via, root}) != 3
                or root in planned[group]):
            raise ValueError("invalid or repeated mandatory route triple")
        planned[group].add(root)
    if not planned:
        raise ValueError("mandatory route policy requires a nonempty triple roster")

    root_bits = {root: 1 << i for i, root in enumerate(roots)}
    sorted_parents = {node: sorted(parents - {""}) for node, parents in parent_sets.items()}
    unresolved, violations = [], []
    valid_groups = defaultdict(dict)
    for (scored, via), targets in sorted(planned.items()):
        pending = set()
        for root in sorted(targets):
            defects = []
            if scored not in roster:
                defects.append("NOT_SCORED")
            if via not in parent_sets or via in root_bits:
                defects.append("NOT_DECLARED_INTERMEDIATE")
            if root not in root_bits:
                defects.append("NOT_DECLARED_RAW_ROOT")
            elif scored in roster and not support[scored] & root_bits[root]:
                defects.append("RAW_ROOT_NOT_REACHED")
            if defects:
                unresolved.append({"scored_trace_id": scored, "mandatory_ancestor_trace_id": via,
                                   "root_trace_id": root, "defects": defects})
            else:
                pending.add(root)
        if pending:
            valid_groups[scored][via] = pending

    for scored, groups in valid_groups.items():
        via_bits = {via: 1 << i for i, via in enumerate(groups)}
        dominators = _required_between_dominators(sorted_parents, topological, scored, via_bits)
        for via, pending in groups.items():
            bypassed = {root for root in pending if not dominators[root] & via_bits[via]}
            if bypassed:
                violations.extend(_mandatory_bypass_witnesses(
                    sorted_parents, scored, via, bypassed, roster[scored]))
    return {"mandatory_route_policy_sha256": pin, "mandatory_route_unresolved_triples": unresolved,
            "mandatory_route_violations": violations,
            "declared_mandatory_routes_hold": not (unresolved or violations)}


def _mandatory_bypass_witnesses(sorted_parents, scored, via, targets, split):
    # A traversal is needed only to report a witnessed violation.
    # Keep shortest lexical first hop and distance, not whole paths.
    witness = {scored: (None, 0)}
    queue = deque([scored])
    remaining = set(targets)
    while queue and remaining:
        node = queue.popleft()
        first, distance = witness[node]
        for parent in sorted_parents[node]:
            if parent == via or parent in witness:
                continue
            witness[parent] = (parent if first is None else first, distance + 1)
            remaining.discard(parent)
            queue.append(parent)
    return [{"scored_trace_id": scored, "mandatory_ancestor_trace_id": via,
             "root_trace_id": root, "split": split,
             "shortest_bypass_first_hop": witness[root][0],
             "shortest_bypass_edges": witness[root][1]} for root in sorted(targets)]



def audit(split_raw, split_pin, graph_raw, graph_pin, *, origin_raw=None, origin_pin=None,
          digest_raw=None, digest_pin=None, device_raw=None, device_pin=None,
          scored_device_raw=None, scored_device_pin=None,
          scored_trace_device_raw=None, scored_trace_device_pin=None,
          scored_trace_root_raw=None, scored_trace_root_pin=None,
          forbidden_raw=None, forbidden_pin=None, required_raw=None, required_pin=None,
          route_raw=None, route_pin=None):
    if (origin_raw is None) != (origin_pin is None):
        raise ValueError("root origin manifest and SHA-256 are required together")
    if (digest_raw is None) != (digest_pin is None):
        raise ValueError("root digest manifest and SHA-256 are required together")
    if (device_raw is None) != (device_pin is None):
        raise ValueError("root device manifest and SHA-256 are required together")
    if (scored_device_raw is None) != (scored_device_pin is None):
        raise ValueError("scored device roster and SHA-256 are required together")
    if scored_device_raw is not None and device_raw is None:
        raise ValueError("scored device roster requires an independently pinned root device manifest")
    if (scored_trace_device_raw is None) != (scored_trace_device_pin is None):
        raise ValueError("scored trace-device manifest and SHA-256 are required together")
    if scored_trace_device_raw is not None and device_raw is None:
        raise ValueError("scored trace-device manifest requires an independently pinned root device manifest")
    if (scored_trace_root_raw is None) != (scored_trace_root_pin is None):
        raise ValueError("scored trace-root manifest and SHA-256 are required together")
    if (forbidden_raw is None) != (forbidden_pin is None):
        raise ValueError("forbidden dependency policy and SHA-256 are required together")
    if (required_raw is None) != (required_pin is None):
        raise ValueError("required dependency policy and SHA-256 are required together")
    if (route_raw is None) != (route_pin is None):
        raise ValueError("mandatory route policy and SHA-256 are required together")
    roster = {}
    for split, trace in _rows(split_raw, split_pin, SPLIT_HEADER, NODE_CAP):
        if not SPLIT.fullmatch(split) or not valid_key(trace) or trace in roster:
            raise ValueError("invalid split/key or trace assigned more than once")
        roster[trace] = split
    sizes = Counter(roster.values())
    if not 2 <= len(sizes) <= SPLIT_CAP:
        raise ValueError("require two to 32 nonempty splits")

    parent_sets = {}
    for trace, parent in _rows(graph_raw, graph_pin, GRAPH_HEADER, EDGE_ROW_CAP):
        if not valid_key(trace) or (parent and not valid_key(parent)):
            raise ValueError("invalid ancestry key")
        parents = parent_sets.setdefault(trace, set())
        if len(parent_sets) > NODE_CAP or parent in parents or (parents and (not parent or "" in parents)):
            raise ValueError("ancestry node cap, duplicate edge, or mixed root and parents")
        parents.add(parent)
    if not roster.keys() <= parent_sets.keys():
        raise ValueError("scored trace missing an ancestry declaration")
    roots = sorted(trace for trace, parents in parent_sets.items() if parents == {""})
    support = dict.fromkeys(parent_sets, 0)
    children = defaultdict(list)
    needs = {}
    for trace, parents in parent_sets.items():
        needs[trace] = 0 if parents == {""} else len(parents)
        for parent in parents - {""}:
            if parent not in parent_sets:
                raise ValueError("parent trace missing an ancestry declaration")
            children[parent].append(trace)
    for i, trace in enumerate(roots):
        support[trace] = 1 << i
    pending = deque(roots)
    topological = []
    while pending:
        trace = pending.popleft()
        topological.append(trace)
        for child in children[trace]:
            support[child] |= support[trace]
            needs[child] -= 1
            if needs[child] == 0:
                pending.append(child)
    if len(topological) != len(parent_sets):
        raise ValueError("ancestry contains a cycle, possibly disconnected from scored traces")

    # For each root and split record only the lexically first scored witness.
    # Each root bit contributes at most once per split, even for diamond DAGs.
    used_in_split = defaultdict(int)
    witnesses = defaultdict(dict)
    for trace, split in sorted(roster.items()):
        unseen = support[trace] & ~used_in_split[split]
        used_in_split[split] |= unseen
        while unseen:
            bit = unseen & -unseen
            witnesses[bit.bit_length() - 1][split] = trace
            unseen ^= bit
    shared = [{"root_trace_id": roots[i], "witness_trace_by_split": dict(sorted(roles.items()))}
              for i, roles in sorted(witnesses.items()) if len(roles) > 1]
    report = {
        "scope": "PINNED_DECLARED_ROOT_OVERLAP_NOT_PHYSICAL_PROVENANCE",
        "split_manifest_sha256": split_pin,
        "ancestry_manifest_sha256": graph_pin,
        "scored_traces_by_split": dict(sorted(sizes.items())),
        "declared_ancestry_nodes": len(parent_sets),
        "declared_roots": len(roots),
        "used_roots": len(witnesses),
        "cross_split_root_count": len(shared),
        "cross_split_roots": shared,
        "declared_ancestry_disjoint": not shared,
    }
    if origin_raw is not None:
        report.update(_check_root_origins(roots, witnesses, origin_raw, origin_pin))
    if digest_raw is not None:
        report.update(_check_root_digests(roots, witnesses, digest_raw, digest_pin))
    if device_raw is not None:
        registry, device_report = _check_root_devices(roots, witnesses, device_raw, device_pin)
        report.update(device_report)
        if scored_device_raw is not None:
            report.update(_check_scored_device_roster(
                roots, witnesses, registry, scored_device_raw, scored_device_pin))
        if scored_trace_device_raw is not None:
            report.update(_check_scored_trace_devices(
                roots, support, roster, registry, scored_trace_device_raw, scored_trace_device_pin))
    if scored_trace_root_raw is not None:
        report.update(_check_scored_trace_roots(
            roots, support, roster, scored_trace_root_raw, scored_trace_root_pin))
    if forbidden_raw is not None:
        report.update(_check_forbidden_dependencies(parent_sets, roster, forbidden_raw, forbidden_pin))
    if required_raw is not None:
        report.update(_check_required_dependencies(
            parent_sets, roster, topological, required_raw, required_pin))
    if route_raw is not None:
        report.update(_check_mandatory_routes(
            parent_sets, roots, support, roster, topological, route_raw, route_pin))
    if any(raw is not None for raw in (origin_raw, digest_raw, device_raw, scored_trace_root_raw,
                                       forbidden_raw, required_raw, route_raw)):
        report["declared_ancestry_ready"] = (
            report["declared_ancestry_disjoint"]
            and report.get("declared_root_origin_partition_holds", True)
            and report.get("declared_root_digest_partition_holds", True)
            and report.get("declared_root_device_partition_holds", True)
            and report.get("declared_scored_device_roster_matches", True)
            and report.get("declared_scored_trace_device_attribution_holds", True)
            and report.get("declared_scored_trace_root_membership_holds", True)
            and report.get("declared_forbidden_dependencies_absent", True)
            and report.get("declared_required_dependencies_present", True)
            and report.get("declared_mandatory_routes_hold", True)
        )
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("splits", "ancestry"):
        parser.add_argument("--" + name, type=Path, required=True)
        parser.add_argument("--" + name + "-sha256", required=True)
    parser.add_argument("--root-origins", type=Path)
    parser.add_argument("--root-origins-sha256")
    parser.add_argument("--root-digests", type=Path)
    parser.add_argument("--root-digests-sha256")
    parser.add_argument("--root-devices", type=Path)
    parser.add_argument("--root-devices-sha256")
    parser.add_argument("--scored-devices", type=Path)
    parser.add_argument("--scored-devices-sha256")
    parser.add_argument("--scored-trace-devices", type=Path)
    parser.add_argument("--scored-trace-devices-sha256")
    parser.add_argument("--scored-trace-roots", type=Path)
    parser.add_argument("--scored-trace-roots-sha256")
    parser.add_argument("--forbidden-dependencies", type=Path)
    parser.add_argument("--forbidden-dependencies-sha256")
    parser.add_argument("--required-dependencies", type=Path)
    parser.add_argument("--required-dependencies-sha256")
    parser.add_argument("--mandatory-routes", type=Path)
    parser.add_argument("--mandatory-routes-sha256")
    args = parser.parse_args(argv)
    try:
        origin_raw = None if args.root_origins is None else read_bounded(args.root_origins)
        digest_raw = None if args.root_digests is None else read_bounded(args.root_digests)
        device_raw = None if args.root_devices is None else read_bounded(args.root_devices)
        scored_device_raw = None if args.scored_devices is None else read_bounded(args.scored_devices)
        report = audit(read_bounded(args.splits), args.splits_sha256,
                       read_bounded(args.ancestry), args.ancestry_sha256,
                       origin_raw=origin_raw, origin_pin=args.root_origins_sha256,
                       digest_raw=digest_raw, digest_pin=args.root_digests_sha256,
                       device_raw=device_raw, device_pin=args.root_devices_sha256,
                       scored_device_raw=scored_device_raw, scored_device_pin=args.scored_devices_sha256,
                       scored_trace_device_raw=(None if args.scored_trace_devices is None
                                                else read_bounded(args.scored_trace_devices)),
                       scored_trace_device_pin=args.scored_trace_devices_sha256,
                       scored_trace_root_raw=(None if args.scored_trace_roots is None
                                              else read_bounded(args.scored_trace_roots)),
                       scored_trace_root_pin=args.scored_trace_roots_sha256,
                       forbidden_raw=(None if args.forbidden_dependencies is None
                                      else read_bounded(args.forbidden_dependencies)),
                       forbidden_pin=args.forbidden_dependencies_sha256,
                       required_raw=(None if args.required_dependencies is None
                                     else read_bounded(args.required_dependencies)),
                       required_pin=args.required_dependencies_sha256,
                       route_raw=(None if args.mandatory_routes is None
                                  else read_bounded(args.mandatory_routes)),
                       route_pin=args.mandatory_routes_sha256)
    except (OSError, ValueError, csv.Error) as exc:
        parser.exit(2, f"split ancestry audit unavailable: {exc}\n")
    print(json.dumps(report, sort_keys=True))
    return 0 if report.get("declared_ancestry_ready", report["declared_ancestry_disjoint"]) else 1


if __name__ == "__main__":
    raise SystemExit(main())
