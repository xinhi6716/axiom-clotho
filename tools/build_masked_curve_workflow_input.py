#!/usr/bin/env python3
"""Join frozen device roles/features and training grid receipts to masked Ridge.

Ridge plan: the unchanged predict_curve_masked_ridge plan. Roster:
  {"grid_plan_sha256": "...", "feature_names": [...], "rows": [
    {"device_id":"train-id","role":"TRAIN","x":[...],"trace_sha256":"..."},
    {"device_id":"query-id","role":"QUERY","x":[...]}]}
Training alignments: {"rows":[{"device_id":"train-id","alignment":{...}}]}
where each alignment is the pinned prepare_branch_curve_grid CLI PASS object.
The accepted alignments are exactly those for TRAIN; query curves are not read.
Write separate train.json and queries.json, then a final digest receipt in a
new output directory. No claim about physical lineage or provenance of features
is inferred from canonical IDs, pinned bytes or the role separation alone.
"""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

if __package__:
    from . import predict_curve_masked_ridge as ridge
    from . import prepare_branch_curve_grid as grid
else:
    import predict_curve_masked_ridge as ridge
    import prepare_branch_curve_grid as grid

ALIGNMENT_SCOPE = "FROZEN_BRANCH_GRID_ADJACENT_OBSERVED_INTERPOLATION"
SCOPE = "MASKED_RIDGE_FROZEN_ROLE_INPUTS_TRAIN_ALIGNMENT_ONLY"
ROWS = ("rows",)
BRANCH_FIELDS = ("branch", "direction", "voltage_v", "max_gap_v",
                 "current_a_exact", "observed_mask", "raw_node_count",
                 "raw_observed_nodes", "counts", "evidence")
EVIDENCE_FIELDS = ("status", "source_indices", "voltage_gap_v")
NODE_STATES = {"OBSERVED_NODE", "MISSING_NODE"}
BRACKET_STATES = {"INTERPOLATED", "MISSING_BRACKET", "VOLTAGE_GAP_EXCEEDS_CAP"}
UNSUPPORTED_STATES = {"OUTSIDE_SUPPORT", "ABSENT_BRANCH"}
OBSERVED_STATES = {"OBSERVED_NODE", "INTERPOLATED"}


def digest(value):
    if type(value) is not str or not ridge.PIN.fullmatch(value):
        raise ValueError("expected lowercase SHA-256")
    return value


def _canonical(value):
    out = str(ridge._num(value))
    if not ridge.RATIONAL.fullmatch(out):
        raise ValueError("canonical rational exceeds downstream input bounds")
    return out


def _ridge_plan(plan):
    grid.shape(plan, ("features", "grid", "alpha", "min_devices"))
    features = []
    for col in grid.array(plan["features"], 12):
        grid.shape(col, ("name", "scale"))
        if ridge._num(col["scale"]) <= 0:
            raise ValueError("Ridge feature scale must be positive")
        features.append(ridge._id(col["name"]))
    if len(set(features)) != len(features):
        raise ValueError("duplicate Ridge feature")
    coords = []
    for node in grid.array(plan["grid"], 512):
        grid.shape(node, ("branch", "voltage"))
        coords.append((ridge._id(node["branch"]), ridge._num(node["voltage"])))
    if len(set(coords)) != len(coords):
        raise ValueError("duplicate Ridge coordinate")
    minimum = plan["min_devices"]
    if ridge._num(plan["alpha"]) <= 0 or type(minimum) is not int or not 2 <= minimum <= 2048:
        raise ValueError("invalid Ridge alpha or minimum devices")
    return features, coords


def _alignments(alignment, expected_plan, expected_trace, coords):
    grid.shape(alignment, ("scope", "branches", "status", "plan_sha256", "trace_sha256"))
    if (alignment["scope"] != ALIGNMENT_SCOPE or alignment["status"] != "PASS"
            or alignment["plan_sha256"] != expected_plan or alignment["trace_sha256"] != expected_trace):
        raise ValueError("alignment receipt does not bind expected grid plan and training trace")
    rows, seen_branches = {}, set()
    for branch in grid.array(alignment["branches"], grid.MAX_BRANCHES):
        grid.shape(branch, BRANCH_FIELDS)
        name = ridge._id(branch["branch"])
        if name in seen_branches or branch["direction"] not in ("UP", "DOWN"):
            raise ValueError("invalid or repeated alignment branch")
        seen_branches.add(name)
        voltages = [grid.number(v) for v in grid.array(branch["voltage_v"], len(coords))]
        grid.monotone(voltages, 1 if branch["direction"] == "UP" else -1)
        size = len(voltages)
        cap = grid.number(branch["max_gap_v"])
        raw = branch["raw_node_count"]
        observed = branch["raw_observed_nodes"]
        if (cap <= 0 or type(raw) is not int or type(observed) is not int
                or not 0 <= observed <= raw <= grid.MAX_COORDS):
            raise ValueError("invalid alignment gap or raw-node count")
        state_counts = Counter()
        for voltage, value, mask, ev in zip(
                voltages, grid.array(branch["current_a_exact"], size, size),
                grid.array(branch["observed_mask"], size, size),
                grid.array(branch["evidence"], size, size), strict=True):
            grid.shape(ev, EVIDENCE_FIELDS)
            state = ev["status"]
            if type(state) is not str or state not in NODE_STATES | BRACKET_STATES | UNSUPPORTED_STATES:
                raise ValueError("unknown alignment evidence state")
            width = 1 if state in NODE_STATES else 2 if state in BRACKET_STATES else 0
            indices = grid.array(ev["source_indices"], width, width)
            if (any(type(i) is not int or not 0 <= i < raw for i in indices)
                    or (width == 2 and indices[1] != indices[0] + 1)
                    or ((state == "ABSENT_BRANCH") != (raw == 0))):
                raise ValueError("invalid alignment source indices")
            gap = ev["voltage_gap_v"]
            if width == 2:
                g = ridge._num(gap)
                if (type(gap) is not str or g <= 0 or (state == "INTERPOLATED" and g > cap)
                        or (state == "VOLTAGE_GAP_EXCEEDS_CAP" and g <= cap)):
                    raise ValueError("invalid alignment evidence gap")
            elif gap is not None:
                raise ValueError("only alignment brackets have a gap")
            if (type(mask) is not bool or mask != (value is not None) or mask != (state in OBSERVED_STATES)
                    or (mask and type(value) is not str)):
                raise ValueError("alignment current, mask, and evidence disagree")
            rows[name, voltage] = _canonical(value) if mask else None
            state_counts[state] += 1
        counts = branch["counts"]
        if (type(counts) is not dict or any(type(v) is not int for v in counts.values())
                or counts != dict(state_counts) or state_counts["OBSERVED_NODE"] > observed):
            raise ValueError("alignment evidence counts disagree")
    if set(rows) != set(coords):
        raise ValueError("alignment and Ridge coordinate sets differ")
    return [rows[coord] for coord in coords]


def build(plan, roster, aligned_train):
    """Return separate Ridge consumers' inputs; never consume query labels."""
    features, coords = _ridge_plan(plan)
    grid.shape(roster, ("grid_plan_sha256", "feature_names", "rows"))
    if roster["feature_names"] != features:
        raise ValueError("roster feature names/order do not match Ridge plan")
    grid_sha = digest(roster["grid_plan_sha256"])
    train, queries, seen, traces = {}, {}, set(), set()
    for row in grid.array(roster["rows"], 4096, 2):
        if type(row) is not dict or row.get("role") not in ("TRAIN", "QUERY"):
            raise ValueError("unknown frozen device role")
        training = row["role"] == "TRAIN"
        grid.shape(row, ("device_id", "role", "x", "trace_sha256") if training else ("device_id", "role", "x"))
        key = ridge._id(row["device_id"])
        if key in seen:
            raise ValueError("duplicate canonical device in frozen roster")
        seen.add(key)
        x = [_canonical(v) for v in grid.array(row["x"], len(features), len(features))]
        if training:
            trace = digest(row["trace_sha256"])
            if trace in traces:
                raise ValueError("same training trace SHA-256 assigned to multiple devices")
            traces.add(trace)
            train[key] = (x, trace)
        else:
            queries[key] = x
    if not 1 <= len(train) <= 2048 or not 1 <= len(queries) <= 2048:
        raise ValueError("require bounded nonempty frozen TRAIN and QUERY roles")

    grid.shape(aligned_train, ROWS)
    aligned = {}
    for row in grid.array(aligned_train["rows"], len(train), len(train)):
        grid.shape(row, ("device_id", "alignment"))
        key = ridge._id(row["device_id"])
        if key in aligned or key not in train:
            raise ValueError("alignment IDs must match each TRAIN device once and exclude QUERY devices")
        aligned[key] = _alignments(row["alignment"], grid_sha, train[key][1], coords)

    return {"train": {"rows": [{"device_id": k, "x": train[k][0], "y": aligned[k]} for k in sorted(train)]},
            "queries": {"rows": [{"device_id": k, "x": queries[k]} for k in sorted(queries)]}}


def _bytes(doc):
    return (json.dumps(doc, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    names = ("plan", "roster", "aligned_train")
    for name in names:
        parser.add_argument(name, type=Path)
        parser.add_argument(f"--expected-{name.replace('_', '-')}-sha256", required=True)
    parser.add_argument("output_dir", type=Path)
    args = parser.parse_args(argv)
    try:
        pins = {key + "_sha256": getattr(args, f"expected_{key}_sha256") for key in names}
        built = build(*(ridge._pinned(getattr(args, key), pins[key + "_sha256"]) for key in names))
        args.output_dir.mkdir(exist_ok=False)
        receipt = {"status": "PASS", "scope": SCOPE, "input_sha256": pins, "outputs": {}}
        for name, doc in built.items():
            file = name + ".json"
            raw = _bytes(doc)
            with (args.output_dir / file).open("xb") as stream:
                stream.write(raw)
            receipt["outputs"][file] = {"sha256": sha256(raw).hexdigest(), "rows": len(doc["rows"])}
        with (args.output_dir / "receipt.json").open("xb") as stream:
            stream.write(_bytes(receipt))
    except (OSError, ValueError, RecursionError, ArithmeticError) as exc:
        parser.exit(2, f"masked Ridge workflow inputs unavailable: {exc}\n")
    print(json.dumps(receipt, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
