"""Compare nested sampled first-attainment apertures within repeated devices.

Coarsening retains the same first and terminal sample, so differences cannot
come from changing the observed window. Repeats are descriptive within each
device, not independent devices, lots or physical switching measurements.
"""
from collections import Counter, defaultdict

if __package__:
    from .build_predictive_iv_folds import _canonical
    from .compose_iv_physics_residual import _num
    from .iv_onset_bin_support import onset_bin_support
    from .iv_onset_voltage_aperture import describe_onset_aperture, retained_branch_indices
else:
    from build_predictive_iv_folds import _canonical
    from compose_iv_physics_residual import _num
    from iv_onset_bin_support import onset_bin_support
    from iv_onset_voltage_aperture import describe_onset_aperture, retained_branch_indices

_CLASSES = ("SAME_ATTAINMENT", "COARSE_MISSED_LATER", "COARSE_DELAYED_LATER", "UNKNOWN_COMPARISON")
_FIELDS = {"device_id", "group_id", "repeat_id", "voltage_v", "enclosures"}


def _classify(full, coarse, keep, n):
    a, b = full["possible_bins"], coarse["possible_bins"]
    if len(a) != 1 or len(b) != 1:
        return "UNKNOWN_COMPARISON"
    fine, nested = a[0], n if b[0] == len(keep) else keep[b[0]]
    if fine == nested:
        return "SAME_ATTAINMENT"
    if 0 < fine < n and nested > fine:
        return "COARSE_MISSED_LATER" if nested == n else "COARSE_DELAYED_LATER"
    raise ValueError("impossible identified first-attainment order on a nested grid")


def _rollup(devices):
    repeat_total, device_total = Counter(), Counter()
    for device in devices:
        counts = device["repeat_class_counts"]
        repeat_total.update(counts)
        device_total.update(c for c in _CLASSES if counts[c])
    return dict(planned_devices=len(devices), planned_repeats=sum(repeat_total.values()),
                repeat_class_counts={c: repeat_total[c] for c in _CLASSES},
                device_any_class_counts={c: device_total[c] for c in _CLASSES})


def _device_summary(d, g, rows):
    counts = Counter(row["classification"] for row in rows)
    # These bounds refer only to the identified finer-sampled later brackets.
    # Geometric intersection or hull is descriptive, not a common-event model.
    brackets = [sorted(row["full"]["later_brackets_v"][0]["bracket_v"])
                for row in rows if row["full"]["status"] == "IDENTIFIED_LATER"]
    common = hull = None
    if brackets:
        hull = [min(a for a, _ in brackets), max(b for _, b in brackets)]
        lower, upper = max(a for a, _ in brackets), min(b for _, b in brackets)
        if lower <= upper:
            common = [lower, upper]
    return dict(device_id=d, group_id=g, planned_repeats=len(rows),
                repeat_class_counts={c: counts[c] for c in _CLASSES},
                identified_later_repeats=len(brackets),
                identified_later_bracket_intersection_v=common,
                identified_later_bracket_hull_v=hull)


def summarize_repeated_apertures(rows, threshold, stride):
    """Summarize repeat comparisons without pooling repeats as devices.

    IDs are canonical strings. Device-any counts can overlap because the same
    device can show different classifications on different repeat records.
    """
    q = _num(threshold)
    if q <= 0 or type(stride) is not int or stride < 1:
        raise ValueError("expected positive finite threshold and positive integer stride")
    if type(rows) is not list or not 1 <= len(rows) <= 20_000:
        raise ValueError("expected a bounded nonempty repeated acquisition roster")
    per_device, owner, observed = defaultdict(list), {}, set()
    details = []
    total_knots = 0
    for row in rows:
        if type(row) is not dict or row.keys() != _FIELDS:
            raise ValueError("unexpected repeated acquisition fields")
        d, g, r = (row[k] for k in ("device_id", "group_id", "repeat_id"))
        if not all(_canonical(x) for x in (d, g, r)) or (d, r) in observed:
            raise ValueError("expected unique canonical physical device/repeat IDs")
        if owner.setdefault(d, g) != g:
            raise ValueError("one physical device cannot belong to multiple groups")
        observed.add((d, r))
        v, boxes = row["voltage_v"], row["enclosures"]
        if type(v) is not list or type(boxes) is not list or not 2 <= len(v) == len(boxes):
            raise ValueError("each current enclosure requires one ordered voltage knot")
        total_knots += len(v)
        if total_knots > 1_000_000:
            raise ValueError("repeated acquisition knot budget exceeded")
        keep = retained_branch_indices(len(v), stride)
        full = describe_onset_aperture(v, onset_bin_support(boxes, q))
        coarse = describe_onset_aperture([v[i] for i in keep],
                                         onset_bin_support([boxes[i] for i in keep], q))
        entry = dict(device_id=d, group_id=g, repeat_id=r,
                     classification=_classify(full, coarse, keep, len(v)),
                     retained_indices=keep, full=full, coarse=coarse)
        details.append(entry)
        per_device[d].append(entry)
    devices = [_device_summary(d, owner[d], per_device[d]) for d in sorted(per_device)]
    per_group = defaultdict(list)
    for d in devices:
        per_group[d["group_id"]].append(d)
    groups = [dict(group_id=g, **_rollup(per_group[g])) for g in sorted(per_group)]
    return dict(threshold_a=q, stride=stride, planned_groups=len(groups), **_rollup(devices),
                groups=groups, devices=devices,
                rows=sorted(details, key=lambda r: (r["device_id"], r["repeat_id"])))
