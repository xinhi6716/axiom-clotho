"""Validate the frozen roster and signed-voltage grid for process-group I–V bands.

The three roles denote model fitting, split calibration, and target forecasting.
Each physical device occurs once, and an entire process group has one role.
This conservative fixed-protocol version requires equally sized calibration
and target groups and one exact acquisition grid for both. It does not prove
that the model was fit before calibration, that identifiers really correspond
to independent groups, or that groups are exchangeable. The model SHA pins
bytes only; certify the actual fitting cutoff, lineage and protocol separately.
"""

from collections import Counter
from fractions import Fraction
import math
import re

SCHEMA = "clotho.iv_group_band_design.v1"
ROLES = ("fit", "calibration", "target")
MAX_DEVICES = 4_096
MAX_KNOTS = 12_000
MAX_DEVICE_KNOTS = 250_000
MAX_BRANCHES = 32
ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.:-]{0,79}")
SHA256 = re.compile(r"[a-f0-9]{64}")
RATIONAL = re.compile(r"(?:[0-9]{1,18}/[1-9][0-9]{0,17}|0\.[0-9]{1,18})")
_UNRESOLVED = frozenset(("unknown", "unreported", "not_reported", "na", "null", "none"))
_FIELDS = frozenset(("schema_version", "model_sha256", "alpha", "current_scale_a", "roster", "grid"))


def alpha_fraction(value):
    """Parse a bounded exact probability, never a rounded binary64 rate."""
    if type(value) is not str or not RATIONAL.fullmatch(value):
        raise ValueError("alpha must be an exact rational string such as '1/10'")
    a = Fraction(value)
    if not 0 < a < 1:
        raise ValueError("alpha must be strictly between zero and one")
    return a


def _row(obj, fields, label):
    if type(obj) is not dict or obj.keys() != set(fields):
        raise ValueError(f"invalid {label} fields")


def _identifier(value, label):
    if type(value) is not str or not ID.fullmatch(value) or value.casefold() in _UNRESOLVED:
        raise ValueError(f"{label} must be a resolved canonical identifier")
    return value


def _alias_check(existing, value, label):
    other = existing.setdefault(value.casefold(), value)
    if other != value:
        raise ValueError(f"{label} has ambiguous case aliases")


def _number(value, label, positive=False):
    # Bound first to avoid OverflowError with giant integers. Numeric strings
    # and bool are deliberately not binary64 payloads in this schema.
    if (type(value) not in (int, float) or abs(value) > 1e100
            or not math.isfinite(value) or float(value) != value):
        raise ValueError(f"{label} must be a bounded exact binary64 number")
    if positive and not value > 0:
        raise ValueError(f"{label} must be positive")
    return float(value)


def validate_plan(plan):
    """Return the original valid dict without reordering roster or scan grid."""
    _row(plan, _FIELDS, "group-band design")
    if plan["schema_version"] != SCHEMA:
        raise ValueError("unknown process-group band design schema")
    model = plan["model_sha256"]
    if type(model) is not str or not SHA256.fullmatch(model):
        raise ValueError("expected a lowercase fitted-model SHA-256 pin")
    alpha_fraction(plan["alpha"])
    _number(plan["current_scale_a"], "current scale", positive=True)

    roster, grid = plan["roster"], plan["grid"]
    if type(roster) is not list or not 3 <= len(roster) <= MAX_DEVICES:
        raise ValueError("expected bounded nonempty fit/calibration/target roster")
    if type(grid) is not list or not 1 <= len(grid) <= MAX_KNOTS:
        raise ValueError("expected a bounded nonempty acquisition grid")
    devices, device_names, group_names, group_role, count = set(), {}, {}, {}, Counter()
    applicable = 0
    for item in roster:
        _row(item, ("device_id", "group_id", "role"), "roster row")
        device = _identifier(item["device_id"], "physical device")
        group = _identifier(item["group_id"], "process group")
        _alias_check(device_names, device, "physical device")
        _alias_check(group_names, group, "process group")
        role = item["role"]
        if type(role) is not str or role not in ROLES:
            raise ValueError("expected fit, calibration, or target role")
        if device in devices:
            raise ValueError("repeated physical device")
        devices.add(device)
        if group_role.setdefault(group, role) != role:
            raise ValueError("process group crosses data roles")
        if role != "fit":
            count[group] += 1
            applicable += 1
    if set(group_role.values()) != set(ROLES):
        raise ValueError("all three data roles require a process group")
    if len(set(count.values())) != 1:
        raise ValueError("calibration and target groups need equal enrolled device totals")
    if applicable * len(grid) > MAX_DEVICE_KNOTS:
        raise ValueError("calibration and target knot budget exceeded")

    knots, branches = set(), {}
    for item in grid:
        _row(item, ("branch_id", "voltage_v", "modulation"), "grid knot")
        branch = _identifier(item["branch_id"], "branch")
        _alias_check(branches, branch, "branch")
        voltage = _number(item["voltage_v"], "signed voltage")
        _number(item["modulation"], "asinh modulation", positive=True)
        key = branch, voltage
        if key in knots:
            raise ValueError("repeated frozen branch/voltage knot")
        knots.add(key)
    if len(branches) > MAX_BRANCHES:
        raise ValueError("branch budget exceeded")
    return plan


def role_devices(plan, role):
    """Return one role's physical-device → group mapping in canonical key order."""
    if type(role) is not str or role not in ROLES:
        raise ValueError("unknown requested role")
    validate_plan(plan)
    return dict(sorted((r["device_id"], r["group_id"])
                       for r in plan["roster"] if r["role"] == role))
