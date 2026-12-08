"""Prospective lag-one features for successive sweeps of a physical device.

Only the measured endpoint of an already completed sweep may enter a later
forecast. This is a post-acquisition next-sweep feature, not a pre-fabrication
feature. Train/test separation must still hold out whole physical devices.
"""
from collections import defaultdict
from dataclasses import dataclass
from typing import Iterable, Literal

HistoryStatus = Literal[
    "available",
    "first_sweep",
    "missing_predecessor",
    "ambiguous_predecessor",
    "uncertain_order",
    "not_yet_completed",
    "missing_endpoint",
]


@dataclass(frozen=True)
class CompletedSweep:
    device_id: str
    ordinal: int
    completed_at_tick: int | None
    signed_endpoint_bin: int | None
    clock_id: str = "shared"


@dataclass(frozen=True)
class ProspectiveSweep:
    device_id: str
    ordinal: int
    starts_at_tick: int | None
    clock_id: str = "shared"


@dataclass(frozen=True)
class PreviousSweepFeature:
    status: HistoryStatus
    signed_endpoint_bin: int | None = None


def _key(device_id: str, ordinal: int) -> tuple[str, int]:
    if type(device_id) is not str or not device_id.strip():
        raise ValueError("a nonempty physical device ID is required")
    if type(ordinal) is not int or ordinal < 1:
        raise ValueError("sweep ordinal must be a positive integer")
    return device_id, ordinal


def previous_sweep_features(
    completed: Iterable[CompletedSweep], queries: Iterable[ProspectiveSweep]
) -> list[PreviousSweepFeature]:
    """Return one history status/value per query, in the input query order.

    Physical IDs are exact identifiers, not normalized names. Ordinal 1
    always has no predecessor. Do not bridge gaps or choose between duplicate
    predecessor records observable before forecast time. Times are exact
    integer ticks from a common instrument clock/epoch; use a distinct clock
    ID per incomparable epoch. Missing/invalid times, clock mismatch, and
    tied times do not establish precedence. A predecessor's outcome is read
    only after the temporal gate. Use only the optional endpoint value as a
    model input; status subtypes are audit diagnostics and retrospective
    differences between them are not necessarily known to a live caller.
    """
    index: dict[tuple[str, int], list[CompletedSweep]] = defaultdict(list)
    for row in completed:
        index[_key(row.device_id, row.ordinal)].append(row)

    result: list[PreviousSweepFeature] = []
    for query in queries:
        device, ordinal = _key(query.device_id, query.ordinal)
        key = device, ordinal - 1
        if ordinal == 1:
            feature = PreviousSweepFeature("first_sweep")
        elif key not in index:
            feature = PreviousSweepFeature("missing_predecessor")
        else:
            visible = []
            uncertain_order = False
            for prior in index[key]:
                if (
                    type(prior.completed_at_tick) is not int
                    or type(query.starts_at_tick) is not int
                    or type(prior.clock_id) is not str
                    or type(query.clock_id) is not str
                    or not prior.clock_id.strip()
                    or prior.clock_id != query.clock_id
                    or prior.completed_at_tick == query.starts_at_tick
                ):
                    uncertain_order = True
                elif prior.completed_at_tick < query.starts_at_tick:
                    visible.append(prior)
            if len(visible) > 1:
                feature = PreviousSweepFeature("ambiguous_predecessor")
            elif not visible:
                status = "uncertain_order" if uncertain_order else "not_yet_completed"
                feature = PreviousSweepFeature(status)
            elif type(endpoint := visible[0].signed_endpoint_bin) is not int:
                feature = PreviousSweepFeature("missing_endpoint")
            else:
                feature = PreviousSweepFeature("available", endpoint)
        result.append(feature)
    return result
