"""Replay inverse I–V curvature on matched currents with known synthetic paths."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
import shutil
import subprocess
import tempfile


CURRENTS = (25e-6, 50e-6, 75e-6)
V_TOL = 2e-9
I_TOL = 2e-14
PATHS = (("short", 100, 0, 0), ("long_offset", 2000, .003, 0),
         ("quadratic_control", 2000, .003, 5e6))


def contrast(points: list[float]) -> float:
    return math.fsum((points[0], -2 * points[1], points[2]))


def parse_result(path: Path) -> tuple[list[float], list[float]]:
    with path.open(encoding="ascii", newline="") as f:
        rows = list(csv.reader(f, delimiter=" ", skipinitialspace=True))
    rows = [[x for x in row if x] for row in rows]
    if len(rows) != 4 or rows[0] != ["i-sweep", "i(Vsense)", "v(t)", "v(d)"]:
        raise ValueError("expected the declared matching current and voltage vectors")
    terminal, device = [], []
    for expected, row in zip(CURRENTS, rows[1:]):
        if len(row) != 4:
            raise ValueError("unexpected number of result components")
        scale, measured, vt, vd = map(float, row)
        if not all(math.isfinite(x) for x in (scale, measured, vt, vd)):
            raise ValueError("non-finite result component")
        if abs(scale-expected) > I_TOL or abs(measured-expected) > I_TOL:
            raise ValueError("unmatched current coordinate")
        terminal.append(vt)
        device.append(vd)
    return terminal, device


def deck(resistance: int, offset: float, quadratic: float) -> str:
    return f"""Synthetic inverse I V path control
Iprobe 0 t 0
Rpath t r {resistance}
Voffset r u {offset:.12g}
Bnl u d V={{{quadratic:.12g}*i(Vsense)*i(Vsense)}}
Bdevice d n V={{0.30*ln(i(Vsense)/0.0001+sqrt(1+(i(Vsense)/0.0001)^2))}}
Vsense n 0 0
.dc Iprobe 25u 75u 25u
.control
run
set numdgt=17
set wr_singlescale
set wr_vecnames
wrdata result.txt i(Vsense) v(t) v(d)
quit
.endc
.end
"""


def run(binary: str) -> dict:
    simulator = shutil.which(binary)
    if not simulator:
        raise ValueError(f"ngspice executable not found: {binary}")
    simulator = str(Path(simulator).resolve())
    version = subprocess.run([simulator, "--version"], capture_output=True, text=True,
                             timeout=15, check=True).stdout
    banner = next((line.strip(" *") for line in version.splitlines() if "ngspice-" in line.lower()), None)
    if banner is None:
        raise ValueError("simulator did not report an ngspice version")
    results = {}
    reference = [.3 * math.asinh(i / 1e-4) for i in CURRENTS]
    with tempfile.TemporaryDirectory(prefix="clotho-inverse-iv-") as d:
        for name, resistance, offset, quadratic in PATHS:
            case = Path(d) / name
            case.mkdir()
            (case / "case.cir").write_text(deck(resistance, offset, quadratic), encoding="ascii")
            cmd = subprocess.run([simulator, "-n", "-b", "case.cir"], cwd=case, capture_output=True,
                                 text=True, timeout=25)
            if cmd.returncode != 0:
                raise ValueError(f"{name}: ngspice exited {cmd.returncode}")
            terminal, device = parse_result(case / "result.txt")
            expected = [x + resistance*i + offset + quadratic*i*i for i, x in zip(CURRENTS, reference)]
            passed = all(abs(a-b) <= V_TOL for got, want in ((terminal, expected), (device, reference))
                         for a, b in zip(got, want))
            results[name] = {"terminal_v": terminal, "intrinsic_v": device,
                             "terminal_contrast_v": contrast(terminal),
                             "intrinsic_contrast_v": contrast(device), "points_passed": passed}
    fixed = results["short"]["terminal_contrast_v"]
    affine_shift = results["long_offset"]["terminal_contrast_v"] - fixed
    nonlinear_shift = results["quadratic_control"]["terminal_contrast_v"] - fixed
    expected_nonlinear = 2 * PATHS[-1][-1] * (CURRENTS[1] - CURRENTS[0])**2
    pair_tolerance = 8 * V_TOL  # Per-point bounds for two [1,-2,1] contrasts.
    detects = abs(nonlinear_shift) > pair_tolerance and abs(nonlinear_shift-expected_nonlinear) <= pair_tolerance
    return {"synthetic": True, "ngspice": banner, "current_a": list(CURRENTS),
            "per_point_voltage_tolerance_v": V_TOL, "paired_contrast_tolerance_v": pair_tolerance,
            "cases": results, "affine_contrast_shift_v": affine_shift,
            "quadratic_contrast_shift_v": nonlinear_shift, "quadratic_detected": detects,
            "passed": all(x["points_passed"] for x in results.values()) and
                      abs(affine_shift) <= pair_tolerance and detects}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ngspice", default="ngspice", help="existing simulator executable")
    args = parser.parse_args()
    try:
        result = run(args.ngspice)
        print(json.dumps(result, indent=2, allow_nan=False))
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        parser.exit(2, f"inverse I–V fixture failed: {exc}\n")
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
