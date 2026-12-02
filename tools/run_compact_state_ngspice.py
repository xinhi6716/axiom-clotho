"""Run the synthetic compact-state fixture in native ngspice and check its raw grid."""

from __future__ import annotations

import argparse
import csv
from fractions import Fraction
import json
from pathlib import Path
import shutil
import subprocess
import tempfile

from check_compact_state_reference import G0, G1, PWL, TAU, compare

# Limit the runner to a fixed, reproducible step-refinement grid.
STEPS = (2e-6, 1e-6, .5e-6)


def netlist(step: float) -> str:
    knot_text = " ".join(f"{t:.12g} {v:.12g}" for t, v in PWL)
    return f"""Synthetic first-order compact reference, native ngspice
Vdrive p 0 PWL({knot_text})
Rstate p x {TAU / 1e-9:.12g}
Cstate x 0 1n
Eport d 0 p 0 1
Bdevice d 0 I=V(d)*({G0:.12g}+{G1:.12g}*V(x))
.options reltol=1e-8 abstol=1e-12 vntol=1e-10
.tran 5u {PWL[-1][0]:.12g} 0 {step:.12g}
.control
set numdgt=17
set wr_singlescale
set wr_vecnames
run
let idev = -i(eport)
wrdata native.txt v(d) v(x) idev
quit
.endc
.end
"""


def transcode(source: Path, output: Path) -> None:
    """Preserve all reported decimal tokens; strict header checks prevent swaps."""
    with source.open(encoding="ascii") as reader, output.open(
        "w", encoding="ascii", newline=""
    ) as writer:
        if reader.readline().split() != ["time", "v(d)", "v(x)", "idev"]:
            raise ValueError("expected ngspice time, v(d), v(x), idev with one common scale")
        out = csv.writer(writer)
        out.writerow(("time_s", "drive_v", "state_v", "current_a"))
        for number, line in enumerate(reader, 2):
            fields = line.split()
            if len(fields) != 4:
                raise ValueError(f"native.txt line {number}: expected four columns")
            out.writerow(fields)


def run(binary: str) -> dict:
    # Resolve a relative --ngspice before entering per-case temp directories.
    resolved = shutil.which(binary)
    if resolved is None:
        raise ValueError("ngspice binary not found; provide --ngspice")
    exe = str(Path(resolved).resolve())
    version = subprocess.run([exe, "--version"], capture_output=True, text=True,
                             timeout=15, check=True).stdout
    version_line = next((line.strip(" *") for line in version.splitlines()
                         if "ngspice-" in line.lower()), None)
    if version_line is None:
        raise ValueError("executable did not report an ngspice version")
    reports = []
    with tempfile.TemporaryDirectory(prefix="clotho-native-state-") as tmp:
        for n, step in enumerate(STEPS):
            case = Path(tmp) / str(n)
            case.mkdir()
            (case / "fixture.cir").write_text(netlist(step), encoding="ascii")
            done = subprocess.run([exe, "-n", "-b", "fixture.cir"], cwd=case,
                                  capture_output=True, text=True, timeout=30)
            if done.returncode:
                raise ValueError(f"ngspice exit {done.returncode} at TMAX={step:g}: "
                                 f"{done.stderr.strip()[-300:]}")
            normalized = case / "normalized.csv"
            transcode(case / "native.txt", normalized)
            report = compare(normalized, 1e-5, 1e-8, Fraction("5e-6"), True)
            reports.append({"tmax_s": step, **report})
    return {"backend": "native-ngspice-rc", "ngspice": version_line, "cases": reports,
            "passed": all(r["passed"] for r in reports)}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ngspice", default="ngspice", help="ngspice binary name or path")
    args = parser.parse_args()
    try:
        output = run(args.ngspice)
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        parser.exit(2, f"native fixture failed: {exc}\n")
    print(json.dumps(output, indent=2, allow_nan=False))
    return 0 if output["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
