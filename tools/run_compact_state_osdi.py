"""Validate a synthetic Verilog-A state model with pinned OSDI 0.3 and ngspice."""

from __future__ import annotations

import argparse
import ctypes
import csv
from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path
import shutil
import subprocess
import tempfile

from check_compact_state_reference import PWL, compare
from run_compact_state_ngspice import STEPS


CORNER_HZ = 1 / (2 * math.pi * 1e-3)
AC_FREQS = (CORNER_HZ / 10, CORNER_HZ, CORNER_HZ * 10)
COMPILER_SHA256 = "b53d76763c04e4af9f392c5503979cd526deb30c2dbd82fedbd54af54cd99074"
MODEL = """`include "e0disc.vams"
module e0 (p,n,x);
inout p,n,x;
electrical p,n,x;
analog begin
  I(x,n) <+ 1.0e-6*(V(x,n)-V(p,n));
  I(x,n) <+ 1.0e-9*ddt(V(x,n));
  I(p,n) <+ V(p,n)*(0.001+0.001*V(x,n));
end
endmodule
"""
DISCIPLINE = """nature Voltage
  units = "V";
  access = V;
  abstol = 1e-10;
endnature
nature Current
  units = "A";
  access = I;
  abstol = 1e-12;
endnature
discipline electrical
  potential Voltage;
  flow Current;
enddiscipline
"""


def executable(binary: str) -> Path:
    value = shutil.which(binary)
    if value is None:
        raise ValueError(f"executable not found: {binary}")
    return Path(value).resolve()


def require(condition: bool, msg: str) -> None:
    if not condition:
        raise ValueError(msg)


def validate_compiler(path: Path) -> None:
    sha = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            sha.update(block)
    require(sha.hexdigest() == COMPILER_SHA256, "OpenVAF-Reloaded executable digest mismatch")


def deck(*, dc: int | None = None, ac: int | None = None, step: float = .5e-6, load: bool = True) -> str:
    require(dc is None or ac is None, "DC and AC cases are mutually exclusive")
    if ac is not None:
        source = f"Vdrive p 0 DC {ac} AC 1"
        analysis = f".ac dec 1 {AC_FREQS[0]:.17g} {AC_FREQS[-1]:.17g}"
    elif dc is None:
        waveform = " ".join(f"{t:.12g} {v:.12g}" for t, v in PWL)
        source = f"Vdrive p 0 DC 0 PWL({waveform})"
        analysis = f".tran 5u {PWL[-1][0]:.12g} 0 {step:.12g}"
    else:
        source = f"Vdrive p 0 DC {dc}"
        analysis = ".op"
    osdi = "pre_osdi e0.osdi" if load else ""
    return f"""Synthetic compact model, OSDI 0.3
{source}
Ne0 p 0 x e0m
.model e0m e0
.options reltol=1e-8 abstol=1e-12 vntol=1e-10
{analysis}
.control
set osdi_enabled
{osdi}
run
let idev = -i(vdrive)
set numdgt=17
set wr_singlescale
set wr_vecnames
wrdata result.txt v(p) v(x) idev
quit
.endc
.end
"""


def rows(source: Path, *, transient: bool) -> list[list[str]]:
    with source.open(encoding="ascii") as stream:
        header = stream.readline().split()
        require(len(header) == 4 and header[1:] == ["v(p)", "v(x)", "idev"]
                and header[0] == ("time" if transient else "p"), "OSDI result header mismatch")
        data = [line.split() for line in stream]
    require(bool(data) and all(len(item) == 4 for item in data), "OSDI result row shape mismatch")
    return data


def read_ac(source: Path, bias: int) -> list[dict]:
    expected_names = ("frequency", "v(p)", "v(p)", "v(x)", "v(x)", "idev", "idev")
    with source.open(encoding="ascii") as stream:
        require(tuple(stream.readline().split()) == expected_names, "OSDI complex AC header mismatch")
        data = [line.split() for line in stream]
    require(len(data) == len(AC_FREQS), "unexpected number of OSDI AC rows")
    report = []
    for target, row in zip(AC_FREQS, data):
        require(len(row) == 7, "OSDI complex AC row shape mismatch")
        frequency, xp, yp, xs, ys, xi, yi = map(float, row)
        require(all(math.isfinite(x) for x in (frequency, xp, yp, xs, ys, xi, yi)),
                "non-finite OSDI complex AC component")
        require(math.isclose(frequency, target, rel_tol=1e-12, abs_tol=0), "unexpected OSDI AC frequency")
        h = 1 / complex(1, 2 * math.pi * frequency * 1e-3)
        admittance = .001 * (1 + bias) + bias * .001 * h
        actual = (complex(xp, yp), complex(xs, ys), complex(xi, yi))
        passed = all(abs(z - ref) <= tol for z, ref, tol in zip(actual, (1, h, admittance),
                                                               (1e-9, 1e-6, 1e-9)))
        report.append({"frequency_hz": frequency, "drive_v": [xp, yp], "state_v": [xs, ys],
                       "admittance_s": [xi, yi], "passed": passed})
    return report


def dc_case(source: Path, v: int) -> dict:
    values = rows(source, transient=False)
    require(len(values) == 1, "expected a single DC row")
    scale, *got = map(float, values[0])
    require(all(math.isfinite(x) for x in (scale, *got)), "non-finite OSDI DC component")
    require(scale == got[0], "DC result scale does not match the reported drive node")
    passed = all(abs(a-b) <= tol for a, b, tol in
                 zip(got, (v, v, .002*v), (1e-5, 1e-5, 1e-8)))
    return {"source_v": v, "drive_v": got[0], "state_v": got[1],
            "current_a": got[2], "passed": passed}


def compile_model(compiler: Path, directory: Path, model: str) -> tuple[tuple[int, int], str]:
    (directory / "e0.va").write_text(model, encoding="ascii")
    (directory / "e0disc.vams").write_text(DISCIPLINE, encoding="ascii")
    build = subprocess.run([compiler, "e0.va"], cwd=directory, capture_output=True, text=True, timeout=90)
    plugin = directory / "e0.osdi"
    require(build.returncode == 0 and plugin.is_file(),
            "Verilog-A compile failure: " + build.stderr.strip()[-250:])
    library = ctypes.CDLL(str(plugin))
    major, minor = (ctypes.c_uint32.in_dll(library, f"OSDI_VERSION_{key}").value
                    for key in ("MAJOR", "MINOR"))
    require((major, minor) == (0, 3), f"compiled library ABI {(major, minor)} is not OSDI 0.3")
    return (major, minor), hashlib.sha256(plugin.read_bytes()).hexdigest()


def run(compiler: str, simulator: str) -> dict:
    ov, ng = executable(compiler), executable(simulator)
    validate_compiler(ov)
    ver = subprocess.run([ng, "--version"], capture_output=True, text=True, timeout=15, check=True)
    version = next((s.strip(" *") for s in ver.stdout.splitlines() if "ngspice-" in s.lower()), None)
    require(version is not None, "simulator did not report an ngspice version")
    with tempfile.TemporaryDirectory(prefix="clotho-osdi-state-") as tmp:
        work = Path(tmp)
        abi, digest = compile_model(ov, work, MODEL)

        def solve(text: str, where: Path = work) -> subprocess.CompletedProcess:
            out = where / "result.txt"
            out.unlink(missing_ok=True)
            (where / "case.cir").write_text(text, encoding="ascii")
            return subprocess.run([ng, "-n", "-b", "case.cir"], cwd=where,
                                  capture_output=True, text=True, timeout=30)

        negative = solve(deck(load=False).replace("\nquit\n", "\n"))
        require(negative.returncode != 0 and not (work / "result.txt").exists() and
                "valid modelname" in (negative.stderr + negative.stdout).lower(),
                "simulator did not reject the missing-load control")
        dc = []
        for v in (0, 1):
            result = solve(deck(dc=v))
            require(result.returncode == 0, f"ngspice DC exit {result.returncode}")
            dc.append(dc_case(work / "result.txt", v))
        ac = []
        for bias in (0, 1):
            result = solve(deck(ac=bias))
            require(result.returncode == 0, f"ngspice AC exit {result.returncode}")
            ac.append({"bias_v": bias, "points": read_ac(work / "result.txt", bias)})
        cases = []
        for step in STEPS:
            result = solve(deck(step=step))
            require(result.returncode == 0, f"ngspice transient exit {result.returncode}")
            normalized = work / "normalized.csv"
            with normalized.open("w", encoding="ascii", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow(("time_s", "drive_v", "state_v", "current_a"))
                writer.writerows(rows(work / "result.txt", transient=True))
            report = compare(normalized, 1e-5, 1e-8, Fraction("5e-6"), True)
            cases.append({"tmax_s": step, **report})
        controls = {}
        for name, removed in (
            ("missing_static", "  I(x,n) <+ 1.0e-6*(V(x,n)-V(p,n));\n"),
            ("missing_dynamic", "  I(x,n) <+ 1.0e-9*ddt(V(x,n));\n"),
        ):
            require(MODEL.count(removed) == 1, f"expected one source contribution for {name}")
            case = work / name
            case.mkdir()
            _, altered = compile_model(ov, case, MODEL.replace(removed, ""))
            require(altered != digest, f"{name} produced the unchanged plugin")
            result = solve(deck(dc=1), case)
            require(result.returncode == 0, f"{name} DC simulator exit {result.returncode}")
            point = dc_case(case / "result.txt", 1)
            control = {"plugin_sha256": altered, "dc": point}
            if name == "missing_static":
                control["passed"] = (not point["passed"] and abs(point["drive_v"] - 1) <= 1e-5
                                     and abs(point["state_v"]) <= 1e-5
                                     and abs(point["current_a"] - .001) <= 1e-8)
            else:
                result = solve(deck(ac=1), case)
                require(result.returncode == 0, f"{name} AC simulator exit {result.returncode}")
                control["ac"] = read_ac(case / "result.txt", 1)
                control["passed"] = point["passed"] and all(
                    not p["passed"] and abs(complex(*p["drive_v"]) - 1) <= 1e-9
                    and abs(complex(*p["state_v"]) - 1) <= 1e-6
                    and abs(complex(*p["admittance_s"]) - .003) <= 1e-9 for p in control["ac"]
                )
            controls[name] = control
    return {"backend": "verilog-a-osdi-ngspice", "ngspice": version,
            "compiler": "OpenVAF-Reloaded f47d557", "osdi_abi": list(abi),
            "plugin_sha256": digest, "missing_load_control": "rejected",
            "dc": dc, "ac": ac, "cases": cases, "stamp_controls": controls,
            "passed": all(x["passed"] for x in dc+cases) and
                      all(point["passed"] for a in ac for point in a["points"]) and
                      all(control["passed"] for control in controls.values())}


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--openvaf", required=True, help="pinned compiler executable path")
    p.add_argument("--ngspice", default="ngspice", help="ngspice executable path")
    args = p.parse_args()
    try:
        output = run(args.openvaf, args.ngspice)
        print(json.dumps(output, indent=2, allow_nan=False))
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        p.exit(2, f"OSDI fixture failed: {exc}\n")
    return 0 if output["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
