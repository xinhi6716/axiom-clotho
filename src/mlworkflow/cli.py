"""Axiom Clotho: local measurement-to-regression workflows and calculator core.

Workflow help, component inspection and measurement extraction need no ML import.
General tabular help and version need no ML import; tabular fitting needs the existing ML dependencies.
Metadata-only plan-group-forward-windows and its help use only the Python standard library.
Extraction and prediction algorithms remain the pinned upstream components, not rewrites.
"""
import argparse
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

from . import __version__
from .components import ComponentError, RESOURCE_ROOT, verify_components


class WorkflowArgumentError(ComponentError):
    """Static parser guidance, never argparse's potentially private message."""

    def __init__(self, usage, help_command, *, duplicate_option=None):
        super().__init__("invalid workflow arguments")
        self.usage = usage
        self.help_command = help_command
        self.duplicate_option = duplicate_option


class DemoOutputError(ComponentError):
    """Static demo preflight guidance; never include a supplied path or OSError."""


class Parser(argparse.ArgumentParser):
    def __init__(self, *args, **kwargs):
        # A unique prefix is not an explicit workflow option or opt-in.
        # Do not let a guessed flag start a stage or silently change its inputs.
        super().__init__(*args, allow_abbrev=False, **kwargs)

    def error(self, message):
        # argparse's message can include supplied values, paths and unknown
        # options. Only show our declared syntax and a static command name.
        raise WorkflowArgumentError(self.format_usage(), self.prog + " --help")


class StoreOnce(argparse.Action):
    """Treat repeated occurrences as ambiguity, not as last-wins overrides."""

    def __init__(self, option_strings, dest, **kwargs):
        super().__init__(option_strings, dest, default=argparse.SUPPRESS, **kwargs)

    def __call__(self, parser, namespace, values, option_string=None):
        if hasattr(namespace, self.dest):
            # Report the canonical, parser-defined option, never a supplied
            # token (which could be an abbreviation) or either supplied value.
            raise WorkflowArgumentError(parser.format_usage(), parser.prog + " --help",
                                        duplicate_option=self.option_strings[0])
        setattr(namespace, self.dest, self.const if self.nargs == 0 else values)


def run_features(arguments):
    """Check exact CLI spellings, then delegate all measurement interpretation."""
    # Match the pinned extractor's public option names, not its input
    # semantics. Keep choices, data rules and the public help in the child.
    # Its argparse otherwise accepts a shortened mandatory opt-in, and
    # repeats silently choose the last output, input or bracket value.
    parser = Parser(prog="clotho features", add_help=False)
    parser.add_argument("-h", "--help", action=StoreOnce, nargs=0, const=True)
    for option in ("--input-dir", "--output-dir", "--max-bracket-span-V", "--feature-row-unit"):
        parser.add_argument(option, action=StoreOnce)
    parser.add_argument("--accept-measurement-assumptions", action=StoreOnce, nargs=0, const=True)
    parser.parse_args(arguments)
    verify_components()
    script = RESOURCE_ROOT / "semiconductor/examples/measurement-to-features/build_features.py"
    # -S alone still searches the caller's PYTHONPATH. The extractor loads
    # its pinned sibling tools by absolute path, so no ambient Python paths,
    # site hooks or Python environment settings are needed by this child.
    # Use -B explicitly: isolated mode ignores PYTHONDONTWRITEBYTECODE.
    return subprocess.run([sys.executable, "-I", "-S", "-B", str(script), *arguments],
                          check=False).returncode


def _snapshot_calculator(destination):
    """Stage existing installed Python source for the unchanged legacy runner.

    No installation, network, executable model, or independently forked algorithm.
    The legacy runner needs a source-shaped tree for subprocesses and hashes.
    find_spec on this top-level package does not execute groupbench/__init__.py.
    """
    spec = importlib.util.find_spec("groupbench")
    if spec is None or spec.origin is None:
        raise ComponentError("the calculator Python source is unavailable in this distribution")
    source = Path(spec.origin).parent
    files = sorted(source.rglob("*.py"))
    if not files or not (source / "model.py").is_file():
        raise ComponentError("the calculator Python source is unavailable in this distribution")
    shutil.copytree(RESOURCE_ROOT / "calculator", destination)
    for path in files:
        target = destination / "src/groupbench" / path.relative_to(source)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(path.read_bytes())


def run_demo(arguments):
    parser = Parser(prog="clotho demo", description="Entirely invented software example, not scientific validation.")
    parser.add_argument("--output-dir", action=StoreOnce, required=True,
                        help="Fresh directory with an existing parent; no overwrite or automatic parent creation")
    parser.add_argument("--run-invented-example", action=StoreOnce, nargs=0, const=True, required=True)
    args = parser.parse_args(arguments)
    output = Path(args.output_dir).absolute()
    if os.path.lexists(output):
        raise DemoOutputError("demo output already exists; choose a fresh --output-dir. "
                              "Existing files and directories are not overwritten.")
    if not output.parent.is_dir():
        raise DemoOutputError("demo requires an existing parent directory; check the parent "
                              "of --output-dir or choose another destination. Missing parents "
                              "are not created automatically.")
    verify_components()
    with tempfile.TemporaryDirectory(prefix="ml-workflow-") as directory:
        calculator = Path(directory) / "calculator"
        _snapshot_calculator(calculator)
        # The walkthrough host needs only the stdlib. Its nested processes
        # retain normal installed dependency discovery and explicitly select
        # the staged calculator source. Do not inherit shell layout overrides
        # into those processes after this isolated interpreter starts.
        command = [sys.executable, "-I", "-S", "-B",
                   str(calculator / "examples/semiconductor-heldout-walkthrough/run.py"),
                   "--semiconductor-source", str(RESOURCE_ROOT / "semiconductor"),
                   "--calculator-source", str(calculator), "--output-dir", str(output),
                   "--run-invented-example"]
        env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
        for key in ("PYTHONHOME", "PYTHONPATH"):
            env.pop(key, None)
        return subprocess.run(command, env=env, check=False).returncode


def main(argv=None):
    arguments = list(sys.argv[1:] if argv is None else argv)
    try:
        if arguments and arguments[0] == "tabular":
            try:
                from groupbench.cli import main as calculator_main
                return calculator_main(arguments[1:])
            except ImportError:
                # ImportError text can expose environment paths and package data.
                # Do not install, guess a package name or rewrite the delegated parser.
                print("error: the tabular calculator or its existing ML dependencies are unavailable; "
                      "check the current Python environment and complete distribution. "
                      "Use `clotho --help` for dependency-free workflow navigation.", file=sys.stderr)
                return 2
        if arguments and arguments[0] == "init":
            return init_main(arguments[1:])
        if arguments and arguments[0] in ("prepare", "plan", "run", "score"):
            return regression_main(arguments)
        # Validate option spellings before delegating the feature contract.
        if arguments and arguments[0] == "features":
            return run_features(arguments[1:])
        if arguments and arguments[0] == "demo":
            return run_demo(arguments[1:])
        parser = Parser(prog="clotho", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
                        epilog="""Commands (each supports --help):
  init        Create blank RRAM/FET inputs; no fitting (0.3.0b4; not in frozen b3).
  prepare     Validate measurements, partitions and training-only targets.
  plan        Preview grouped splits and fit counts; do not fit.
  run         Fit the existing grouped models and save future predictions.
  score       Evaluate saved predictions against later outcomes; no new fits.
  tabular     Use the existing grouped tabular calculator.
  features    Use the existing standalone RRAM feature extractor.
  demo        Run a separate, wholly invented semiconductor example.
  components  Verify and print pinned component identities.

For your measurements: clotho init --workflow rram --out my-measurements
For FET:               clotho init --workflow fet --out my-transfer-data
Init writes header-only CSVs and an intentionally incomplete configuration.
Read the generated README.md before filling your own measurements and choices.""")
        parser.add_argument("--version", action="version", version=f"Axiom Clotho {__version__}; RRAM measurement-regression-v1; FET measurement-regression-v2")
        parser.add_argument("command", nargs="?", choices=("components",),
                            help="verify and print pinned component identities")
        args = parser.parse_args(arguments)
        if args.command == "components":
            print(json.dumps(verify_components(), indent=2, sort_keys=True))
        else:
            parser.print_help()
        return 0
    except DemoOutputError as error:
        print("error: " + str(error), file=sys.stderr)
        return 2
    except WorkflowArgumentError as error:
        print(error.usage, end="", file=sys.stderr)
        reason = ("option " + error.duplicate_option + " must be supplied at most once"
                  if error.duplicate_option else "invalid workflow arguments")
        print("error: " + reason + "; use `" + error.help_command +
              "` for supported commands and options. Supplied values are not echoed.", file=sys.stderr)
        return 2
    except (ComponentError, OSError):
        print("error: workflow arguments, local resources or output are unavailable; use --help and a complete distribution", file=sys.stderr)
        return 2


def init_main(arguments):
    from .contracts import WorkflowError
    from .scaffold import initialize
    parser = Parser(prog="clotho init",
                    description="Create blank RRAM or FET input files, not invented measurements. "
                                "Included in 0.3.0b4; not in the frozen 0.3.0b3 wheel. "
                                "No fitting, extraction, download or upload.")
    parser.add_argument("--workflow", action=StoreOnce, required=True, choices=("rram", "fet"),
                        help="choose the existing measurement contract explicitly")
    parser.add_argument("--out", action=StoreOnce, required=True,
                        help="fresh directory with an existing parent; rejects pre-existing outputs and symlink path components")
    args = parser.parse_args(arguments)
    try:
        initialize(args.workflow, args.out)
    except WorkflowError as error:
        print("error: " + str(error), file=sys.stderr)
        return 2
    except OSError:
        print("error: init could not finish local writes; a partial directory may remain. "
              "Do not use it; retry with a fresh output directory.", file=sys.stderr)
        return 2
    print("Blank " + args.workflow.upper() + " input scaffold created, not ready to prepare. "
          "Open README.md in the new directory; fill your measurements and explicit choices. "
          "No models were fitted.")
    return 0


def regression_main(arguments):
    from . import regression
    from .contracts import WorkflowError
    parser = Parser(prog="clotho " + arguments[0], description="Axiom Clotho: explicit device joins, grouped regression and separate saved scoring.")
    command = arguments[0]
    if command == "prepare":
        parser.add_argument("--input-dir", action=StoreOnce, required=True)
        parser.add_argument("--partitions", action=StoreOnce, required=True)
        parser.add_argument("--training-targets", action=StoreOnce, required=True)
        parser.add_argument("--config", action=StoreOnce, required=True)
    elif command in ("plan", "run"):
        parser.add_argument("--prepared", action=StoreOnce, required=True)
        if command == "plan":
            parser.add_argument("--budget-summary", action=StoreOnce, nargs=0, const=True,
                                help="Print fit-count JSON only, including above max_fits (exit 2); no fitting, writes or cap changes")
        else:
            parser.add_argument("--expected-prepared-receipt-sha256", action=StoreOnce, metavar="HEX",
                                help="Require the prepared receipt SHA-256 from a trusted saved full plan before fitting")
    else:
        parser.add_argument("--run-dir", action=StoreOnce, required=True)
        parser.add_argument("--outcomes", action=StoreOnce, required=True)
    if command != "plan":
        parser.add_argument("--output-dir", action=StoreOnce, required=True)
    args = parser.parse_args(arguments[1:])
    try:
        if command == "prepare":
            regression.prepare(args.input_dir, args.partitions, args.training_targets, args.config, args.output_dir)
        elif command == "plan":
            if getattr(args, "budget_summary", False):
                summary = regression.budget_summary(args.prepared)
                print(json.dumps(summary, indent=2, sort_keys=True, allow_nan=False))
                return 0 if summary["within_budget"] else 2
            print(json.dumps(regression.plan(args.prepared), indent=2, sort_keys=True, allow_nan=False))
            return 0
        elif command == "run":
            regression.run(args.prepared, args.output_dir,
                           expected_prepared_receipt_sha256=getattr(args, "expected_prepared_receipt_sha256", None))
        else:
            regression.score(args.run_dir, args.outcomes, args.output_dir)
        print("Completed " + command + ". Keep the complete bundle together; checksums are not scientific validation.")
        return 0
    except WorkflowError as error:
        print("error: " + str(error), file=sys.stderr)
        return 2
    except (OSError, ImportError):
        print("error: local I/O or existing ML dependencies are unavailable; incomplete bundles are not usable", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
