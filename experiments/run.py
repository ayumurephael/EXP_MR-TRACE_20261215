"""Run the archived scripts with an explicit workspace and flat import aliases.

Examples (from the repository root)
    python experiments/run.py --list
    python experiments/run.py audit
    python experiments/run.py --workspace /scratch/trace branch_dump smoke
"""
import argparse
import os
from pathlib import Path
import runpy
import sys

ROOT = Path(__file__).resolve().parent
DEFAULT = ROOT.parent / "results" / "snapshot"


def modules():
    result = {}
    for path in sorted(ROOT.glob("*/*.py")):
        if path.name.startswith("_") or path.parent.name.startswith("."):
            continue
        if path.stem in result:
            raise SystemExit(f"Ambiguous module name: {path} / {result[path.stem]}")
        result[path.stem] = path
    return result


def main():
    available = modules()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--workspace", type=Path, default=DEFAULT, help="Results and inputs directory")
    parser.add_argument("--list", action="store_true", help="List script names and library modules")
    parser.add_argument("command", nargs="?", help="Script name without .py, or study for the historical fusion report")
    parser.add_argument("arguments", nargs=argparse.REMAINDER, help="Arguments passed unchanged to the script")
    args = parser.parse_args()
    if args.list:
        for folder in sorted({p.parent for p in available.values()}):
            print(f"{folder.name:<14}", " ".join(k for k,p in available.items() if p.parent == folder))
        print("shortcut       study (report.study)")
        return
    if args.command not in available and args.command != "study":
        parser.error("Select a known module with --list")
    workspace = args.workspace.expanduser().resolve()
    if not workspace.is_dir():
        parser.error(f"Create the workspace first or supply --workspace. Missing {workspace}")
    if not __debug__:
        parser.error("Disable Python optimization. The original protocols rely on assertions.")
    search = sorted({str(p.parent) for p in available.values()})
    sys.path[:0] = search
    # Preserve import paths even for child processes launched by the suite queues.
    prior = os.environ.get("PYTHONPATH", "").split(os.pathsep)
    os.environ["PYTHONPATH"] = os.pathsep.join(search + [str(Path(p).resolve()) for p in prior if p])
    os.environ["MRTRACE_ROOT"] = str(workspace)
    os.chdir(workspace)
    sys.argv = [args.command, *args.arguments]
    if args.command == "study":
        import report
        report.study()
    else:
        runpy.run_module(args.command, run_name="__main__", alter_sys=True)


if __name__ == "__main__":
    main()
