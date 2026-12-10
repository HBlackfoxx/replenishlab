"""Local check script: formatting, lint, types and tests (NFR-07, NFR-08).

The repository has no remote, so this script is the continuous integration.
Run it before every commit:

    python scripts/check.py                 all checks on the current interpreter
    python scripts/check.py --fix           let ruff rewrite what it can first
    python scripts/check.py --all-pythons   also run the tests on 3.12, 3.13 and 3.14 (needs uv)
    python scripts/check.py --slow          also run the slow tests (large benchmark instances)

Python 3.12 and 3.13 must pass. 3.14 is tried and allowed to fail. The other
Pythons get the training and server extras too (PyTorch for the processor, from PyPI), so
the tests of the learned policies and of the server run there as well.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
REQUIRED_PYTHONS = ("3.12", "3.13")
OPTIONAL_PYTHONS = ("3.14",)


def run(title: str, command: list[str]) -> bool:
    print(f"\n== {title}: {' '.join(command)}", flush=True)
    return subprocess.run(command, cwd=ROOT, check=False).returncode == 0


def tests_on(version: str) -> bool | None:
    """Run the tests in a throwaway environment for one Python version; None if absent."""
    uv = shutil.which("uv")
    if uv is None:
        print("\n== uv is not installed; cannot test other Python versions")
        return None
    found = subprocess.run(
        [uv, "python", "find", "--no-python-downloads", version],
        cwd=ROOT,
        capture_output=True,
        check=False,
    )
    if found.returncode != 0:
        print(
            f"\n== Python {version} is not installed (install it with: uv python install {version})"
        )
        return None
    command = [uv, "run", "--isolated", "--no-python-downloads", "--python", version]
    extras = ["--extra", "dev", "--extra", "train", "--extra", "serve"]
    return run(f"tests on Python {version}", [*command, *extras, "pytest"])


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--fix", action="store_true", help="let ruff format and fix first")
    parser.add_argument("--all-pythons", action="store_true", help="test on every supported Python")
    parser.add_argument("--slow", action="store_true", help="also run the tests marked slow")
    arguments = parser.parse_args()

    python = [sys.executable, "-m"]
    if arguments.fix:
        run("format", [*python, "ruff", "format", "."])
        run("fix", [*python, "ruff", "check", "--fix", "."])

    results = {
        "format": run("format", [*python, "ruff", "format", "--check", "."]),
        "lint": run("lint", [*python, "ruff", "check", "."]),
        "types": run("types", [*python, "mypy"]),
        "tests": run("tests", [*python, "pytest"]),
    }
    if arguments.slow:
        results["slow tests"] = run("slow tests", [*python, "pytest", "-m", "slow"])
    notes: list[str] = []
    if arguments.all_pythons:
        for version in REQUIRED_PYTHONS:
            results[f"tests on {version}"] = bool(tests_on(version))
        for version in OPTIONAL_PYTHONS:
            outcome = tests_on(version)
            if outcome is not True:
                notes.append(
                    f"tests on {version}: {'failed' if outcome is False else 'not run'} (allowed)"
                )

    print("\n== Summary")
    for name, passed in results.items():
        print(f"  {'ok  ' if passed else 'FAIL'} {name}")
    for note in notes:
        print(f"  note {note}")
    return 0 if all(results.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
