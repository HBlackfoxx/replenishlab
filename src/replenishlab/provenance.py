"""Where an artefact came from: package version and git commit (NFR-01)."""

from __future__ import annotations

import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path

from replenishlab import __version__


@dataclass(frozen=True)
class Provenance:
    """The code that produced an artefact."""

    package_version: str
    git_commit: str | None

    def as_dict(self) -> dict[str, str | None]:
        return asdict(self)

    def describe(self) -> str:
        commit = f", git {self.git_commit[:10]}" if self.git_commit else ""
        return f"replenishlab {self.package_version}{commit}"


def _git_commit() -> str | None:
    """Commit of the source tree the package runs from, or None outside a checkout."""
    source_dir = Path(__file__).resolve().parent
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=source_dir,
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    commit = result.stdout.strip()
    return commit if result.returncode == 0 and commit else None


def current_provenance() -> Provenance:
    return Provenance(package_version=__version__, git_commit=_git_commit())
