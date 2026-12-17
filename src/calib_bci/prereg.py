"""PREREGISTRATION.md is the only source of thresholds, and the gate for held-out data."""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
PREREG = ROOT / "PREREGISTRATION.md"


class NotFrozenError(RuntimeError):
    pass


def read(path: Path = PREREG) -> dict:
    block = re.search(r"```yaml\n(.*?)```", path.read_text(), re.S)
    if not block:
        raise ValueError(f"{path} has no yaml block")
    return yaml.safe_load(block.group(1))


def _git(*args: str, cwd: Path) -> str:
    return subprocess.run(
        ["git", *args], cwd=cwd, capture_output=True, text=True, check=False
    ).stdout.strip()


def require_frozen(path: Path = PREREG) -> str:
    """Return the commit that froze the file, or refuse."""
    if read(path).get("status") != "frozen":
        raise NotFrozenError(
            "Held-out evaluation is locked: PREREGISTRATION.md is still a draft. Set the "
            "thresholds on validation sessions, change status to frozen, and commit it."
        )
    if _git("status", "--porcelain", "--", path.name, cwd=path.parent):
        raise NotFrozenError("PREREGISTRATION.md has uncommitted changes. Commit it first.")
    commit = _git("log", "-1", "--format=%H", "--", path.name, cwd=path.parent)
    if not commit:
        raise NotFrozenError("PREREGISTRATION.md is not committed.")
    return commit


def git_commit() -> str:
    sha = _git("rev-parse", "HEAD", cwd=ROOT) or "uncommitted"
    return sha + (
        "-dirty" if _git("status", "--porcelain", "--", "src", "configs", cwd=ROOT) else ""
    )
