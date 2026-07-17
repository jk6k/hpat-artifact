from __future__ import annotations

import csv
import datetime as _dt
import hashlib
import importlib.util
import json
import os
import pathlib
import platform
import subprocess
import sys
from typing import Any


SCRIPT_DIR = pathlib.Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[1]
SRC_DIR = REPO_ROOT / "experiments" / "src"
DEFAULT_CONFIG = REPO_ROOT / "experiments" / "config" / "hpat_experiment_config.json"
PROJECT_TABLES_DIR = REPO_ROOT / "tables"

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from hpat_eval.p0_contract import MANIFEST_SCHEMA_VERSION, P0_GATE_VERSION


def utc_now() -> str:
    return _dt.datetime.now(_dt.UTC).isoformat(timespec="seconds")


def run_id() -> str:
    return _dt.datetime.now().strftime("run_%Y%m%d_%H%M%S")


def ensure_dir(path: pathlib.Path) -> pathlib.Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def project_writes_enabled() -> bool:
    """Return whether repository-facing tables may be updated.

    Project promotion is deliberately opt-in.  A normal experiment invocation
    must remain output-directory isolated; only the exact value ``1`` grants
    permission to update ``<repo>/tables``.
    """

    return os.environ.get("HPAT_WRITE_PROJECT_TABLES", "").strip() == "1"


def is_project_table_path(path: pathlib.Path) -> bool:
    try:
        resolved = path.resolve()
        root = PROJECT_TABLES_DIR.resolve()
        return resolved == root or root in resolved.parents
    except FileNotFoundError:
        try:
            return path.absolute().is_relative_to(PROJECT_TABLES_DIR.absolute())
        except ValueError:
            return False


def project_write_skipped(path: pathlib.Path) -> bool:
    return is_project_table_path(path) and not project_writes_enabled()


def load_json(path: pathlib.Path = DEFAULT_CONFIG) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def write_json(path: pathlib.Path, payload: dict[str, Any]) -> None:
    if project_write_skipped(path):
        return
    ensure_dir(path.parent)
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, sort_keys=True)
        f.write("\n")


def read_csv(path: pathlib.Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path: pathlib.Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    if project_write_skipped(path):
        return
    ensure_dir(path.parent)
    with path.open("w", encoding="utf-8", newline="") as f:
        # Keep repository-facing artifacts byte-stable across macOS, Linux, and
        # Windows.  The default csv dialect emits CRLF regardless of host,
        # which previously made hashes depend on which helper produced a table.
        writer = csv.DictWriter(f, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def write_text(path: pathlib.Path, text: str) -> None:
    if project_write_skipped(path):
        return
    ensure_dir(path.parent)
    path.write_text(text, encoding="utf-8")


def sha256_file(path: pathlib.Path) -> str | None:
    if not path.exists():
        return None
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def import_status(names: list[str]) -> dict[str, dict[str, Any]]:
    status: dict[str, dict[str, Any]] = {}
    for name in names:
        spec = importlib.util.find_spec(name)
        origin: str | None = None
        if spec and getattr(spec, "origin", None):
            origin_path = pathlib.Path(str(spec.origin))
            try:
                origin = str(origin_path.resolve().relative_to(REPO_ROOT.resolve()))
            except (OSError, ValueError):
                origin = origin_path.name
        status[name] = {
            "available": spec is not None,
            "origin": origin,
        }
    return status


def git_short_status() -> str:
    try:
        proc = subprocess.run(
            ["git", "status", "--short", "--untracked-files=no"],
            cwd=REPO_ROOT,
            check=False,
            text=True,
            capture_output=True,
        )
        return proc.stdout.strip()
    except Exception as exc:  # pragma: no cover - diagnostic only
        return f"git status unavailable: {exc}"


def base_manifest(name: str, evidence_label: str, command: list[str] | None = None) -> dict[str, Any]:
    recorded_command = list(command or sys.argv)
    if recorded_command:
        first = pathlib.Path(recorded_command[0])
        try:
            recorded_command[0] = str(first.resolve().relative_to(REPO_ROOT.resolve()))
        except (OSError, ValueError):
            # A Python executable outside the checkout is useful only by name;
            # recording its absolute path leaks the local account/workspace.
            recorded_command[0] = first.name
    return {
        "name": name,
        "schema_version": MANIFEST_SCHEMA_VERSION,
        "gate_version": P0_GATE_VERSION,
        "created_utc": utc_now(),
        "evidence_label": evidence_label,
        "cwd": ".",
        "command": recorded_command,
        "python": {
            "executable": pathlib.Path(sys.executable).name,
            "version": sys.version,
        },
        "platform": {
            "system": platform.system(),
            "release": platform.release(),
            "machine": platform.machine(),
            "platform": platform.platform(),
        },
        "git_status_tracked_only": git_short_status(),
        "claim_boundary": (
            "Not fabricated silicon, not author-measured HPAT edge deployment, "
            "and not final calibrated energy unless separately promoted."
        ),
    }


def relative(path: pathlib.Path) -> str:
    try:
        return str(path.relative_to(REPO_ROOT))
    except ValueError:
        return str(path)
