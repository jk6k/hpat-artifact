from __future__ import annotations

import json
import pathlib
import subprocess
import sys
from typing import Any

from hpat_eval.p0_contract import MANIFEST_SCHEMA_VERSION, P0_GATE_VERSION


CLAIM_BOUNDARY_NOTE = (
    "Architecture-level or modelled HPAT evidence only. Not fabricated silicon, "
    "not author-measured HPAT edge/mobile deployment, and not measured HPAT speedup."
)


def sha256_file(path: pathlib.Path) -> str | None:
    if not path.exists():
        return None
    import hashlib

    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def write_json(path: pathlib.Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, sort_keys=True)
        f.write("\n")


def command_string(argv: list[str] | None = None) -> str:
    return " ".join(argv or sys.argv)


def source_record(path: pathlib.Path, repo_root: pathlib.Path) -> dict[str, Any]:
    try:
        rel = str(path.relative_to(repo_root))
    except ValueError:
        rel = str(path)
    return {
        "path": rel,
        "sha256": sha256_file(path),
        "exists": path.exists(),
    }


def p0_readiness_record(repo_root: pathlib.Path) -> dict[str, Any]:
    path = repo_root / "tables" / "p0_readiness_summary.json"
    record = source_record(path, repo_root)
    record["overall_g1_ready"] = None
    record["gate_version"] = P0_GATE_VERSION
    if path.exists():
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            record["overall_g1_ready"] = data.get("overall_g1_ready")
            record["schema_version"] = data.get("schema_version")
        except json.JSONDecodeError:
            record["schema_version"] = None
    return record


def figure_sidecar(
    *,
    output_path: pathlib.Path,
    repo_root: pathlib.Path,
    source_paths: list[pathlib.Path],
    evidence_label: str,
    caption: str,
    render_command: str | None = None,
    notes: list[str] | None = None,
) -> pathlib.Path:
    sidecar = output_path.with_suffix(output_path.suffix + ".meta.json")
    payload = {
        "schema_version": MANIFEST_SCHEMA_VERSION,
        "gate_version": P0_GATE_VERSION,
        "figure": source_record(output_path, repo_root),
        "sources": [source_record(path, repo_root) for path in source_paths],
        "render_command": render_command or command_string(),
        "evidence_label": evidence_label,
        "evidence_tier": evidence_label,
        "p0_readiness": p0_readiness_record(repo_root),
        "caption": caption,
        "claim_boundary": CLAIM_BOUNDARY_NOTE,
        "claim_boundary_note": CLAIM_BOUNDARY_NOTE,
        "notes": notes or [],
    }
    write_json(sidecar, payload)
    return sidecar


def copy_to(path: pathlib.Path, target: pathlib.Path) -> pathlib.Path:
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(path.read_bytes())
    return target


def maybe_caffeinate_prefix(is_long_run: bool) -> list[str]:
    if not is_long_run:
        return []
    try:
        proc = subprocess.run(["command", "-v", "caffeinate"], text=True, capture_output=True, shell=True)
        if proc.returncode == 0:
            return ["caffeinate", "-dimsu"]
    except Exception:
        pass
    return []
