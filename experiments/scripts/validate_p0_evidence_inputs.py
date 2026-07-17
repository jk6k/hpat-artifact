from __future__ import annotations

import argparse
import json
import pathlib
from typing import Any

from _common import base_manifest, ensure_dir, load_json, relative, sha256_file, write_json
from hpat_eval.p0_contract import (
    P0_EVIDENCE_PACKAGE_SCHEMA_VERSION,
    P0_GATE_VERSION,
    P0_PACKAGE_KINDS,
    P0_PROMOTION_REQUIREMENTS,
    validate_evidence_package,
)


def _resolve_package_path(manifest_path: pathlib.Path, file_ref: str) -> pathlib.Path:
    candidate = pathlib.Path(file_ref)
    if candidate.is_absolute():
        return candidate
    return manifest_path.parent / candidate


def _file_errors(manifest_path: pathlib.Path, payload: dict[str, Any]) -> list[str]:
    errors: list[str] = []
    files = payload.get("files", [])
    hashes = payload.get("hashes", {})
    if not isinstance(files, list) or not isinstance(hashes, dict):
        return errors
    for file_ref in files:
        file_key = str(file_ref)
        path = _resolve_package_path(manifest_path, file_key)
        if not path.exists():
            errors.append(f"referenced file does not exist: {file_key}")
            continue
        expected_hash = str(hashes.get(file_key, "")).strip()
        actual_hash = sha256_file(path)
        if not expected_hash:
            errors.append(f"missing hash for file: {file_key}")
        elif actual_hash != expected_hash:
            errors.append(f"sha256 mismatch for file: {file_key}")
    return errors


def run(kind: str, input_manifest: pathlib.Path, output_dir: pathlib.Path) -> dict[str, pathlib.Path]:
    ensure_dir(output_dir)
    manifest_path = output_dir / "p0_evidence_input_validation_manifest.json"
    validation = base_manifest("p0_evidence_input_validation", "P0 external evidence package validation")
    if not input_manifest.exists():
        status = "blocked"
        errors = [f"input manifest does not exist: {input_manifest}"]
        payload: dict[str, Any] = {}
    else:
        try:
            payload = load_json(input_manifest)
            status, errors = validate_evidence_package(kind, payload)
            errors.extend(_file_errors(input_manifest, payload))
            status = "ok" if not errors else "blocked"
        except json.JSONDecodeError as exc:
            payload = {}
            status = "blocked"
            errors = [f"input manifest is not valid JSON: {exc}"]

    experiment = P0_PACKAGE_KINDS.get(kind, "")
    validation.update(
        {
            "status": status,
            "kind": kind,
            "expected_schema_version": P0_EVIDENCE_PACKAGE_SCHEMA_VERSION,
            "gate_version": P0_GATE_VERSION,
            "input_manifest": relative(input_manifest),
            "input_manifest_sha256": sha256_file(input_manifest) if input_manifest.exists() else None,
            "experiment": experiment,
            "claim_eligible": status == "ok",
            "errors": errors,
            "blocked_reason": "; ".join(errors) if errors else "",
            "package_claim_scope": payload.get("claim_scope", ""),
            "promotion_requirements": P0_PROMOTION_REQUIREMENTS.get(experiment, []),
            "outputs": [relative(manifest_path)],
            "promotion_note": (
                "Validation only checks package completeness and hashes. Downstream experiment scripts still "
                "must enforce their own schema and claim gates before producing paper-facing evidence."
            ),
            "caffeinate_used": False,
            "caffeinate_reason": "Not used; this is a short evidence-package validation.",
        }
    )
    write_json(manifest_path, validation)
    return {"manifest": manifest_path}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--kind", required=True, choices=sorted(P0_PACKAGE_KINDS))
    parser.add_argument("--input-manifest", required=True)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()
    outputs = run(args.kind, pathlib.Path(args.input_manifest), pathlib.Path(args.output_dir))
    print(json.dumps({k: relative(v) for k, v in outputs.items()}, indent=2))


if __name__ == "__main__":
    main()
