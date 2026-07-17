from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import io
import json
import pathlib
import re
import shutil
import subprocess
import sys
import tarfile
from collections import Counter
from typing import Any, Iterable, Mapping

from audit_public_release import DEFAULT_MAX_FILE_BYTES, audit_public_release
from hpat_eval.reproducibility import (
    REFERENCE_COMPARISON_SCHEMA_VERSION,
    canonical_json_bytes,
    canonical_output_record,
    verify_reference_archive,
)


REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
DEFAULT_SPEC = REPO_ROOT / "experiments" / "config" / "release_spec_v1.json"

REPORT_NAMES = {
    "manifest": "release_manifest.json",
    "checksums": "SHA256SUMS",
    "tables": "table_schema_audit.json",
    "claims": "claim_lint.json",
    "anonymity": "anonymity_report.json",
    "reference": "reference_package_audit.json",
    "gate": "gate_summary.json",
}

FORBIDDEN_CLAIM_PHRASES = (
    "validated on silicon",
    "silicon validation",
    "deployed on edge",
    "edge deployment",
    "measured hpat speedup",
    "measured hpat energy",
    "state-of-the-art superiority",
    "full imagenet robustness",
    "full imagenet validation",
    "first silicon",
)

CLAIM_QUALIFIERS = (
    "not ",
    "no ",
    "cannot",
    "does not",
    "do not",
    "must not",
    "outside",
    "blocked",
    "future",
    "context only",
)

TEXT_SUFFIXES = {".bib", ".cff", ".csv", ".json", ".md", ".tex", ".toml", ".txt", ".yaml", ".yml"}
EXCLUDED_LARGE_DIAGNOSTIC_PATTERNS = (
    "raw/*.npz",
    "raw/*logits*",
    "raw/*topk_margin*",
    "**/*.pt",
    "**/*.pth",
    "**/*.bin",
    "**/*.mlmodel",
    "**/*.mlpackage/**",
)

P0_REQUIRED_STATUSES = {
    "P0-E1": "blocked",
    "P0-E2": "blocked",
    "P0-E3": "paper_eligible_with_limitations",
    "P0-E4": "blocked",
}


def _sha256(path: pathlib.Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_json(path: pathlib.Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"Expected a JSON object: {path}")
    return payload


def _write_json(path: pathlib.Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )


def _safe_label(path: pathlib.Path, root: pathlib.Path) -> str:
    try:
        return path.resolve().relative_to(root.resolve()).as_posix()
    except (OSError, ValueError):
        return f"external/{path.name}"


def _copy_file(source: pathlib.Path, destination: pathlib.Path) -> None:
    if source.is_symlink() or not source.is_file():
        raise ValueError(f"Release input is not a regular file: {source}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, destination)


def _release_asset_members(run_dir: pathlib.Path) -> list[str]:
    """Return the sanitized diagnostics allowed in the GitHub Release archive."""

    members: list[str] = []
    for path in sorted(run_dir.rglob("*")):
        if not path.is_file() or path.is_symlink():
            continue
        relative = path.relative_to(run_dir).as_posix()
        pure = pathlib.PurePosixPath(relative)
        if relative.startswith("logs/"):
            continue
        if any(pure.match(pattern) for pattern in EXCLUDED_LARGE_DIAGNOSTIC_PATTERNS):
            continue
        keep = (
            relative in {"config_snapshot.json", "repro_manifest.json", "inputs/subset.csv"}
            or relative.startswith("tables/")
            or ("/" not in relative and relative.endswith("_manifest.json"))
            or (relative.startswith("raw/") and pure.suffix.lower() in {".csv", ".json"})
        )
        if keep:
            members.append(relative)
    return members


def _write_deterministic_release_asset(
    run_dir: pathlib.Path,
    output_dir: pathlib.Path,
    version: str,
) -> tuple[pathlib.Path, list[str]]:
    members = _release_asset_members(run_dir)
    if not members:
        raise ValueError("No sanitized canonical-run members were selected for the release asset")
    destination = output_dir / "release_assets" / f"hpat-artifact-{version}.tar.gz"
    destination.parent.mkdir(parents=True, exist_ok=True)
    manifest_payload = _sanitized_release_manifest(run_dir, members)
    overrides = {"repro_manifest.json": canonical_json_bytes(manifest_payload)}
    with destination.open("wb") as raw_handle:
        with gzip.GzipFile(filename="", mode="wb", fileobj=raw_handle, mtime=0) as gzip_handle:
            with tarfile.open(fileobj=gzip_handle, mode="w", format=tarfile.PAX_FORMAT) as archive:
                for relative in members:
                    source = run_dir / relative
                    override = overrides.get(relative)
                    if override is None:
                        info = archive.gettarinfo(
                            str(source), arcname=f"hpat-artifact-{version}/{relative}"
                        )
                    else:
                        info = tarfile.TarInfo(f"hpat-artifact-{version}/{relative}")
                        info.size = len(override)
                    info.uid = 0
                    info.gid = 0
                    info.uname = ""
                    info.gname = ""
                    info.mtime = 0
                    info.mode = 0o644
                    if override is None:
                        with source.open("rb") as handle:
                            archive.addfile(info, handle)
                    else:
                        archive.addfile(info, io.BytesIO(override))
    return destination, members


def _sanitized_release_manifest(
    run_dir: pathlib.Path, members: Iterable[str]
) -> dict[str, Any]:
    """Create a self-verifying manifest while preserving the full run digest.

    Large logits and per-sample diagnostics are intentionally absent from the
    public Release archive. The packaged manifest therefore describes only the
    included files, while ``reference_comparison`` retains the immutable digest
    of the complete canonical run for reviewer comparisons.
    """

    source_path = run_dir / "repro_manifest.json"
    source = _read_json(source_path)
    packaged_paths = sorted(set(members) - {"repro_manifest.json"})
    packaged_outputs = [
        {
            "path": relative,
            "sha256": _sha256(run_dir / relative),
            "bytes": (run_dir / relative).stat().st_size,
        }
        for relative in packaged_paths
    ]
    source_outputs = source.get("outputs", [])
    source_output_paths = {
        str(record.get("path"))
        for record in source_outputs
        if isinstance(record, dict) and record.get("path")
    }
    excluded_outputs = [
        dict(record)
        for record in source_outputs
        if isinstance(record, dict) and str(record.get("path")) not in packaged_paths
    ]
    missing_from_source = sorted(set(packaged_paths) - source_output_paths)
    if missing_from_source:
        raise ValueError(
            "Release members are absent from the canonical output ledger: "
            + ", ".join(missing_from_source)
        )
    full_canonical = source.get("canonical_outputs")
    if not isinstance(full_canonical, dict) or not full_canonical.get("sha256"):
        raise ValueError("Canonical run manifest is missing canonical_outputs")

    sanitized = json.loads(json.dumps(source))
    sanitized["outputs"] = packaged_outputs
    sanitized["canonical_outputs"] = canonical_output_record(packaged_outputs)
    sanitized["reference_comparison"] = {
        "schema_version": REFERENCE_COMPARISON_SCHEMA_VERSION,
        "source_manifest_sha256": _sha256(source_path),
        "canonical_outputs": full_canonical,
        "excluded_outputs": excluded_outputs,
        "note": (
            "Compare a complete reproduced paper run against canonical_outputs. "
            "Excluded files are not redistributed in this sanitized Release archive."
        ),
    }
    return sanitized


def _resolve_named_file(name: str, run_dir: pathlib.Path, repo_root: pathlib.Path) -> pathlib.Path | None:
    candidates = [
        run_dir / "tables" / name,
        run_dir / "inputs" / name,
        run_dir / name,
        repo_root / "tables" / name,
    ]
    return next((path for path in candidates if path.is_file()), None)


def _resolve_run_manifest(run_dir: pathlib.Path, spec: Mapping[str, Any]) -> pathlib.Path | None:
    names = spec.get("canonical_manifest_names", ["repro_manifest.json", "manifest.json"])
    for name in names:
        path = run_dir / str(name)
        if path.is_file():
            return path
    manifests = sorted(run_dir.glob("*_manifest.json"))
    for path in manifests:
        try:
            payload = _read_json(path)
        except (OSError, ValueError, json.JSONDecodeError):
            continue
        dataset = payload.get("dataset", {})
        if isinstance(dataset, dict) and dataset.get("sample_count"):
            return path
    return None


def _extract_device(manifest: Mapping[str, Any]) -> tuple[str, bool | None]:
    device = manifest.get("device")
    if isinstance(device, dict):
        return str(device.get("selected") or device.get("device") or ""), device.get("fallback_used")
    dataset = manifest.get("dataset")
    if isinstance(dataset, dict) and dataset.get("device"):
        return str(dataset.get("device")), manifest.get("fallback_used")
    backend = manifest.get("backend")
    if isinstance(backend, dict):
        return str(backend.get("device") or backend.get("selected") or ""), backend.get("fallback_used")
    return str(manifest.get("selected_device") or device or ""), manifest.get("fallback_used")


def _canonical_run_audit(manifest_path: pathlib.Path | None, spec: Mapping[str, Any]) -> dict[str, Any]:
    canonical = spec.get("canonical", {})
    checks: list[dict[str, Any]] = []
    if manifest_path is None:
        return {
            "status": "Red",
            "manifest": "",
            "checks": [{"check": "canonical_manifest_exists", "passed": False, "observed": "missing"}],
        }
    try:
        manifest = _read_json(manifest_path)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        return {
            "status": "Red",
            "manifest": manifest_path.name,
            "checks": [{"check": "canonical_manifest_valid_json", "passed": False, "observed": str(exc)}],
        }

    device, fallback = _extract_device(manifest)
    dataset = manifest.get("dataset") if isinstance(manifest.get("dataset"), dict) else {}
    if not dataset and isinstance(manifest.get("data"), dict):
        dataset = manifest["data"]
    sample_count = dataset.get("sample_count", manifest.get("sample_count"))
    randomness = manifest.get("randomness") if isinstance(manifest.get("randomness"), dict) else {}
    seeds = manifest.get("repeat_seeds") or manifest.get("seeds") or randomness.get("repeat_seeds")
    effects = manifest.get("selected_effects") or manifest.get("effects")
    if not effects:
        config_snapshot = manifest_path.parent / "config_snapshot.json"
        if config_snapshot.is_file():
            try:
                config = _read_json(config_snapshot)
                repro = config.get("reproducibility", {})
                nonideality = {}
                if isinstance(repro, dict):
                    nonideality = repro.get("nonideality_run") or repro.get("nonideality") or {}
                effects = nonideality.get("effects") if isinstance(nonideality, dict) else None
            except (OSError, ValueError, json.JSONDecodeError):
                effects = None
    evidence = manifest.get("evidence") if isinstance(manifest.get("evidence"), dict) else {}
    evidence_tier = (
        manifest.get("artifact_status")
        or manifest.get("evidence_tier")
        or evidence.get("tier")
        or manifest.get("status")
    )
    profile = manifest.get("profile") or manifest.get("paper_profile")
    observations = {
        "device": (device, canonical.get("device")),
        "fallback_used": (fallback, False if canonical.get("allow_device_fallback") is False else fallback),
        "sample_count": (sample_count, canonical.get("sample_count")),
        "repeat_seeds": (seeds, canonical.get("repeat_seeds")),
        "effects": (sorted(effects or []), sorted(canonical.get("effects", []))),
    }
    for key, (observed, expected) in observations.items():
        if expected is None or expected == []:
            continue
        checks.append({"check": key, "passed": observed == expected, "observed": observed, "expected": expected})
    expected_profile = str(spec.get("canonical_profile") or "")
    allowed_profiles = sorted({value for value in [expected_profile, "paper"] if value})
    if allowed_profiles:
        checks.append(
            {
                "check": "profile",
                "passed": profile in allowed_profiles,
                "observed": profile,
                "expected_one_of": allowed_profiles,
            }
        )
    allowed_evidence = {canonical.get("evidence_tier"), canonical.get("evidence_class")}
    allowed_evidence.discard(None)
    if allowed_evidence and evidence_tier:
        checks.append(
            {
                "check": "evidence_tier",
                "passed": evidence_tier in allowed_evidence,
                "observed": evidence_tier,
                "expected_one_of": sorted(allowed_evidence),
            }
        )
    return {
        "status": "Green" if checks and all(row["passed"] for row in checks) else "Red",
        "manifest": manifest_path.name,
        "checks": checks,
    }


def _collect_required_tables(
    run_dir: pathlib.Path,
    repo_root: pathlib.Path,
    spec: Mapping[str, Any],
) -> tuple[list[tuple[str, pathlib.Path]], list[dict[str, Any]]]:
    selected: list[tuple[str, pathlib.Path]] = []
    resolution: list[dict[str, Any]] = []
    modes = spec.get("required_group_modes", {})
    for group, names in spec.get("required_artifact_groups", {}).items():
        mode = str(modes.get(group, "all"))
        found: list[tuple[str, pathlib.Path]] = []
        missing: list[str] = []
        for raw_name in names:
            name = str(raw_name)
            path = _resolve_named_file(name, run_dir, repo_root)
            if path is None:
                missing.append(name)
            else:
                found.append((name, path))
                if mode == "any":
                    break
        passed = bool(found) if mode == "any" else not missing
        resolution.append(
            {
                "group": group,
                "mode": mode,
                "passed": passed,
                "selected": [name for name, _ in found],
                "missing": [] if mode == "any" and found else missing,
            }
        )
        selected.extend(found)
    deduplicated: dict[str, pathlib.Path] = {}
    for name, path in selected:
        deduplicated.setdefault(name, path)
    return sorted(deduplicated.items()), resolution


def _read_table(path: pathlib.Path) -> tuple[list[str], list[dict[str, str]]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        return list(reader.fieldnames or []), list(reader)


def _table_schema_audit(
    tables: Iterable[tuple[str, pathlib.Path]],
    group_resolution: list[dict[str, Any]],
    spec: Mapping[str, Any],
) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    expected_schemas = spec.get("table_schemas", {})
    canonical = spec.get("canonical", {})
    sample_names = set(spec.get("required_artifact_groups", {}).get("sample_manifest", []))
    for name, path in tables:
        if name == "p0_readiness_summary.json":
            try:
                payload = _read_json(path)
            except (OSError, ValueError, json.JSONDecodeError) as exc:
                rows.append(
                    {
                        "table": name,
                        "format": "json",
                        "status": "Red",
                        "issues": ["invalid_p0_readiness_json"],
                        "error": str(exc),
                    }
                )
                continue
            experiments = payload.get("experiments")
            observed: dict[str, str] = {}
            duplicate_ids: list[str] = []
            if isinstance(experiments, list):
                for record in experiments:
                    if not isinstance(record, dict):
                        continue
                    experiment = str(record.get("experiment", ""))
                    if not experiment:
                        continue
                    if experiment in observed:
                        duplicate_ids.append(experiment)
                    observed[experiment] = str(record.get("status", ""))
            missing = sorted(set(P0_REQUIRED_STATUSES) - set(observed))
            unexpected = {
                experiment: observed.get(experiment, "missing")
                for experiment, expected in P0_REQUIRED_STATUSES.items()
                if observed.get(experiment) != expected
            }
            issues: list[str] = []
            if not isinstance(experiments, list):
                issues.append("missing_experiments_list")
            if missing:
                issues.append("missing_required_p0_lanes")
            if unexpected:
                issues.append("p0_status_mismatch")
            if duplicate_ids:
                issues.append("duplicate_p0_lane")
            rows.append(
                {
                    "table": name,
                    "format": "json",
                    "status": "Green" if not issues else "Red",
                    "required_statuses": P0_REQUIRED_STATUSES,
                    "observed_statuses": {
                        experiment: observed.get(experiment, "missing")
                        for experiment in P0_REQUIRED_STATUSES
                    },
                    "missing_lanes": missing,
                    "duplicate_lanes": sorted(set(duplicate_ids)),
                    "issues": issues,
                }
            )
            continue
        required = [str(column) for column in expected_schemas.get(name, [])]
        try:
            columns, data = _read_table(path)
        except (OSError, csv.Error, UnicodeError) as exc:
            rows.append({"table": name, "status": "Red", "error": str(exc)})
            continue
        missing = [column for column in required if column not in columns]
        invalid_hash_count = 0
        if "image_sha256" in columns:
            invalid_hash_count = sum(
                1 for row in data if not re.fullmatch(r"[0-9a-fA-F]{64}", row.get("image_sha256", ""))
            )
        sample_count_ok = True
        class_distribution: dict[str, int] = {}
        if name in sample_names:
            sample_count_ok = len(data) == canonical.get("sample_count")
            if "synset" in columns:
                class_distribution = dict(sorted(Counter(row.get("synset", "") for row in data).items()))
                expected_count = int(canonical.get("sample_count", 0))
                if expected_count == 1024 and len(class_distribution) == 10:
                    sample_count_ok = sample_count_ok and sorted(class_distribution.values()) == [102] * 6 + [103] * 4
        empty_boundary_count = 0
        if "claim_boundary" in required and "claim_boundary" in columns:
            empty_boundary_count = sum(1 for row in data if not row.get("claim_boundary", "").strip())
        passed = bool(data) and not missing and not invalid_hash_count and sample_count_ok and not empty_boundary_count
        rows.append(
            {
                "table": name,
                "status": "Green" if passed else "Red",
                "row_count": len(data),
                "required_columns": required,
                "missing_columns": missing,
                "invalid_image_sha256_count": invalid_hash_count,
                "empty_claim_boundary_count": empty_boundary_count,
                "sample_count_ok": sample_count_ok,
                "class_distribution": class_distribution,
            }
        )
    group_failures = [row for row in group_resolution if not row["passed"]]
    failures = [row for row in rows if row.get("status") != "Green"]
    return {
        "schema_version": "hpat-table-schema-audit-v1",
        "status": "Green" if not group_failures and not failures else "Red",
        "group_resolution": group_resolution,
        "tables": rows,
        "issue_count": len(group_failures) + len(failures),
    }


def _qualified_claim(text: str, phrase: str) -> bool:
    lowered = text.lower()
    index = lowered.find(phrase)
    if index < 0:
        return True
    window = lowered[max(0, index - 72) : index + len(phrase) + 72]
    return any(qualifier in window for qualifier in CLAIM_QUALIFIERS)


def _claim_lint(paths: Iterable[pathlib.Path], root: pathlib.Path) -> dict[str, Any]:
    violations: list[dict[str, Any]] = []
    for path in sorted(set(paths)):
        if path.suffix.lower() not in TEXT_SUFFIXES or path.stat().st_size > 8 * 1024 * 1024:
            continue
        text = path.read_text(encoding="utf-8", errors="ignore")
        for lineno, line in enumerate(text.splitlines(), start=1):
            lowered = line.lower()
            if "todo" in lowered or "fixme" in lowered:
                violations.append({"path": _safe_label(path, root), "line": lineno, "code": "unfinished_marker"})
            for phrase in FORBIDDEN_CLAIM_PHRASES:
                if phrase in lowered and not _qualified_claim(line, phrase):
                    violations.append(
                        {"path": _safe_label(path, root), "line": lineno, "code": "unsupported_claim", "phrase": phrase}
                    )
    return {
        "schema_version": "hpat-claim-lint-v1",
        "status": "Green" if not violations else "Red",
        "violation_count": len(violations),
        "violations": violations,
    }


def _git_commit(repo_root: pathlib.Path) -> str:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=repo_root, text=True, capture_output=True, check=True
        )
    except (FileNotFoundError, subprocess.CalledProcessError):
        return "unavailable"
    value = result.stdout.strip()
    return value if re.fullmatch(r"[0-9a-f]{40,64}", value) else "unavailable"


def _artifact_rows(output_dir: pathlib.Path, *, exclude_reports: bool = False) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    report_set = set(REPORT_NAMES.values())
    for path in sorted(output_dir.rglob("*")):
        if not path.is_file() or path.name == REPORT_NAMES["checksums"]:
            continue
        relative = path.relative_to(output_dir).as_posix()
        if exclude_reports and relative in report_set:
            continue
        rows.append({"path": relative, "sha256": _sha256(path), "size_bytes": path.stat().st_size})
    return rows


def freeze_release(
    run_dir: pathlib.Path,
    output_dir: pathlib.Path,
    *,
    spec_path: pathlib.Path = DEFAULT_SPEC,
    repo_root: pathlib.Path = REPO_ROOT,
) -> dict[str, Any]:
    repo_root = repo_root.resolve()
    run_dir = run_dir.resolve()
    output_dir = output_dir.resolve()
    spec = _read_json(spec_path)
    if output_dir.exists() and any(output_dir.iterdir()):
        raise ValueError(f"Freeze output must be absent or empty: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)
    release_version = str(spec.get("release_version", "v1.0.1"))
    release_asset, release_asset_members = _write_deterministic_release_asset(
        run_dir, output_dir, release_version
    )
    reference_package_audit = verify_reference_archive(release_asset)
    _write_json(output_dir / REPORT_NAMES["reference"], reference_package_audit)

    tables, group_resolution = _collect_required_tables(run_dir, repo_root, spec)
    table_audit = _table_schema_audit(tables, group_resolution, spec)
    copied_sources: list[pathlib.Path] = []
    for name, source in tables:
        _copy_file(source, output_dir / "tables" / name)
        copied_sources.append(source)

    config_source = repo_root / "experiments" / "config" / f"{spec.get('canonical_profile', 'paper_v1')}.json"
    if config_source.is_file():
        _copy_file(config_source, output_dir / "config" / config_source.name)
        copied_sources.append(config_source)

    run_manifest = _resolve_run_manifest(run_dir, spec)
    canonical_audit = _canonical_run_audit(run_manifest, spec)
    if run_manifest is not None:
        _copy_file(run_manifest, output_dir / "canonical_run" / run_manifest.name)
        copied_sources.append(run_manifest)

    claim_report = _claim_lint(copied_sources, repo_root)
    _write_json(output_dir / REPORT_NAMES["tables"], table_audit)
    _write_json(output_dir / REPORT_NAMES["claims"], claim_report)
    payload_rows = _artifact_rows(output_dir, exclude_reports=True)
    repository_commit = _git_commit(repo_root)
    require_git_commit = bool(spec.get("require_git_commit", False))
    repository_binding_status = (
        "Green" if not require_git_commit or repository_commit != "unavailable" else "Red"
    )

    def write_gate_and_manifest(anonymity_status: str) -> tuple[str, dict[str, Any]]:
        gates = {
            "canonical_run": canonical_audit["status"],
            "reference_package": reference_package_audit["status"],
            "table_schema": table_audit["status"],
            "claim_lint": claim_report["status"],
            "anonymity_and_size": anonymity_status,
            "repository_binding": repository_binding_status,
        }
        overall_status = "Green" if all(status == "Green" for status in gates.values()) else "Red"
        summary = {
            "schema_version": "hpat-release-gate-v1",
            "status": overall_status,
            "release_version": spec.get("release_version"),
            "gates": gates,
            "canonical_run_audit": canonical_audit,
            "repository_binding": {
                "required": require_git_commit,
                "commit": repository_commit,
                "policy": (
                    "The frozen release is generated after the single public commit; the release manifest and "
                    "Git tag bind that immutable commit without creating a self-referential tracked manifest."
                ),
            },
            "blocked_evidence_lanes": spec.get("blocked_evidence_lanes", []),
            "claim_boundary": spec.get("claim_boundary", ""),
        }
        _write_json(output_dir / REPORT_NAMES["gate"], summary)
        manifest = {
            "schema_version": "hpat-repro-release-manifest-v1",
            "status": overall_status,
            "release_version": spec.get("release_version"),
            "canonical_profile": spec.get("canonical_profile"),
            "commit": repository_commit,
            "source_run": _safe_label(run_dir, repo_root),
            "canonical": spec.get("canonical", {}),
            "release_asset": {
                "path": release_asset.relative_to(output_dir).as_posix(),
                "sha256": _sha256(release_asset),
                "size_bytes": release_asset.stat().st_size,
                "members": release_asset_members,
                "excludes_dataset_weights_and_logits": True,
            },
            "artifacts": payload_rows,
            "artifact_count": len(payload_rows),
            "reports": {key: value for key, value in REPORT_NAMES.items() if key != "checksums"},
            "excluded_large_diagnostics": list(EXCLUDED_LARGE_DIAGNOSTIC_PATTERNS),
            "blocked_evidence_lanes": spec.get("blocked_evidence_lanes", []),
            "claim_boundary": spec.get("claim_boundary", ""),
        }
        _write_json(output_dir / REPORT_NAMES["manifest"], manifest)
        return overall_status, summary

    # Write provisional reports, then scan the complete final-format tree.  The
    # anonymity report excludes only itself, so release_manifest and gate_summary
    # are covered rather than being trusted as unscanned generated metadata.
    write_gate_and_manifest("pending")
    anonymity_path = output_dir / REPORT_NAMES["anonymity"]
    anonymity_report = audit_public_release(
        output_dir,
        output=anonymity_path,
        max_file_bytes=DEFAULT_MAX_FILE_BYTES,
    )
    overall, gate_summary = write_gate_and_manifest(anonymity_report["status"])
    final_anonymity_report = audit_public_release(
        output_dir,
        output=anonymity_path,
        max_file_bytes=DEFAULT_MAX_FILE_BYTES,
    )
    if final_anonymity_report["status"] != anonymity_report["status"]:
        overall, gate_summary = write_gate_and_manifest(final_anonymity_report["status"])

    checksum_rows = _artifact_rows(output_dir)
    checksum_text = "".join(f"{row['sha256']}  {row['path']}\n" for row in checksum_rows)
    (output_dir / REPORT_NAMES["checksums"]).write_text(checksum_text, encoding="utf-8", newline="\n")
    return {"status": overall, "output_dir": output_dir.as_posix(), "gate_summary": gate_summary}


def main() -> int:
    parser = argparse.ArgumentParser(description="Freeze the bounded HPAT experiment release.")
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--spec", default=str(DEFAULT_SPEC))
    args = parser.parse_args()
    try:
        result = freeze_release(
            pathlib.Path(args.run_dir),
            pathlib.Path(args.output_dir),
            spec_path=pathlib.Path(args.spec),
        )
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        print(json.dumps({"status": "Red", "error": str(exc)}, indent=2), file=sys.stderr)
        return 2
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0 if result["status"] == "Green" else 1


if __name__ == "__main__":
    sys.exit(main())
