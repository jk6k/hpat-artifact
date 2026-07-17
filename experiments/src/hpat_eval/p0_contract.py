from __future__ import annotations

import json
import pathlib
from typing import Any


P0_GATE_VERSION = "p0-gate-v2"
MANIFEST_SCHEMA_VERSION = "hpat-manifest-v2"
P0_READINESS_SCHEMA_VERSION = "p0-readiness-v1"
P0_EVIDENCE_PACKAGE_SCHEMA_VERSION = "p0-evidence-package-v1"

P0_REQUIRED_PACKAGE_FIELDS = [
    "package_kind",
    "schema_version",
    "files",
    "source_description",
    "collection_command_or_method",
    "hashes",
    "claim_scope",
    "known_limitations",
]

P0_PACKAGE_KINDS = {
    "hpat-activity": "P0-E1",
    "edge-baseline": "P0-E2",
    "nonideality-subset": "P0-E3",
    "desktop-provenance": "P0-E4",
}

P0_PROMOTION_REQUIREMENTS = {
    "P0-E1": [
        "Provide HPAT simulator-exported activity counts for MobileViT-XXS/XS/S.",
        "Provide complete unit-cost metadata: value, unit, source, technology_assumption, precision, and scope_note.",
        "Keep calibrated energy labelled modelled from simulator activity, not silicon-measured.",
    ],
    "P0-E2": [
        "Provide raw edge/mobile latency samples for MobileViT-XXS/XS/S with device/runtime/precision metadata.",
        "Provide synchronized power logs only if power/energy claims are requested.",
        "Keep edge rows as MobileViT baseline context, not measured HPAT deployment.",
    ],
    "P0-E3": [
        "Provide a fixed labeled validation subset and recorded clean/perturbed logits.",
        "Use HPAT mapping-aligned injection boundary with sufficient coverage.",
        "Do not use all-linear-smoke or unlabeled logit drift for accuracy robustness claims.",
    ],
    "P0-E4": [
        "Keep retained CPU/GPU rows labelled as measured desktop references only; do not use them as mobile/edge evidence.",
        "Local MPS rows support desktop reference context only.",
    ],
}

P0_EXPERIMENTS = [
    {
        "experiment": "P0-E1",
        "manifest": "hpat_energy_manifest.json",
        "meaning": "HPAT simulator activity and unit-cost gate",
        "ready_statuses": {"ready"},
        "claim_eligible_statuses": {"ready"},
        "proxy_statuses": {"proxy"},
        "default_blockers": ["No HPAT simulator activity CSV and complete unit-cost metadata were provided."],
    },
    {
        "experiment": "P0-E2",
        "manifest": "edge_baseline_import_manifest.json",
        "meaning": "Edge/mobile baseline import gate",
        "ready_statuses": {"ready"},
        "claim_eligible_statuses": {"ready"},
        "proxy_statuses": set(),
        "default_blockers": ["No external edge/mobile baseline package was provided."],
    },
    {
        "experiment": "P0-E3",
        "manifest": "nonideality_accuracy_sweep_manifest.json",
        "meaning": "Accuracy-coupled non-ideality gate",
        "ready_statuses": {"ready", "paper_eligible_with_limitations"},
        "claim_eligible_statuses": {"ready", "paper_eligible_with_limitations"},
        "proxy_statuses": {"proxy", "smoke"},
        "default_blockers": ["No fixed labeled validation subset and HPAT mapping-aligned logits were provided."],
    },
    {
        "experiment": "P0-E4",
        "manifest": "baseline_provenance_manifest.json",
        "meaning": "Desktop baseline provenance gate",
        "ready_statuses": {"ready"},
        "claim_eligible_statuses": {"ready"},
        "proxy_statuses": set(),
        "default_blockers": ["No desktop baseline provenance manifest was available."],
    },
]


def normalize_status(status: Any) -> str:
    text = str(status or "blocked").strip().lower()
    return "ready" if text == "ok" else text


def evidence_tier_for_status(experiment: str, status: str) -> str:
    status = normalize_status(status)
    if experiment == "P0-E4" and status == "ready":
        return "measured desktop reference"
    if status == "ready":
        return "claim-ready bounded evidence"
    if status == "paper_eligible_with_limitations":
        return "local/modelled diagnostic; paper-eligible with limitations"
    if status == "partial":
        return "partial"
    if status == "proxy":
        return "local/modelled proxy"
    if status == "smoke":
        return "smoke"
    return "not claimable"


def manifest_status_for_experiment(experiment: str, manifest: dict[str, Any]) -> str:
    status = normalize_status(manifest.get("status", "blocked"))
    if experiment == "P0-E1" and status == "ready":
        if manifest.get("activity_source") != "simulator_export":
            return "proxy"
        if manifest.get("unit_cost_status") != "complete_metadata_claim_eligible":
            return "blocked"
    if experiment == "P0-E2" and status == "ready":
        coverage = manifest.get("coverage", {})
        if isinstance(coverage, dict) and not coverage.get("claim_eligible", False):
            return "partial"
    if experiment == "P0-E3" and status == "ready":
        dataset = manifest.get("dataset", {})
        label_count = 0
        if isinstance(dataset, dict):
            try:
                label_count = int(dataset.get("label_count") or 0)
            except (TypeError, ValueError):
                label_count = 0
        if manifest.get("injection_boundary") != "hpat-mapping" or label_count <= 0:
            return "partial"
    if experiment == "P0-E3" and status == "paper_eligible_with_limitations":
        dataset = manifest.get("dataset", {})
        try:
            label_count = int(dataset.get("label_count") or 0) if isinstance(dataset, dict) else 0
        except (TypeError, ValueError):
            label_count = 0
        if manifest.get("injection_boundary") not in {"hpat-mapping", "reasonable-max"} or label_count <= 0:
            return "partial"
    return status


def read_manifest(path: pathlib.Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return {}


def _blockers(spec: dict[str, Any], manifest: dict[str, Any], status: str) -> list[str]:
    if status in {"ready", "paper_eligible_with_limitations"}:
        return []
    explicit = str(manifest.get("blocked_reason", "")).strip()
    if explicit:
        return [explicit]
    if status == "partial":
        return ["Evidence package is present but coverage or provenance is incomplete."]
    return list(spec["default_blockers"])


def readiness_rows(run_dir: pathlib.Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for spec in P0_EXPERIMENTS:
        manifest_path = run_dir / spec["manifest"]
        manifest = read_manifest(manifest_path)
        experiment = str(spec["experiment"])
        status = "blocked" if not manifest else manifest_status_for_experiment(experiment, manifest)
        claim_eligible = status in spec["claim_eligible_statuses"]
        rows.append(
            {
                "experiment": experiment,
                "status": status,
                "claim_eligible": claim_eligible,
                "evidence_tier": evidence_tier_for_status(experiment, status),
                "meaning": spec["meaning"],
                "blockers": _blockers(spec, manifest, status),
                "source_manifest": str(manifest_path.name),
                "promotion_requirements": P0_PROMOTION_REQUIREMENTS[experiment],
            }
        )
    return rows


def readiness_summary(run_dir: pathlib.Path) -> dict[str, Any]:
    rows = readiness_rows(run_dir)
    return {
        "schema_version": P0_READINESS_SCHEMA_VERSION,
        "gate_version": P0_GATE_VERSION,
        "overall_g1_ready": all(bool(row["claim_eligible"]) for row in rows),
        "experiments": rows,
    }


def validate_evidence_package(kind: str, manifest: dict[str, Any]) -> tuple[str, list[str]]:
    errors: list[str] = []
    if kind not in P0_PACKAGE_KINDS:
        errors.append(f"unknown package kind: {kind}")
    if manifest.get("package_kind") != kind:
        errors.append(f"package_kind must be {kind}")
    for field in P0_REQUIRED_PACKAGE_FIELDS:
        value = manifest.get(field)
        if value is None or value == "" or value == [] or value == {}:
            errors.append(f"missing required field: {field}")
    if manifest.get("schema_version") != P0_EVIDENCE_PACKAGE_SCHEMA_VERSION:
        errors.append(f"schema_version must be {P0_EVIDENCE_PACKAGE_SCHEMA_VERSION}")
    files = manifest.get("files")
    if files is not None and not isinstance(files, list):
        errors.append("files must be a list")
    hashes = manifest.get("hashes")
    if hashes is not None and not isinstance(hashes, dict):
        errors.append("hashes must be an object")
    return ("ok" if not errors else "blocked", errors)
