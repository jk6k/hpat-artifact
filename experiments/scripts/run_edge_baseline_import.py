from __future__ import annotations

import argparse
import json
import pathlib
from typing import Any

from _common import REPO_ROOT, base_manifest, ensure_dir, read_csv, relative, sha256_file, write_csv, write_json
from hpat_eval.mobilevit_loader import latency_stats


DEVICE_REQUIRED_FIELDS = [
    "device_id",
    "device_label",
    "device_type",
    "os",
    "runtime",
    "precision",
    "power_method",
    "thermal_mode",
    "power_mode",
]

EDGE_LATENCY_REQUIRED_FIELDS = [
    "model_variant",
    "input_shape",
    "batch_size",
    "runtime",
    "precision",
    "latency_ms",
]

EDGE_LATENCY_RAW_FIELDS = [
    "model_variant",
    "input_shape",
    "batch_size",
    "runtime",
    "precision",
    "compute_units",
    "compute_unit_scope",
    "compute_unit_claim_boundary",
    "latency_ms",
    "sample_index",
    "warmup",
    "measured_iterations",
    "device_id",
    "device_label",
    "power_method",
    "thermal_mode",
    "power_mode",
    "evidence_label",
]

EDGE_POWER_RAW_FIELDS = [
    "timestamp_s",
    "power_w",
    "model_variant",
    "device_id",
    "measurement_window",
    "idle_subtracted",
    "sampling_rate_hz",
    "evidence_label",
]

REQUIRED_MODEL_VARIANTS = ["MobileViT-XXS", "MobileViT-XS", "MobileViT-S"]
EDGE_POWER_REQUIRED_FIELDS = ["timestamp_s", "power_w", "measurement_window", "idle_subtracted", "sampling_rate_hz"]

EDGE_SUMMARY_FIELDS = [
    "model_variant",
    "input_shape",
    "batch_size",
    "runtime",
    "precision",
    "compute_units",
    "compute_unit_scope",
    "compute_unit_claim_boundary",
    "device_id",
    "device_label",
    "status",
    "blocked_reason",
    "latency_ms_mean",
    "latency_ms_median",
    "latency_ms_p05",
    "latency_ms_p95",
    "latency_ms_min",
    "latency_ms_max",
    "sample_count",
    "warmup",
    "measured_iterations",
    "power_collection_status",
    "power_method",
    "thermal_mode",
    "power_mode",
    "coverage_status",
    "claim_eligible",
    "missing_variants",
    "power_claim_eligible",
    "evidence_label",
]


def _load_device_config(path: pathlib.Path) -> dict[str, Any]:
    if path.suffix.lower() == ".json":
        with path.open("r", encoding="utf-8") as f:
            payload = json.load(f)
        if isinstance(payload.get("device"), dict):
            return dict(payload["device"])
        return dict(payload)

    config: dict[str, str] = {}
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.split("#", 1)[0].strip()
        if not line or ":" not in line:
            continue
        key, value = line.split(":", 1)
        config[key.strip()] = value.strip().strip('"').strip("'")
    return config


def _validate_device_config(config: dict[str, Any]) -> list[str]:
    return [field for field in DEVICE_REQUIRED_FIELDS if not str(config.get(field, "")).strip()]


def _normalize_latency_rows(rows: list[dict[str, Any]], device: dict[str, Any]) -> list[dict[str, Any]]:
    if not rows:
        raise ValueError("edge latency CSV contains no data rows")
    missing = [field for field in EDGE_LATENCY_REQUIRED_FIELDS if field not in rows[0]]
    if missing:
        raise ValueError(f"edge latency CSV missing required columns: {', '.join(missing)}")

    normalized: list[dict[str, Any]] = []
    for index, row in enumerate(rows):
        try:
            latency_ms = float(row.get("latency_ms", ""))
        except (TypeError, ValueError) as exc:
            raise ValueError(f"edge latency row {index + 1}: latency_ms must be numeric") from exc
        if latency_ms <= 0:
            raise ValueError(f"edge latency row {index + 1}: latency_ms must be positive")
        normalized.append(
            {
                "model_variant": str(row["model_variant"]).strip(),
                "input_shape": str(row["input_shape"]).strip(),
                "batch_size": str(row["batch_size"]).strip(),
                "runtime": str(row["runtime"]).strip(),
                "precision": str(row["precision"]).strip(),
                "compute_units": str(row.get("compute_units", "")).strip(),
                "compute_unit_scope": str(row.get("compute_unit_scope", "")).strip(),
                "compute_unit_claim_boundary": str(row.get("compute_unit_claim_boundary", "")).strip(),
                "latency_ms": f"{latency_ms:.6f}",
                "sample_index": row.get("sample_index", index),
                "warmup": row.get("warmup", ""),
                "measured_iterations": row.get("measured_iterations", ""),
                "device_id": str(device.get("device_id", "")).strip(),
                "device_label": str(device.get("device_label", "")).strip(),
                "power_method": str(device.get("power_method", "")).strip(),
                "thermal_mode": str(device.get("thermal_mode", "")).strip(),
                "power_mode": str(device.get("power_mode", "")).strip(),
                "evidence_label": "author-measured MobileViT edge baseline context; not HPAT deployment",
            }
        )
    return normalized


def _normalize_power_rows(rows: list[dict[str, Any]], device: dict[str, Any]) -> list[dict[str, Any]]:
    if not rows:
        return []
    missing = [field for field in EDGE_POWER_REQUIRED_FIELDS if field not in rows[0]]
    if missing:
        raise ValueError(f"edge power CSV missing required columns: {', '.join(missing)}")
    normalized: list[dict[str, Any]] = []
    for index, row in enumerate(rows):
        missing_values = [field for field in EDGE_POWER_REQUIRED_FIELDS if not str(row.get(field, "")).strip()]
        if missing_values:
            raise ValueError(f"edge power row {index + 1}: missing required values: {', '.join(missing_values)}")
        try:
            timestamp_s = float(row.get("timestamp_s", ""))
            power_w = float(row.get("power_w", ""))
            sampling_rate_hz = float(row.get("sampling_rate_hz", ""))
        except (TypeError, ValueError) as exc:
            raise ValueError(f"edge power row {index + 1}: timestamp_s, power_w, and sampling_rate_hz must be numeric") from exc
        if power_w < 0 or sampling_rate_hz <= 0:
            raise ValueError(f"edge power row {index + 1}: power_w must be nonnegative and sampling_rate_hz must be positive")
        normalized.append(
            {
                "timestamp_s": f"{timestamp_s:.6f}",
                "power_w": f"{power_w:.6f}",
                "model_variant": row.get("model_variant", ""),
                "device_id": str(device.get("device_id", "")).strip(),
                "measurement_window": row.get("measurement_window", ""),
                "idle_subtracted": row.get("idle_subtracted", ""),
                "sampling_rate_hz": row.get("sampling_rate_hz", device.get("power_sampling_rate_hz", "")),
                "evidence_label": "raw edge power sample for MobileViT baseline context; not HPAT deployment",
            }
        )
    return normalized


def _coverage(raw_rows: list[dict[str, Any]], power_rows: list[dict[str, Any]]) -> dict[str, Any]:
    variants = sorted({row["model_variant"] for row in raw_rows})
    missing_variants = [variant for variant in REQUIRED_MODEL_VARIANTS if variant not in variants]
    missing_timing_meta = [
        row["model_variant"]
        for row in raw_rows
        if not str(row.get("warmup", "")).strip() or not str(row.get("measured_iterations", "")).strip()
    ]
    power_claim_eligible = bool(power_rows) and all(
        str(row.get("measurement_window", "")).strip()
        and str(row.get("idle_subtracted", "")).strip()
        and str(row.get("sampling_rate_hz", "")).strip()
        for row in power_rows
    )
    status = "ready"
    if missing_variants or missing_timing_meta:
        status = "partial"
    return {
        "coverage_status": status,
        "claim_eligible": status == "ready",
        "missing_variants": missing_variants,
        "missing_timing_metadata_variants": sorted(set(missing_timing_meta)),
        "power_claim_eligible": power_claim_eligible,
    }


def _summary_rows(raw_rows: list[dict[str, Any]], power_status: str, coverage: dict[str, Any]) -> list[dict[str, Any]]:
    buckets: dict[tuple[str, str, str, str, str, str, str, str], list[dict[str, Any]]] = {}
    for row in raw_rows:
        key = (
            row["model_variant"],
            row["input_shape"],
            row["batch_size"],
            row["runtime"],
            row["precision"],
            row.get("compute_units", ""),
            row.get("compute_unit_scope", ""),
            row.get("compute_unit_claim_boundary", ""),
        )
        buckets.setdefault(key, []).append(row)

    summaries: list[dict[str, Any]] = []
    for (model, shape, batch, runtime, precision, compute_units, compute_scope, compute_boundary), rows in sorted(buckets.items()):
        samples = [float(row["latency_ms"]) for row in rows]
        stats = latency_stats(samples)
        first = rows[0]
        summaries.append(
            {
                "model_variant": model,
                "input_shape": shape,
                "batch_size": batch,
                "runtime": runtime,
                "precision": precision,
                "compute_units": compute_units,
                "compute_unit_scope": compute_scope,
                "compute_unit_claim_boundary": compute_boundary,
                "device_id": first["device_id"],
                "device_label": first["device_label"],
                "status": "ok",
                "blocked_reason": "",
                "latency_ms_mean": f"{stats['mean']:.6f}",
                "latency_ms_median": f"{stats['median']:.6f}",
                "latency_ms_p05": f"{stats['p05']:.6f}",
                "latency_ms_p95": f"{stats['p95']:.6f}",
                "latency_ms_min": f"{stats['min']:.6f}",
                "latency_ms_max": f"{stats['max']:.6f}",
                "sample_count": len(samples),
                "warmup": first.get("warmup", ""),
                "measured_iterations": first.get("measured_iterations", ""),
                "power_collection_status": power_status,
                "power_method": first["power_method"],
                "thermal_mode": first["thermal_mode"],
                "power_mode": first["power_mode"],
                "coverage_status": coverage["coverage_status"],
                "claim_eligible": "yes" if coverage["claim_eligible"] else "no",
                "missing_variants": ";".join(coverage["missing_variants"]),
                "power_claim_eligible": "yes" if coverage["power_claim_eligible"] else "no",
                "evidence_label": "author-measured MobileViT edge baseline context; not HPAT deployment",
            }
        )
    return summaries


def run(
    output_dir: pathlib.Path,
    latency_csv: pathlib.Path | None,
    power_csv: pathlib.Path | None,
    device_config: pathlib.Path | None,
) -> dict[str, pathlib.Path]:
    ensure_dir(output_dir)
    raw_dir = ensure_dir(output_dir / "raw")
    tables_dir = ensure_dir(output_dir / "tables")
    manifest_path = output_dir / "edge_baseline_import_manifest.json"
    out_csv = tables_dir / "mobilevit_edge_baseline_measured.csv"
    project_csv = REPO_ROOT / "tables" / "mobilevit_edge_baseline_measured.csv"
    manifest = base_manifest("edge_baseline_import", "blocked or author-measured MobileViT edge baseline context")
    manifest.update(
        {
            "latency_csv": relative(latency_csv) if latency_csv else "",
            "latency_csv_sha256": sha256_file(latency_csv) if latency_csv else None,
            "power_csv": relative(power_csv) if power_csv else "",
            "power_csv_sha256": sha256_file(power_csv) if power_csv else None,
            "device_config": relative(device_config) if device_config else "",
            "device_config_sha256": sha256_file(device_config) if device_config else None,
            "caffeinate_used": False,
            "caffeinate_reason": "Not used; importing externally collected edge logs is a short parsing step.",
        }
    )

    if not latency_csv:
        write_csv(out_csv, [], EDGE_SUMMARY_FIELDS)
        write_csv(project_csv, [], EDGE_SUMMARY_FIELDS)
        manifest.update(
            {
                "status": "blocked",
                "blocked_reason": "No external edge latency CSV was provided.",
                "outputs": [relative(out_csv), relative(project_csv)],
                "promotion_note": "No author-measured edge baseline claim is enabled until raw edge/mobile samples are imported.",
            }
        )
        write_json(manifest_path, manifest)
        return {"csv": out_csv, "project_csv": project_csv, "manifest": manifest_path}

    if not device_config:
        manifest.update(
            {
                "status": "blocked",
                "blocked_reason": "Edge latency CSV was provided but device metadata config is missing.",
                "promotion_note": "Device, runtime, precision, thermal, and power-mode metadata are required.",
            }
        )
        write_json(manifest_path, manifest)
        raise ValueError(manifest["blocked_reason"])

    device = _load_device_config(device_config)
    missing_device = _validate_device_config(device)
    if missing_device:
        manifest.update(
            {
                "status": "blocked",
                "blocked_reason": "Device config missing required fields: " + ", ".join(missing_device),
                "promotion_note": "Complete edge device metadata before importing measured edge rows.",
            }
        )
        write_json(manifest_path, manifest)
        raise ValueError(manifest["blocked_reason"])

    try:
        latency_rows = _normalize_latency_rows(read_csv(latency_csv), device)
        power_rows = _normalize_power_rows(read_csv(power_csv), device) if power_csv else []
    except ValueError as exc:
        manifest.update(
            {
                "status": "blocked",
                "blocked_reason": str(exc),
                "promotion_note": "Fix edge latency/power schema and required metadata before importing measured edge rows.",
            }
        )
        write_json(manifest_path, manifest)
        raise
    power_status = "power-samples" if power_rows else "latency-only"
    coverage = _coverage(latency_rows, power_rows)
    summary_rows = _summary_rows(latency_rows, power_status, coverage)
    raw_latency_out = raw_dir / "edge_latency_samples.csv"
    raw_power_out = raw_dir / "edge_power_samples.csv"
    write_csv(raw_latency_out, latency_rows, EDGE_LATENCY_RAW_FIELDS)
    if power_rows:
        write_csv(raw_power_out, power_rows, EDGE_POWER_RAW_FIELDS)
    write_csv(out_csv, summary_rows, EDGE_SUMMARY_FIELDS)
    write_csv(project_csv, summary_rows, EDGE_SUMMARY_FIELDS)
    output_list = [relative(raw_latency_out), relative(out_csv), relative(project_csv)]
    if power_rows:
        output_list.insert(1, relative(raw_power_out))
    manifest.update(
        {
            "status": "ok" if coverage["claim_eligible"] else "partial",
            "device": device,
            "latency_sample_count": len(latency_rows),
            "power_sample_count": len(power_rows),
            "power_collection_status": power_status,
            "coverage": coverage,
            "outputs": output_list,
            "promotion_note": (
                "Enables author-measured MobileViT edge latency baseline context only; no power/energy claim is enabled without valid synchronized power samples."
                if coverage["claim_eligible"]
                else "Edge import is partial and cannot support measured edge baseline claims until all required variants and timing metadata are present."
            ),
        }
    )
    write_json(manifest_path, manifest)
    return {"raw_latency_csv": raw_latency_out, "csv": out_csv, "project_csv": project_csv, "manifest": manifest_path}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--latency-csv", default="")
    parser.add_argument("--power-csv", default="")
    parser.add_argument("--device-config", default="")
    parser.add_argument("--config", default=None, help="Accepted for run_all compatibility; unused.")
    args = parser.parse_args()
    outputs = run(
        pathlib.Path(args.output_dir),
        pathlib.Path(args.latency_csv) if args.latency_csv else None,
        pathlib.Path(args.power_csv) if args.power_csv else None,
        pathlib.Path(args.device_config) if args.device_config else None,
    )
    print(json.dumps({k: relative(v) for k, v in outputs.items()}, indent=2))


if __name__ == "__main__":
    main()
