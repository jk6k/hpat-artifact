from __future__ import annotations

import argparse
import csv
import json
import pathlib
from statistics import fmean
from typing import Any


def _read_csv(path: pathlib.Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _write_csv(path: pathlib.Path, rows: list[dict[str, Any]], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _float(row: dict[str, str], key: str, default: float = 0.0) -> float:
    value = row.get(key, "")
    if value == "":
        return default
    return float(value)


def _int(row: dict[str, str], key: str, default: int = 0) -> int:
    value = row.get(key, "")
    if value == "":
        return default
    return int(float(value))


def summarize(
    summary_csv: pathlib.Path,
    samples_csv: pathlib.Path | None,
    capacity_wh: float | None,
    nominal_capacity_wh: float | None = None,
    battery_health_factor: float | None = None,
    capacity_reference_url: str = "",
    low_battery_threshold: float = 0.20,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    rows = []
    for index, row in enumerate(_read_csv(summary_csv)):
        indexed = dict(row)
        indexed["_row_index"] = str(index)
        rows.append(indexed)
    idle_rows = [row for row in rows if row.get("phase") == "idle"]
    active_rows = [row for row in rows if row.get("phase") == "active"]
    if not idle_rows:
        raise ValueError("summary CSV has no idle phase row")
    if not active_rows:
        raise ValueError("summary CSV has no active phase rows")

    idle_rates = []
    for row in idle_rows:
        duration_s = _float(row, "duration_s")
        delta = _float(row, "battery_delta_fraction")
        if duration_s > 0:
            idle_rates.append(delta / duration_s)
    idle_rate = fmean(idle_rates) if idle_rates else 0.0

    sample_rows = _read_csv(samples_csv) if samples_csv else []
    sample_count = 0
    sample_battery_states = sorted({row.get("battery_state", "") for row in sample_rows}) if samples_csv else []
    sample_battery_levels = [float(row["battery_level"]) for row in sample_rows if row.get("battery_level", "") != ""]
    unique_sample_battery_levels = sorted(set(sample_battery_levels), reverse=True)
    battery_transition_count = sum(
        1 for previous, current in zip(sample_battery_levels, sample_battery_levels[1:]) if current != previous
    )
    min_sample_battery_level = min(sample_battery_levels) if sample_battery_levels else None
    max_sample_battery_level = max(sample_battery_levels) if sample_battery_levels else None
    low_battery_observed = min_sample_battery_level is not None and min_sample_battery_level <= low_battery_threshold
    low_battery_active_phase_count = sum(
        1
        for row in active_rows
        if _float(row, "start_battery_level") <= low_battery_threshold
        or _float(row, "end_battery_level") <= low_battery_threshold
    )
    if samples_csv:
        sample_count = len(sample_rows)

    nonzero_active_delta_count = sum(_float(row, "battery_delta_fraction") > 0 for row in active_rows)
    zero_active_delta_count = sum(_float(row, "battery_delta_fraction") == 0 for row in active_rows)
    phase_attribution_uncertain = bool(nonzero_active_delta_count and zero_active_delta_count)

    out_rows: list[dict[str, Any]] = []
    phase_records: list[dict[str, Any]] = []
    for row in active_rows:
        duration_s = _float(row, "duration_s")
        raw_delta = _float(row, "battery_delta_fraction")
        idle_delta = idle_rate * duration_s
        model_delta = max(raw_delta - idle_delta, 0.0)
        iterations = _int(row, "iterations")
        energy_j = model_delta * capacity_wh * 3600.0 if capacity_wh is not None else None
        raw_energy_j = raw_delta * capacity_wh * 3600.0 if capacity_wh is not None else None
        idle_energy_j = idle_delta * capacity_wh * 3600.0 if capacity_wh is not None else None
        raw_avg_power_w = raw_energy_j / duration_s if raw_energy_j is not None and duration_s > 0 else None
        idle_equivalent_avg_power_w = idle_energy_j / duration_s if idle_energy_j is not None and duration_s > 0 else None
        idle_subtracted_avg_power_w = energy_j / duration_s if energy_j is not None and duration_s > 0 else None
        energy_mj_per_inference = (energy_j * 1000.0 / iterations) if energy_j is not None and iterations > 0 else None
        if model_delta > 0 and iterations > 0 and phase_attribution_uncertain:
            status = "coarse_battery_step_phase_attribution_uncertain"
        elif model_delta > 0 and iterations > 0:
            status = "ok"
        else:
            status = "insufficient_battery_resolution"

        out_rows.append(
            {
                "model_variant": row.get("model_variant", ""),
                "input_shape": row.get("input_shape", ""),
                "runtime": row.get("runtime", ""),
                "precision": row.get("precision", ""),
                "compute_units": row.get("compute_units", ""),
                "compute_unit_scope": row.get("compute_unit_scope", ""),
                "compute_unit_claim_boundary": row.get("compute_unit_claim_boundary", ""),
                "aggregation_level": "phase",
                "source_phase_count": 1,
                "idle_subtraction_source": "global_idle_mean",
                "duration_s": f"{duration_s:.6f}",
                "iterations": iterations,
                "mean_latency_ms": row.get("mean_latency_ms", ""),
                "start_battery_level": row.get("start_battery_level", ""),
                "end_battery_level": row.get("end_battery_level", ""),
                "raw_battery_delta_fraction": f"{raw_delta:.8f}",
                "idle_rate_fraction_per_s": f"{idle_rate:.12f}",
                "idle_equivalent_delta_fraction": f"{idle_delta:.8f}",
                "idle_subtracted_delta_fraction": f"{model_delta:.8f}",
                "battery_capacity_wh": "" if capacity_wh is None else f"{capacity_wh:.6f}",
                "raw_avg_power_w_estimate": "" if raw_avg_power_w is None else f"{raw_avg_power_w:.6f}",
                "idle_equivalent_avg_power_w_estimate": "" if idle_equivalent_avg_power_w is None else f"{idle_equivalent_avg_power_w:.6f}",
                "idle_subtracted_avg_power_w_estimate": "" if idle_subtracted_avg_power_w is None else f"{idle_subtracted_avg_power_w:.6f}",
                "energy_j_estimate": "" if energy_j is None else f"{energy_j:.6f}",
                "energy_mj_per_inference_estimate": "" if energy_mj_per_inference is None else f"{energy_mj_per_inference:.6f}",
                "status": status,
                "evidence_label": "iPhone battery-discharge energy estimate with idle subtraction; not external power-meter calibrated",
                "claim_boundary": "Use as edge baseline context only. Do not present as HPAT energy or calibrated phone SoC rail energy.",
            }
        )
        phase_records.append(
            {
                "source_row": row,
                "duration_s": duration_s,
                "raw_delta": raw_delta,
                "idle_delta": idle_delta,
                "model_delta": model_delta,
                "iterations": iterations,
                "mean_latency_ms": _float(row, "mean_latency_ms") if str(row.get("mean_latency_ms", "")).strip() else None,
                "status": status,
            }
        )

    grouped_phase_records: dict[tuple[str, str, str, str, str, str, str], list[dict[str, Any]]] = {}
    for record in phase_records:
        row = record["source_row"]
        key = (
            row.get("model_variant", ""),
            row.get("input_shape", ""),
            row.get("runtime", ""),
            row.get("precision", ""),
            row.get("compute_units", ""),
            row.get("compute_unit_scope", ""),
            row.get("compute_unit_claim_boundary", ""),
        )
        grouped_phase_records.setdefault(key, []).append(record)
    for key, records in sorted(grouped_phase_records.items()):
        model_variant, input_shape, runtime, precision, compute_units, compute_scope, compute_boundary = key
        duration_s = sum(record["duration_s"] for record in records)
        raw_delta = sum(record["raw_delta"] for record in records)
        idle_delta = sum(record["idle_delta"] for record in records)
        model_delta = max(sum(record["model_delta"] for record in records), 0.0)
        iterations = sum(record["iterations"] for record in records)
        energy_j = model_delta * capacity_wh * 3600.0 if capacity_wh is not None else None
        raw_energy_j = raw_delta * capacity_wh * 3600.0 if capacity_wh is not None else None
        idle_energy_j = idle_delta * capacity_wh * 3600.0 if capacity_wh is not None else None
        raw_avg_power_w = raw_energy_j / duration_s if raw_energy_j is not None and duration_s > 0 else None
        idle_equivalent_avg_power_w = idle_energy_j / duration_s if idle_energy_j is not None and duration_s > 0 else None
        idle_subtracted_avg_power_w = energy_j / duration_s if energy_j is not None and duration_s > 0 else None
        energy_mj_per_inference = (energy_j * 1000.0 / iterations) if energy_j is not None and iterations > 0 else None
        latency_weight = sum(record["iterations"] for record in records if record["mean_latency_ms"] is not None)
        mean_latency_ms = (
            sum(record["mean_latency_ms"] * record["iterations"] for record in records if record["mean_latency_ms"] is not None) / latency_weight
            if latency_weight > 0
            else None
        )
        out_rows.append(
            {
                "model_variant": model_variant,
                "input_shape": input_shape,
                "runtime": runtime,
                "precision": precision,
                "compute_units": compute_units,
                "compute_unit_scope": compute_scope,
                "compute_unit_claim_boundary": compute_boundary,
                "aggregation_level": "paired_group_aggregate",
                "source_phase_count": len(records),
                "idle_subtraction_source": "global_idle_mean",
                "duration_s": f"{duration_s:.6f}",
                "iterations": iterations,
                "mean_latency_ms": "" if mean_latency_ms is None else f"{mean_latency_ms:.6f}",
                "start_battery_level": "",
                "end_battery_level": "",
                "raw_battery_delta_fraction": f"{raw_delta:.8f}",
                "idle_rate_fraction_per_s": f"{idle_rate:.12f}",
                "idle_equivalent_delta_fraction": f"{idle_delta:.8f}",
                "idle_subtracted_delta_fraction": f"{model_delta:.8f}",
                "battery_capacity_wh": "" if capacity_wh is None else f"{capacity_wh:.6f}",
                "raw_avg_power_w_estimate": "" if raw_avg_power_w is None else f"{raw_avg_power_w:.6f}",
                "idle_equivalent_avg_power_w_estimate": "" if idle_equivalent_avg_power_w is None else f"{idle_equivalent_avg_power_w:.6f}",
                "idle_subtracted_avg_power_w_estimate": "" if idle_subtracted_avg_power_w is None else f"{idle_subtracted_avg_power_w:.6f}",
                "energy_j_estimate": "" if energy_j is None else f"{energy_j:.6f}",
                "energy_mj_per_inference_estimate": "" if energy_mj_per_inference is None else f"{energy_mj_per_inference:.6f}",
                "status": "paired_group_aggregate" if model_delta > 0 and iterations > 0 else "insufficient_battery_resolution",
                "evidence_label": "Grouped iPhone battery-discharge estimate over repeated same model/compute-unit phases; not external power-meter calibrated",
                "claim_boundary": "Grouped phone-level discharge context only. Do not present as pure GPU/ANE power, HPAT energy, or calibrated SoC rail energy.",
            }
        )

    if active_rows:
        combined_start = _float(active_rows[0], "start_battery_level")
        combined_end = _float(active_rows[-1], "end_battery_level")
        combined_duration_s = sum(_float(row, "duration_s") for row in active_rows)
        combined_iterations = sum(_int(row, "iterations") for row in active_rows)
        combined_raw_delta = max(combined_start - combined_end, 0.0)
        combined_idle_delta = idle_rate * combined_duration_s
        combined_model_delta = max(combined_raw_delta - combined_idle_delta, 0.0)
        combined_energy_j = combined_model_delta * capacity_wh * 3600.0 if capacity_wh is not None else None
        combined_raw_energy_j = combined_raw_delta * capacity_wh * 3600.0 if capacity_wh is not None else None
        combined_idle_energy_j = combined_idle_delta * capacity_wh * 3600.0 if capacity_wh is not None else None
        combined_raw_power_w = combined_raw_energy_j / combined_duration_s if combined_raw_energy_j is not None and combined_duration_s > 0 else None
        combined_idle_power_w = combined_idle_energy_j / combined_duration_s if combined_idle_energy_j is not None and combined_duration_s > 0 else None
        combined_model_power_w = combined_energy_j / combined_duration_s if combined_energy_j is not None and combined_duration_s > 0 else None
        combined_energy_mj_per_inference = (
            combined_energy_j * 1000.0 / combined_iterations
            if combined_energy_j is not None and combined_iterations > 0
            else None
        )
        out_rows.append(
            {
                "model_variant": "MobileViT-active-window-combined",
                "input_shape": "mixed",
                "runtime": active_rows[0].get("runtime", ""),
                "precision": active_rows[0].get("precision", ""),
                "compute_units": "mixed",
                "compute_unit_scope": "mixed Core ML compute-unit policies",
                "compute_unit_claim_boundary": "Combined row spans multiple Core ML policies; not isolated GPU-only or ANE-only execution.",
                "aggregation_level": "combined_active_window",
                "source_phase_count": len(active_rows),
                "idle_subtraction_source": "global_idle_mean",
                "duration_s": f"{combined_duration_s:.6f}",
                "iterations": combined_iterations,
                "mean_latency_ms": "",
                "start_battery_level": f"{combined_start:.6f}",
                "end_battery_level": f"{combined_end:.6f}",
                "raw_battery_delta_fraction": f"{combined_raw_delta:.8f}",
                "idle_rate_fraction_per_s": f"{idle_rate:.12f}",
                "idle_equivalent_delta_fraction": f"{combined_idle_delta:.8f}",
                "idle_subtracted_delta_fraction": f"{combined_model_delta:.8f}",
                "battery_capacity_wh": "" if capacity_wh is None else f"{capacity_wh:.6f}",
                "raw_avg_power_w_estimate": "" if combined_raw_power_w is None else f"{combined_raw_power_w:.6f}",
                "idle_equivalent_avg_power_w_estimate": "" if combined_idle_power_w is None else f"{combined_idle_power_w:.6f}",
                "idle_subtracted_avg_power_w_estimate": "" if combined_model_power_w is None else f"{combined_model_power_w:.6f}",
                "energy_j_estimate": "" if combined_energy_j is None else f"{combined_energy_j:.6f}",
                "energy_mj_per_inference_estimate": "" if combined_energy_mj_per_inference is None else f"{combined_energy_mj_per_inference:.6f}",
                "status": "combined_active_window_only" if combined_model_delta > 0 else "insufficient_battery_resolution",
                "evidence_label": "iPhone battery-discharge combined active-window estimate with idle subtraction; not per-model calibrated",
                "claim_boundary": "Combined active-window context only. Per-model attribution is not supported by coarse battery-level steps.",
            }
        )

        grouped: dict[tuple[str, str], list[dict[str, str]]] = {}
        for row in active_rows:
            grouped.setdefault((row.get("model_variant", ""), row.get("compute_units", "")), []).append(row)
        for (model_variant, compute_units), model_rows in sorted(grouped.items()):
            model_duration_s = sum(_float(row, "duration_s") for row in model_rows)
            model_iterations = sum(_int(row, "iterations") for row in model_rows)
            duration_fraction = model_duration_s / combined_duration_s if combined_duration_s > 0 else 0.0
            allocated_delta = combined_model_delta * duration_fraction
            allocated_raw_delta = combined_raw_delta * duration_fraction
            allocated_idle_delta = combined_idle_delta * duration_fraction
            allocated_energy_j = allocated_delta * capacity_wh * 3600.0 if capacity_wh is not None else None
            allocated_raw_energy_j = allocated_raw_delta * capacity_wh * 3600.0 if capacity_wh is not None else None
            allocated_idle_energy_j = allocated_idle_delta * capacity_wh * 3600.0 if capacity_wh is not None else None
            allocated_power_w = allocated_energy_j / model_duration_s if allocated_energy_j is not None and model_duration_s > 0 else None
            allocated_raw_power_w = allocated_raw_energy_j / model_duration_s if allocated_raw_energy_j is not None and model_duration_s > 0 else None
            allocated_idle_power_w = allocated_idle_energy_j / model_duration_s if allocated_idle_energy_j is not None and model_duration_s > 0 else None
            allocated_mj_per_inference = (
                allocated_energy_j * 1000.0 / model_iterations
                if allocated_energy_j is not None and model_iterations > 0
                else None
            )
            mean_latency_values = [
                _float(row, "mean_latency_ms")
                for row in model_rows
                if str(row.get("mean_latency_ms", "")).strip()
            ]
            out_rows.append(
                {
                    "model_variant": f"{model_variant}-duration-allocated",
                    "input_shape": model_rows[0].get("input_shape", ""),
                    "runtime": model_rows[0].get("runtime", ""),
                    "precision": model_rows[0].get("precision", ""),
                    "compute_units": compute_units,
                    "compute_unit_scope": model_rows[0].get("compute_unit_scope", ""),
                    "compute_unit_claim_boundary": model_rows[0].get("compute_unit_claim_boundary", ""),
                    "aggregation_level": "duration_allocated",
                    "source_phase_count": len(model_rows),
                    "idle_subtraction_source": "combined_active_duration_fraction",
                    "duration_s": f"{model_duration_s:.6f}",
                    "iterations": model_iterations,
                    "mean_latency_ms": "" if not mean_latency_values else f"{fmean(mean_latency_values):.6f}",
                    "start_battery_level": "",
                    "end_battery_level": "",
                    "raw_battery_delta_fraction": f"{allocated_raw_delta:.8f}",
                    "idle_rate_fraction_per_s": f"{idle_rate:.12f}",
                    "idle_equivalent_delta_fraction": f"{allocated_idle_delta:.8f}",
                    "idle_subtracted_delta_fraction": f"{allocated_delta:.8f}",
                    "battery_capacity_wh": "" if capacity_wh is None else f"{capacity_wh:.6f}",
                    "raw_avg_power_w_estimate": "" if allocated_raw_power_w is None else f"{allocated_raw_power_w:.6f}",
                    "idle_equivalent_avg_power_w_estimate": "" if allocated_idle_power_w is None else f"{allocated_idle_power_w:.6f}",
                    "idle_subtracted_avg_power_w_estimate": "" if allocated_power_w is None else f"{allocated_power_w:.6f}",
                    "energy_j_estimate": "" if allocated_energy_j is None else f"{allocated_energy_j:.6f}",
                    "energy_mj_per_inference_estimate": "" if allocated_mj_per_inference is None else f"{allocated_mj_per_inference:.6f}",
                    "status": "allocated_from_combined_active_window_by_duration",
                    "evidence_label": "Duration-allocated estimate from combined iPhone battery-discharge window; not per-model measured",
                    "claim_boundary": "Quick testing record only. Do not use as calibrated per-model power/energy evidence.",
                }
            )

    manifest = {
        "summary_csv": str(summary_csv),
        "samples_csv": "" if samples_csv is None else str(samples_csv),
        "sample_count": sample_count,
        "sample_battery_states": sample_battery_states,
        "unique_sample_battery_levels": unique_sample_battery_levels,
        "battery_transition_count": battery_transition_count,
        "phase_attribution_uncertain": phase_attribution_uncertain,
        "idle_phase_count": len(idle_rows),
        "active_phase_count": len(active_rows),
        "idle_rate_fraction_per_s": idle_rate,
        "battery_capacity_wh": capacity_wh,
        "nominal_capacity_wh": nominal_capacity_wh,
        "battery_health_factor": battery_health_factor,
        "effective_capacity_wh": capacity_wh,
        "capacity_reference_url": capacity_reference_url,
        "capacity_correction": (
            "effective Wh = nominal Wh * Battery Health maximum capacity"
            if nominal_capacity_wh is not None and battery_health_factor is not None
            else ""
        ),
        "min_sample_battery_level": min_sample_battery_level,
        "max_sample_battery_level": max_sample_battery_level,
        "low_battery_threshold": low_battery_threshold,
        "low_battery_observed": low_battery_observed,
        "low_battery_active_phase_count": low_battery_active_phase_count,
        "run_quality_notes": [
            "Battery level is quantized by iOS; individual phase attribution is coarse."
        ]
        + (
            [
                "Low-battery range observed near the end of the run; treat tail phases as higher risk for OS power-management effects."
            ]
            if low_battery_observed
            else []
        ),
        "energy_claim_boundary": "Battery-discharge estimate; calibrated W/J claims require external power meter or a validated device power source.",
        "rows": out_rows,
    }
    return out_rows, manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Import iPhone battery-discharge energy logs from MobileViTCoreMLBench.")
    parser.add_argument("--summary-csv", required=True, type=pathlib.Path)
    parser.add_argument("--samples-csv", type=pathlib.Path)
    parser.add_argument("--capacity-wh", type=float, help="Battery nominal energy in Wh. Omit to keep only battery-fraction evidence.")
    parser.add_argument("--nominal-capacity-wh", type=float, help="New-battery nominal energy in Wh, before Battery Health correction.")
    parser.add_argument("--battery-health-factor", type=float, help="Battery Health maximum capacity as a fraction, e.g. 0.91.")
    parser.add_argument("--capacity-reference-url", default="", help="Reference URL for the capacity/health correction.")
    parser.add_argument("--low-battery-threshold", type=float, default=0.20)
    parser.add_argument("--out-dir", required=True, type=pathlib.Path)
    args = parser.parse_args()

    capacity_wh = args.capacity_wh
    if capacity_wh is None and args.nominal_capacity_wh is not None and args.battery_health_factor is not None:
        capacity_wh = args.nominal_capacity_wh * args.battery_health_factor

    rows, manifest = summarize(
        args.summary_csv,
        args.samples_csv,
        capacity_wh,
        nominal_capacity_wh=args.nominal_capacity_wh,
        battery_health_factor=args.battery_health_factor,
        capacity_reference_url=args.capacity_reference_url,
        low_battery_threshold=args.low_battery_threshold,
    )
    fields = [
        "model_variant",
        "input_shape",
        "runtime",
        "precision",
        "compute_units",
        "compute_unit_scope",
        "compute_unit_claim_boundary",
        "aggregation_level",
        "source_phase_count",
        "idle_subtraction_source",
        "duration_s",
        "iterations",
        "mean_latency_ms",
        "start_battery_level",
        "end_battery_level",
        "raw_battery_delta_fraction",
        "idle_rate_fraction_per_s",
        "idle_equivalent_delta_fraction",
        "idle_subtracted_delta_fraction",
        "battery_capacity_wh",
        "raw_avg_power_w_estimate",
        "idle_equivalent_avg_power_w_estimate",
        "idle_subtracted_avg_power_w_estimate",
        "energy_j_estimate",
        "energy_mj_per_inference_estimate",
        "status",
        "evidence_label",
        "claim_boundary",
    ]
    _write_csv(args.out_dir / "iphone_energy_discharge_summary.csv", rows, fields)
    with (args.out_dir / "iphone_energy_discharge_manifest.json").open("w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)


if __name__ == "__main__":
    main()
