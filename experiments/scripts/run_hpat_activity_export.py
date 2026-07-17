from __future__ import annotations

import argparse
import json
import pathlib
from typing import Any

from _common import REPO_ROOT, base_manifest, ensure_dir, load_json, read_csv, relative, sha256_file, write_csv, write_json
from hpat_eval.activity_trace import HPAT_ACTIVITY_FIELDS, activity_from_operator_rows, proxy_operator_rows
from hpat_eval.energy_model import ENERGY_COMPONENT_FIELDS, PER_LAYER_ENERGY_FIELDS, component_energy_rows, resolve_unit_costs
from hpat_eval.schemas import normalize_hpat_activity_rows


def _load_operator_rows(path: pathlib.Path, config: dict) -> tuple[list[dict], str]:
    if path.exists():
        return read_csv(path), "operator activity CSV"
    return proxy_operator_rows(config, backend="activity-export proxy", precision="fp32"), "generated config proxy"


def run(
    output_dir: pathlib.Path,
    config_path: pathlib.Path,
    activity_csv: pathlib.Path | None,
    operator_activity_csv: pathlib.Path | None,
    unit_costs_json: pathlib.Path | None = None,
) -> dict[str, pathlib.Path]:
    ensure_dir(output_dir)
    raw_dir = ensure_dir(output_dir / "raw")
    tables_dir = ensure_dir(output_dir / "tables")
    config = load_json(config_path)
    unit_cost_payload: dict[str, Any] | None = None
    if unit_costs_json:
        unit_cost_payload = load_json(unit_costs_json)
    unit_costs, unit_cost_meta = resolve_unit_costs(config, unit_cost_payload)
    manifest = base_manifest("hpat_activity_export", "model/config-derived or simulator-exported activity")
    manifest_path = output_dir / "hpat_energy_manifest.json"
    manifest.update(
        {
            "config": relative(config_path),
            "config_sha256": sha256_file(config_path),
            "unit_costs_json": relative(unit_costs_json) if unit_costs_json else "",
            "unit_costs_json_sha256": sha256_file(unit_costs_json) if unit_costs_json else None,
            "unit_costs": unit_cost_meta,
            "caffeinate_used": False,
            "caffeinate_reason": "Not used; activity export path is a short parsing/modelled accounting run.",
        }
    )

    if activity_csv and activity_csv.exists():
        try:
            activity_rows = normalize_hpat_activity_rows(read_csv(activity_csv))
        except ValueError as exc:
            manifest.update(
                {
                    "status": "blocked",
                    "evidence_label": "blocked invalid simulator activity export",
                    "activity_source": "simulator_export",
                    "activity_source_path": relative(activity_csv),
                    "activity_source_sha256": sha256_file(activity_csv),
                    "blocked_reason": str(exc),
                    "promotion_note": "Fix the simulator export schema before using it for calibrated energy accounting.",
                }
            )
            write_json(manifest_path, manifest)
            raise
        if not unit_cost_meta["values_complete"] or not unit_cost_meta["metadata_complete"]:
            missing_parts = []
            if not unit_cost_meta["values_complete"]:
                missing_parts.append("missing explicit unit-cost keys: " + ", ".join(unit_cost_meta["missing_explicit_keys"]))
            if not unit_cost_meta["metadata_complete"]:
                formatted = [
                    f"{key}({','.join(fields)})"
                    for key, fields in unit_cost_meta["missing_metadata"].items()
                ]
                missing_parts.append("missing unit-cost metadata: " + "; ".join(formatted))
            manifest.update(
                {
                    "status": "blocked",
                    "evidence_label": "blocked incomplete unit-cost parameters or provenance metadata",
                    "activity_source": "simulator_export",
                    "activity_source_path": relative(activity_csv),
                    "activity_source_sha256": sha256_file(activity_csv),
                    "blocked_reason": " | ".join(missing_parts),
                    "promotion_note": "Provide every required unit-cost value, unit, source, technology assumption, precision, and scope note before calibrated energy accounting.",
                }
            )
            write_json(manifest_path, manifest)
            raise ValueError(manifest["blocked_reason"])
        raw_activity_out = raw_dir / "hpat_simulator_activity.csv"
        write_csv(raw_activity_out, activity_rows, HPAT_ACTIVITY_FIELDS)
        source_label = "modelled from simulator activity counts and explicit unit costs"
        normalize = False
        activity_source = "simulator_export"
        evidence_tier = "local/modelled simulator-activity energy"
        unit_cost_status = "complete_metadata_claim_eligible"
        manifest.update(
            {
                "status": "ok",
                "evidence_label": source_label,
                "activity_source": activity_source,
                "activity_source_path": relative(activity_csv),
                "activity_source_sha256": sha256_file(activity_csv),
                "raw_activity_copy": relative(raw_activity_out),
                "promotion_note": (
                    "Energy may be described as modelled from simulator activity counts and explicit unit costs. "
                    "It is still not silicon-measured energy."
                ),
            }
        )
    else:
        op_csv = operator_activity_csv or output_dir / "tables" / "mobilevit_operator_activity.csv"
        op_rows, source = _load_operator_rows(op_csv, config)
        activity_rows = activity_from_operator_rows(op_rows, config)
        source_label = (
            "local torch/timm hook trace-derived HPAT activity proxy"
            if any(row.get("trace_source") == "torch_hooks" for row in op_rows)
            else "model/config-derived activity proxy"
        )
        normalize = True
        activity_source = "proxy_hook_trace"
        evidence_tier = "local/modelled proxy"
        unit_cost_status = "not_claim_calibrated"
        manifest.update(
            {
                "status": "proxy",
                "evidence_label": source_label + "; normalized/modelled",
                "activity_source": activity_source,
                "activity_proxy_source": source,
                "blocked_reason": "No HPAT simulator/exported activity CSV was provided.",
                "promotion_note": "Energy remains normalized/modelled until HPAT simulator activity counts are supplied.",
            }
        )

    component_rows, per_layer_rows = component_energy_rows(
        activity_rows,
        config,
        normalize_to_envelope=normalize,
        source_label=source_label,
        unit_costs=unit_costs,
        activity_source=activity_source,
        unit_cost_status=unit_cost_status,
        evidence_tier=evidence_tier,
    )
    activity_out = output_dir / "hpat_activity_by_layer.csv"
    component_out = output_dir / "hpat_energy_by_component.csv"
    layer_energy_out = output_dir / "hpat_energy_by_layer.csv"
    tables_component_out = tables_dir / "hpat_energy_by_component.csv"
    tables_layer_energy_out = tables_dir / "hpat_energy_by_layer.csv"
    project_component_out = REPO_ROOT / "tables" / "hpat_energy_by_component.csv"
    project_layer_energy_out = REPO_ROOT / "tables" / "hpat_energy_by_layer.csv"
    write_csv(activity_out, activity_rows, HPAT_ACTIVITY_FIELDS)
    write_csv(component_out, component_rows, ENERGY_COMPONENT_FIELDS)
    write_csv(layer_energy_out, per_layer_rows, PER_LAYER_ENERGY_FIELDS)
    write_csv(tables_component_out, component_rows, ENERGY_COMPONENT_FIELDS)
    write_csv(tables_layer_energy_out, per_layer_rows, PER_LAYER_ENERGY_FIELDS)
    write_csv(project_component_out, component_rows, ENERGY_COMPONENT_FIELDS)
    write_csv(project_layer_energy_out, per_layer_rows, PER_LAYER_ENERGY_FIELDS)
    calibrated_out = None
    if not normalize:
        calibrated_out = REPO_ROOT / "tables" / "hpat_energy_by_component_calibrated.csv"
        write_csv(calibrated_out, component_rows, ENERGY_COMPONENT_FIELDS)
    output_list = [
        relative(activity_out),
        relative(component_out),
        relative(layer_energy_out),
        relative(tables_component_out),
        relative(tables_layer_energy_out),
        relative(project_component_out),
        relative(project_layer_energy_out),
    ]
    if calibrated_out:
        output_list.append(relative(calibrated_out))
    manifest.update(
        {
            "normalize_to_energy_envelope": normalize,
            "outputs": output_list,
            "activity_row_count": len(activity_rows),
            "component_row_count": len(component_rows),
            "unit_cost_status": unit_cost_status,
        }
    )
    write_json(manifest_path, manifest)
    return {
        "activity_csv": activity_out,
        "component_csv": component_out,
        "project_component_csv": project_component_out,
        "manifest": manifest_path,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--config", default=str(REPO_ROOT / "experiments" / "config" / "hpat_experiment_config.json"))
    parser.add_argument("--activity-csv", default="")
    parser.add_argument("--operator-activity-csv", default="")
    parser.add_argument("--unit-costs-json", default="")
    args = parser.parse_args()
    outputs = run(
        pathlib.Path(args.output_dir),
        pathlib.Path(args.config),
        pathlib.Path(args.activity_csv) if args.activity_csv else None,
        pathlib.Path(args.operator_activity_csv) if args.operator_activity_csv else None,
        pathlib.Path(args.unit_costs_json) if args.unit_costs_json else None,
    )
    print(json.dumps({k: relative(v) for k, v in outputs.items()}, indent=2))


if __name__ == "__main__":
    main()
