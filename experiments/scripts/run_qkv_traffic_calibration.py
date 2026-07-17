from __future__ import annotations

import argparse
import json
import pathlib

from _common import REPO_ROOT, base_manifest, ensure_dir, load_json, read_csv, relative, sha256_file, write_csv, write_json
from hpat_eval.p1 import P1_CLAIM_BOUNDARY, QKV_CALIBRATED_FIELDS, qkv_calibrated_rows


def _torch_hook_rows(path: pathlib.Path) -> int:
    try:
        return sum(1 for row in read_csv(path) if row.get("trace_source") == "torch_hooks")
    except Exception:
        return 0


def _operator_activity_path(output_dir: pathlib.Path, explicit: pathlib.Path | None) -> pathlib.Path | None:
    if explicit:
        return explicit if explicit.exists() and explicit.stat().st_size > 0 else None
    candidates = []
    candidates.extend(
        [
            output_dir / "tables" / "mobilevit_operator_activity.csv",
            REPO_ROOT / "tables" / "mobilevit_operator_activity.csv",
        ]
    )
    existing = [path for path in candidates if path.exists() and path.stat().st_size > 0]
    for path in existing:
        if _torch_hook_rows(path) > 0:
            return path
    return existing[0] if existing else None


def run(
    output_dir: pathlib.Path,
    config_path: pathlib.Path,
    operator_activity_csv: pathlib.Path | None = None,
    trace_mode: str = "auto",
) -> dict[str, pathlib.Path]:
    ensure_dir(output_dir)
    tables_dir = ensure_dir(output_dir / "tables")
    config = load_json(config_path)
    operator_path = _operator_activity_path(output_dir, operator_activity_csv)
    operator_rows = read_csv(operator_path) if operator_path else []
    rows = qkv_calibrated_rows(config, operator_rows=operator_rows, trace_mode=trace_mode)

    out_csv = output_dir / "qkv_traffic_calibrated.csv"
    tables_csv = tables_dir / "qkv_traffic_calibrated.csv"
    project_csv = REPO_ROOT / "tables" / "qkv_traffic_calibrated.csv"
    manifest_path = output_dir / "qkv_traffic_calibration_manifest.json"
    write_csv(out_csv, rows, QKV_CALIBRATED_FIELDS)
    write_csv(tables_csv, rows, QKV_CALIBRATED_FIELDS)
    write_csv(project_csv, rows, QKV_CALIBRATED_FIELDS)

    manifest = base_manifest("qkv_traffic_calibration", "local/modelled P1 Q/K/V traffic calibration")
    manifest.update(
        {
            "status": "trace-backed" if any(row.get("trace_source") == "torch_hooks" for row in rows) else "proxy",
            "config": relative(config_path),
            "config_sha256": sha256_file(config_path),
            "operator_activity_csv": relative(operator_path) if operator_path else "",
            "operator_activity_csv_sha256": sha256_file(operator_path) if operator_path else None,
            "trace_mode": trace_mode,
            "outputs": [relative(out_csv), relative(tables_csv), relative(project_csv)],
            "row_count": len(rows),
            "traceability": (
                "Rows are derived from local torch/timm operator activity when hook rows are available; otherwise configured MobileViT variants and proxy settings are used."
            ),
            "claim_boundary": P1_CLAIM_BOUNDARY,
            "promotion_note": "Replace proxy token/config values with simulator-exported layer activity before using as calibrated physical-design evidence.",
            "caffeinate_used": False,
            "caffeinate_reason": "Not used; this is a short analytical/modelled traffic calibration run.",
        }
    )
    write_json(manifest_path, manifest)
    return {"csv": out_csv, "project_csv": project_csv, "manifest": manifest_path}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--config", default=str(REPO_ROOT / "experiments" / "config" / "hpat_experiment_config.json"))
    parser.add_argument("--operator-activity-csv", default="")
    parser.add_argument("--trace-mode", default="auto", choices=["auto", "config", "trace"])
    args = parser.parse_args()
    outputs = run(
        pathlib.Path(args.output_dir),
        pathlib.Path(args.config),
        pathlib.Path(args.operator_activity_csv) if args.operator_activity_csv else None,
        args.trace_mode,
    )
    print(json.dumps({k: relative(v) for k, v in outputs.items()}, indent=2))


if __name__ == "__main__":
    main()
