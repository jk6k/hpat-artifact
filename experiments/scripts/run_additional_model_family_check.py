from __future__ import annotations

import argparse
import json
import pathlib

from _common import REPO_ROOT, base_manifest, ensure_dir, load_json, relative, sha256_file, write_csv, write_json
from hpat_eval.activity_trace import trace_timm_operator_rows
from hpat_eval.mobilevit_loader import missing_packages
from hpat_eval.p2 import (
    ADDITIONAL_MODEL_OPERATOR_FIELDS,
    ADDITIONAL_MODEL_SUMMARY_FIELDS,
    P2_CLAIM_BOUNDARY,
    additional_family_trace_config,
    additional_model_family_summary_rows,
    attach_family_to_operator_rows,
)


def run(output_dir: pathlib.Path, config_path: pathlib.Path, device: str, precision: str) -> dict[str, pathlib.Path]:
    ensure_dir(output_dir)
    tables_dir = ensure_dir(output_dir / "tables")
    config = load_json(config_path)
    manifest = base_manifest("additional_model_family_check", "local/modelled P2 additional model-family mapping check")
    manifest.update(
        {
            "config": relative(config_path),
            "config_sha256": sha256_file(config_path),
            "requested_device": device,
            "precision": precision,
            "claim_boundary": P2_CLAIM_BOUNDARY,
            "caffeinate_used": False,
            "caffeinate_reason": "Not used; default additional-family hook trace is a short batch-1 pass.",
        }
    )

    operator_rows = []
    backend = ""
    device_reason = ""
    status = "blocked"
    blocked_reason = ""
    missing = missing_packages(["torch", "timm"])
    if missing:
        blocked_reason = f"Missing Python packages for torch/timm trace: {', '.join(missing)}"
    else:
        try:
            trace_config = additional_family_trace_config(config)
            traced_rows, trace_meta = trace_timm_operator_rows(trace_config, requested_device=device, precision=precision)
            operator_rows = attach_family_to_operator_rows(traced_rows, config)
            backend = str(trace_meta.get("backend", ""))
            device_reason = str(trace_meta.get("device_reason", ""))
            failures = trace_meta.get("failures") or []
            status = "ok" if operator_rows and not failures else ("partial" if operator_rows else "blocked")
            blocked_reason = "; ".join(f"{item.get('model')}: {item.get('reason')}" for item in failures)
            manifest["trace_meta"] = trace_meta
        except Exception as exc:
            blocked_reason = str(exc)
            status = "blocked"

    summary_rows = additional_model_family_summary_rows(
        operator_rows=operator_rows,
        config=config,
        backend=backend,
        precision=precision,
        status=status,
        blocked_reason=blocked_reason,
        device_reason=device_reason,
    )

    activity_csv = tables_dir / "additional_model_family_operator_activity.csv"
    summary_csv = tables_dir / "additional_model_family_operator_summary.csv"
    project_activity_csv = REPO_ROOT / "tables" / "additional_model_family_operator_activity.csv"
    project_summary_csv = REPO_ROOT / "tables" / "additional_model_family_operator_summary.csv"
    write_csv(activity_csv, operator_rows, ADDITIONAL_MODEL_OPERATOR_FIELDS)
    write_csv(summary_csv, summary_rows, ADDITIONAL_MODEL_SUMMARY_FIELDS)
    write_csv(project_activity_csv, operator_rows, ADDITIONAL_MODEL_OPERATOR_FIELDS)
    write_csv(project_summary_csv, summary_rows, ADDITIONAL_MODEL_SUMMARY_FIELDS)

    manifest_path = output_dir / "additional_model_family_check_manifest.json"
    manifest.update(
        {
            "status": status,
            "blocked_reason": blocked_reason,
            "backend": backend,
            "device_reason": device_reason,
            "outputs": [relative(activity_csv), relative(summary_csv), relative(project_activity_csv), relative(project_summary_csv)],
            "operator_row_count": len(operator_rows),
            "summary_row_count": len(summary_rows),
            "promotion_note": "Additional-family rows test mapping plausibility only; they do not support broad HPAT superiority claims.",
        }
    )
    write_json(manifest_path, manifest)
    return {
        "activity_csv": activity_csv,
        "summary_csv": summary_csv,
        "project_activity_csv": project_activity_csv,
        "project_summary_csv": project_summary_csv,
        "manifest": manifest_path,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--config", default=str(REPO_ROOT / "experiments" / "config" / "hpat_experiment_config.json"))
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "mps", "cuda"])
    parser.add_argument("--precision", default="fp32", choices=["fp32", "fp16", "bf16", "int8"])
    args = parser.parse_args()
    outputs = run(pathlib.Path(args.output_dir), pathlib.Path(args.config), args.device, args.precision)
    print(json.dumps({k: relative(v) for k, v in outputs.items()}, indent=2))


if __name__ == "__main__":
    main()
