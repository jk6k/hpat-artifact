from __future__ import annotations

import argparse
import json
import os
import pathlib
import shutil
import subprocess
import sys

from _common import REPO_ROOT, ensure_dir, relative, run_id, write_json


SCRIPTS = [
    "collect_environment.py",
    "run_mobilevit_baseline_probe.py",
    "run_edge_baseline_import.py",
    "run_mobilevit_activity_trace.py",
    "run_hpat_activity_export.py",
    "run_energy_accounting.py",
    "run_energy_unit_cost_calibration.py",
    "run_qkv_traffic_sensitivity.py",
    "run_qkv_traffic_calibration.py",
    "run_precision_sweep.py",
    "run_nonideality_sensitivity.py",
    "run_nonideality_accuracy_sweep.py",
    "run_scalability_sweep.py",
    "run_scalability_physical_proxy.py",
    "run_architecture_ablation_sweep.py",
    "run_p1_readiness_summary.py",
    "run_layout_area_feasibility_proxy.py",
    "run_thermal_tuning_stress.py",
    "run_public_edge_context_refresh.py",
    "run_additional_model_family_check.py",
    "run_p2_readiness_summary.py",
    "run_baseline_provenance_check.py",
    "run_evidence_strength_summary.py",
    "render_experiment_figures.py",
]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-root", default=str(REPO_ROOT / "experiments" / "results"))
    parser.add_argument("--config", default=str(REPO_ROOT / "experiments" / "config" / "hpat_experiment_config.json"))
    args = parser.parse_args()

    output_dir = ensure_dir(pathlib.Path(args.output_root) / run_id())
    ensure_dir(output_dir / "raw")
    ensure_dir(output_dir / "tables")
    ensure_dir(output_dir / "figures")
    logs_dir = ensure_dir(output_dir / "logs")
    shutil.copy2(args.config, output_dir / "config_snapshot.json")
    script_dir = pathlib.Path(__file__).resolve().parent
    results = []
    for script in SCRIPTS:
        cmd = [
            sys.executable,
            str(script_dir / script),
            "--output-dir",
            str(output_dir),
        ]
        if script != "collect_environment.py":
            cmd.extend(["--config", args.config])
        proc = subprocess.run(cmd, cwd=REPO_ROOT, text=True, capture_output=True)
        stdout_log = logs_dir / f"{pathlib.Path(script).stem}.stdout.log"
        stderr_log = logs_dir / f"{pathlib.Path(script).stem}.stderr.log"
        stdout_log.write_text(proc.stdout, encoding="utf-8")
        stderr_log.write_text(proc.stderr, encoding="utf-8")
        results.append(
            {
                "script": script,
                "returncode": proc.returncode,
                "stdout_log": relative(stdout_log),
                "stderr_log": relative(stderr_log),
            }
        )
        if proc.returncode != 0:
            break

    summary = {
        "output_dir": relative(output_dir),
        "python": sys.executable,
        "config_snapshot": relative(output_dir / "config_snapshot.json"),
        "results": results,
        "all_passed": all(r["returncode"] == 0 for r in results),
        "caffeinate_used": os.environ.get("HPAT_CAFFEINATE_USED") == "1",
        "caffeinate_reason": (
            "Caller set HPAT_CAFFEINATE_USED=1; command was expected to be wrapped in caffeinate."
            if os.environ.get("HPAT_CAFFEINATE_USED") == "1"
            else "Not used or not recorded; run_all default scripts are short unless real torch/timm profiling is enabled."
        ),
    }
    write_json(output_dir / "run_all_summary.json", summary)
    print(json.dumps({"output_dir": relative(output_dir), "all_passed": summary["all_passed"]}, indent=2))
    if not summary["all_passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
