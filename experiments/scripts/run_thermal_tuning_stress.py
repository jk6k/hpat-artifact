from __future__ import annotations

import argparse
import json
import pathlib

from _common import REPO_ROOT, base_manifest, ensure_dir, load_json, relative, sha256_file, write_csv, write_json
from hpat_eval.p2 import P2_CLAIM_BOUNDARY, THERMAL_STRESS_FIELDS, thermal_tuning_stress_rows


def run(output_dir: pathlib.Path, config_path: pathlib.Path) -> dict[str, pathlib.Path]:
    ensure_dir(output_dir)
    tables_dir = ensure_dir(output_dir / "tables")
    config = load_json(config_path)
    rows = thermal_tuning_stress_rows(config)

    tables_csv = tables_dir / "thermal_tuning_stress.csv"
    project_csv = REPO_ROOT / "tables" / "thermal_tuning_stress.csv"
    write_csv(tables_csv, rows, THERMAL_STRESS_FIELDS)
    write_csv(project_csv, rows, THERMAL_STRESS_FIELDS)

    manifest_path = output_dir / "thermal_tuning_stress_manifest.json"
    manifest = base_manifest("thermal_tuning_stress", "local/modelled P2 thermal tuning stress proxy")
    manifest.update(
        {
            "status": "proxy",
            "config": relative(config_path),
            "config_sha256": sha256_file(config_path),
            "outputs": [relative(tables_csv), relative(project_csv)],
            "row_count": len(rows),
            "claim_boundary": P2_CLAIM_BOUNDARY,
            "promotion_note": "Thermal rows bound tuning stress as a proxy only; no packaged-device thermal measurement or validation is implied.",
            "caffeinate_used": False,
            "caffeinate_reason": "Not used; this is a short analytical/modelled thermal stress run.",
        }
    )
    write_json(manifest_path, manifest)
    return {"csv": tables_csv, "project_csv": project_csv, "manifest": manifest_path}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--config", default=str(REPO_ROOT / "experiments" / "config" / "hpat_experiment_config.json"))
    args = parser.parse_args()
    outputs = run(pathlib.Path(args.output_dir), pathlib.Path(args.config))
    print(json.dumps({k: relative(v) for k, v in outputs.items()}, indent=2))


if __name__ == "__main__":
    main()
