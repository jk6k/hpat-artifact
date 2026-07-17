from __future__ import annotations

import argparse
import json
import pathlib

from _common import REPO_ROOT, base_manifest, ensure_dir, load_json, relative, sha256_file, write_csv, write_json
from hpat_eval.p1 import ARCHITECTURE_ABLATION_FIELDS, P1_CLAIM_BOUNDARY, architecture_ablation_rows


def run(output_dir: pathlib.Path, config_path: pathlib.Path) -> dict[str, pathlib.Path]:
    ensure_dir(output_dir)
    tables_dir = ensure_dir(output_dir / "tables")
    config = load_json(config_path)
    rows = architecture_ablation_rows(config)

    tables_csv = tables_dir / "hpat_architecture_ablation.csv"
    project_csv = REPO_ROOT / "tables" / "hpat_architecture_ablation.csv"
    write_csv(tables_csv, rows, ARCHITECTURE_ABLATION_FIELDS)
    write_csv(project_csv, rows, ARCHITECTURE_ABLATION_FIELDS)

    manifest_path = output_dir / "architecture_ablation_manifest.json"
    manifest = base_manifest("architecture_ablation_sweep", "local/modelled P1 architecture ablation")
    manifest.update(
        {
            "status": "proxy",
            "config": relative(config_path),
            "config_sha256": sha256_file(config_path),
            "outputs": [relative(tables_csv), relative(project_csv)],
            "row_count": len(rows),
            "baseline": {
                "weight_mode": "resident",
                "broadcast_enabled": True,
                "wavelengths": 16,
                "pdpu_banks": 2,
                "tiles": 2,
                "bit_width": 8,
                "electronic_remainder_included": True,
                "calibration_interval_inferences": 1000,
            },
            "claim_boundary": P1_CLAIM_BOUNDARY,
            "promotion_note": "Ablation trends are deterministic model/proxy sensitivities, not measured hardware results.",
            "caffeinate_used": False,
            "caffeinate_reason": "Not used; this is a short analytical/modelled ablation run.",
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
