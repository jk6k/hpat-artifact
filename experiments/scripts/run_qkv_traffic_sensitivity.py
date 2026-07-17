from __future__ import annotations

import argparse
import json
import pathlib
from typing import Any

from _common import REPO_ROOT, base_manifest, ensure_dir, load_json, relative, sha256_file, write_csv, write_json
from hpat_eval.traffic import QKV_TRAFFIC_FIELDS, qkv_traffic_rows


def run(output_dir: pathlib.Path, config_path: pathlib.Path) -> dict[str, pathlib.Path]:
    ensure_dir(output_dir)
    tables_dir = ensure_dir(output_dir / "tables")
    config = load_json(config_path)
    rows = qkv_traffic_rows(config)

    out_csv = output_dir / "qkv_traffic_sensitivity.csv"
    tables_csv = tables_dir / "qkv_traffic_sensitivity.csv"
    project_csv = REPO_ROOT / "tables" / "qkv_traffic_sensitivity.csv"
    manifest_path = output_dir / "qkv_traffic_manifest.json"
    write_csv(out_csv, rows, QKV_TRAFFIC_FIELDS)
    write_csv(tables_csv, rows, QKV_TRAFFIC_FIELDS)
    write_csv(project_csv, rows, QKV_TRAFFIC_FIELDS)
    manifest = base_manifest("qkv_traffic_sensitivity", "analytical sensitivity")
    manifest.update(
        {
            "formula": "B_QKV = N*d*b_a + 3*N*d*b_o + optional weight streaming/programming + explicit bus term",
            "config": relative(config_path),
            "config_sha256": sha256_file(config_path),
            "outputs": [relative(out_csv), relative(tables_csv), relative(project_csv)],
            "promotion_note": "Replace token counts, heads, bit widths, and programming mode with final simulator/model config before paper-facing quantitative claims.",
            "caffeinate_used": False,
            "caffeinate_reason": "Not used; this is a short analytical smoke run.",
        }
    )
    write_json(manifest_path, manifest)
    return {"csv": out_csv, "project_csv": project_csv, "manifest": manifest_path}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--config", default=str(REPO_ROOT / "experiments" / "config" / "hpat_experiment_config.json"))
    args = parser.parse_args()
    outputs = run(pathlib.Path(args.output_dir), pathlib.Path(args.config))
    print(json.dumps({k: relative(v) for k, v in outputs.items()}, indent=2))


if __name__ == "__main__":
    main()
