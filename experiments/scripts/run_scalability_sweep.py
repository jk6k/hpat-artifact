from __future__ import annotations

import argparse
import json
import pathlib

from _common import REPO_ROOT, base_manifest, ensure_dir, load_json, relative, sha256_file, write_csv, write_json
from hpat_eval.scalability import SCALABILITY_FIELDS, scalability_rows


def run(output_dir: pathlib.Path, config_path: pathlib.Path) -> dict[str, pathlib.Path]:
    ensure_dir(output_dir)
    tables_dir = ensure_dir(output_dir / "tables")
    config = load_json(config_path)
    rows = scalability_rows(config)
    out_csv = tables_dir / "scalability_sweep.csv"
    project_csv = REPO_ROOT / "tables" / "scalability_sweep.csv"
    write_csv(out_csv, rows, SCALABILITY_FIELDS)
    write_csv(project_csv, rows, SCALABILITY_FIELDS)
    manifest_path = output_dir / "scalability_sweep_manifest.json"
    manifest = base_manifest("scalability_sweep", "modelled scalability sensitivity")
    manifest.update(
        {
            "config": relative(config_path),
            "config_sha256": sha256_file(config_path),
            "outputs": [relative(out_csv), relative(project_csv)],
            "row_count": len(rows),
            "promotion_note": "Modelled scalability only; not layout closure, fabricated deployment, or physical thermal validation.",
            "caffeinate_used": False,
            "caffeinate_reason": "Not used; this is a short analytical/modelled sweep.",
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
