from __future__ import annotations

import argparse
import json
import pathlib

from _common import REPO_ROOT, base_manifest, ensure_dir, load_json, relative, sha256_file, write_csv, write_json
from hpat_eval.p1 import P1_CLAIM_BOUNDARY, SCALABILITY_PHYSICAL_PROXY_FIELDS, scalability_physical_proxy_rows


def run(output_dir: pathlib.Path, config_path: pathlib.Path) -> dict[str, pathlib.Path]:
    ensure_dir(output_dir)
    tables_dir = ensure_dir(output_dir / "tables")
    config = load_json(config_path)
    rows = scalability_physical_proxy_rows(config)

    tables_csv = tables_dir / "scalability_physical_proxy.csv"
    project_csv = REPO_ROOT / "tables" / "scalability_physical_proxy.csv"
    write_csv(tables_csv, rows, SCALABILITY_PHYSICAL_PROXY_FIELDS)
    write_csv(project_csv, rows, SCALABILITY_PHYSICAL_PROXY_FIELDS)

    manifest_path = output_dir / "scalability_physical_proxy_manifest.json"
    manifest = base_manifest("scalability_physical_proxy", "local/modelled P1 scalability physical proxy")
    manifest.update(
        {
            "status": "proxy",
            "config": relative(config_path),
            "config_sha256": sha256_file(config_path),
            "outputs": [relative(tables_csv), relative(project_csv)],
            "row_count": len(rows),
            "claim_boundary": P1_CLAIM_BOUNDARY,
            "promotion_note": "Physical proxies expose resource pressure only; they are not floorplan, layout, thermal, or silicon validation.",
            "caffeinate_used": False,
            "caffeinate_reason": "Not used; this is a short analytical/modelled scalability proxy run.",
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
