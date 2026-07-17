from __future__ import annotations

import argparse
import json
import pathlib

from _common import REPO_ROOT, base_manifest, ensure_dir, relative, write_csv, write_json, write_text
from hpat_eval.e_local import (
    E_LOCAL_CLAIM_BOUNDARY,
    E_LOCAL_READINESS_FIELDS,
    e_local_readiness_markdown,
    e_local_readiness_rows,
)


def run(output_dir: pathlib.Path, config_path: pathlib.Path) -> dict[str, pathlib.Path]:
    ensure_dir(output_dir)
    tables_dir = ensure_dir(output_dir / "tables")
    rows = e_local_readiness_rows(REPO_ROOT, output_dir)
    overall_ready_with_limitations = all(row["status"] in {"ready_with_limitations", "blocked"} for row in rows)
    ready_count = sum(row["status"] == "ready_with_limitations" for row in rows)

    csv_path = tables_dir / "e_local_readiness_summary.csv"
    project_csv = REPO_ROOT / "tables" / "e_local_readiness_summary.csv"
    json_path = tables_dir / "e_local_readiness_summary.json"
    project_json = REPO_ROOT / "tables" / "e_local_readiness_summary.json"
    md_path = tables_dir / "e_local_readiness_summary.md"
    project_md = REPO_ROOT / "tables" / "e_local_readiness_summary.md"
    write_csv(csv_path, rows, E_LOCAL_READINESS_FIELDS)
    write_csv(project_csv, rows, E_LOCAL_READINESS_FIELDS)
    payload = {
        "schema_version": "e-local-readiness-v1",
        "overall_ready_with_limitations": overall_ready_with_limitations,
        "ready_lane_count": ready_count,
        "lane_count": len(rows),
        "claim_boundary": E_LOCAL_CLAIM_BOUNDARY,
        "lanes": rows,
    }
    write_json(json_path, payload)
    write_json(project_json, payload)
    text = e_local_readiness_markdown(rows)
    md_path.write_text(text, encoding="utf-8")
    write_text(project_md, text)

    manifest_path = output_dir / "e_local_readiness_summary_manifest.json"
    manifest = base_manifest("e_local_readiness_summary", "E-local readiness gate for ASP-DAC strengthening")
    manifest.update(
        {
            "status": "ready_with_limitations" if ready_count else "blocked",
            "config": relative(config_path),
            "outputs": [
                relative(csv_path),
                relative(project_csv),
                relative(json_path),
                relative(project_json),
                relative(md_path),
                relative(project_md),
            ],
            "overall_ready_with_limitations": overall_ready_with_limitations,
            "ready_lane_count": ready_count,
            "lane_count": len(rows),
            "claim_boundary": E_LOCAL_CLAIM_BOUNDARY,
            "promotion_note": "E-local readiness complements, but does not override, P0 no-silicon readiness.",
            "caffeinate_used": False,
            "caffeinate_reason": "Not used; this is a short readiness summarization run.",
        }
    )
    write_json(manifest_path, manifest)
    return {
        "csv": csv_path,
        "project_csv": project_csv,
        "json": json_path,
        "project_json": project_json,
        "md": md_path,
        "project_md": project_md,
        "manifest": manifest_path,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--config", default=str(REPO_ROOT / "experiments" / "config" / "hpat_experiment_config.json"))
    args = parser.parse_args()
    outputs = run(pathlib.Path(args.output_dir), pathlib.Path(args.config))
    print(json.dumps({key: relative(value) for key, value in outputs.items()}, indent=2))


if __name__ == "__main__":
    main()
