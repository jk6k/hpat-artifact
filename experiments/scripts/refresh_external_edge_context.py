from __future__ import annotations

import argparse
import json
import pathlib

from _common import REPO_ROOT, base_manifest, ensure_dir, relative, write_csv, write_json, write_text
from hpat_eval.e_local import (
    EDGE_MOBILE_BASELINE_STATUS_FIELDS,
    E_LOCAL_CLAIM_BOUNDARY,
    EXTERNAL_CONTEXT_EVIDENCE_LABEL,
    EXTERNAL_EDGE_CONTEXT_FIELDS,
    EXTERNAL_EDGE_CONTEXT_SOURCE_FIELDS,
    EXTERNAL_EDGE_CONTEXT_VERIFIED_FIELDS,
)
from hpat_eval.p2 import public_edge_context_rows, public_edge_context_source_rows


def _filter(row: dict, fields: list[str]) -> dict:
    return {field: row.get(field, "") for field in fields}


def _boundary_markdown(rows: list[dict]) -> str:
    lines = [
        "# External Edge/Mobile Context Claim Boundary",
        "",
        "Status: E-local literature/official-benchmark context only.",
        "",
        "These rows contextualize mobile and edge inference pressure. They are not author-measured HPAT baselines and must not be used to compute HPAT speedup.",
        "",
        "Author-measured edge/mobile baseline status: blocked until real device logs from the authors' measurement setup are supplied. External public data cannot be relabeled as author-measured evidence.",
        "",
        "| Source | Evidence tier | HPAT use |",
        "|---|---|---|",
    ]
    for row in rows:
        lines.append(f"| {row['source']} | {row['evidence_tier']} | {row['hpat_use']} |")
    lines.extend(["", f"Claim boundary: {E_LOCAL_CLAIM_BOUNDARY}", ""])
    return "\n".join(lines)


def _baseline_status_rows() -> list[dict[str, str]]:
    return [
        {
            "lane": "author_measured_edge_mobile_baseline",
            "status": "blocked_no_author_device_logs",
            "evidence_tier": "not claimable",
            "claim_eligible_for_speedup": "false",
            "artifact": "",
            "safe_use": "No paper-facing author-measured edge/mobile baseline claim until raw device/runtime/precision logs are supplied.",
            "must_not_imply": "author-measured HPAT edge/mobile baseline, author-measured mobile/edge deployment, or measured HPAT speedup",
            "external_data_label": "none",
            "claim_boundary": E_LOCAL_CLAIM_BOUNDARY,
        },
        {
            "lane": "external_public_edge_mobile_context",
            "status": "context_ready",
            "evidence_tier": "external_public_context",
            "claim_eligible_for_speedup": "false",
            "artifact": "tables/external_edge_mobile_context.csv",
            "safe_use": "Use for mobile/edge motivation, related-work context, and evaluation-methodology framing only.",
            "must_not_imply": "author-measured HPAT edge/mobile baseline, direct HPAT speedup comparison, or superiority over submitted edge systems",
            "external_data_label": "external_public_context; source-specific public benchmark/literature context",
            "claim_boundary": E_LOCAL_CLAIM_BOUNDARY,
        },
    ]


def _verified_context_rows(rows: list[dict], source_rows: list[dict]) -> list[dict[str, str]]:
    source_type_by_id = {row.get("source_id", ""): row.get("source_type", "") for row in source_rows}
    verified: list[dict[str, str]] = []
    for row in rows:
        source_id = row.get("source_id", "")
        verified.append(
            {
                "source_id": source_id,
                "source_url": row.get("source_url_or_doi", ""),
                "verified_date": row.get("verified_date", ""),
                "source_type": source_type_by_id.get(source_id, row.get("evidence_tier", "")),
                "metric_scope": row.get("measurement_scope", ""),
                "device_platform": row.get("device_platform", ""),
                "task_scope": row.get("model_task", ""),
                "safe_use": "External context for mobile/edge motivation and methodology framing only.",
                "must_not_imply": (
                    "author-measured HPAT edge/mobile baseline, measured HPAT speedup, "
                    "or superiority over public edge systems"
                ),
                "external_data_label": "external_public_context; not author-measured HPAT baseline",
                "claim_boundary": E_LOCAL_CLAIM_BOUNDARY,
            }
        )
    return verified


def run(output_dir: pathlib.Path, config_path: pathlib.Path) -> dict[str, pathlib.Path]:
    ensure_dir(output_dir)
    tables_dir = ensure_dir(output_dir / "tables")
    rows = public_edge_context_rows()
    verified_date = rows[0]["verified_date"] if rows else ""
    source_rows = public_edge_context_source_rows(verified_date)
    rows = [_filter(row, EXTERNAL_EDGE_CONTEXT_FIELDS) for row in rows]
    source_rows = [_filter(row, EXTERNAL_EDGE_CONTEXT_SOURCE_FIELDS) for row in source_rows]
    verified_rows = _verified_context_rows(rows, source_rows)

    context_csv = tables_dir / "external_edge_mobile_context.csv"
    verified_csv = tables_dir / "external_edge_context_verified.csv"
    sources_csv = tables_dir / "external_edge_context_sources.csv"
    boundary_md = tables_dir / "external_edge_context_claim_boundary.md"
    status_csv = tables_dir / "edge_mobile_baseline_status.csv"
    project_context_csv = REPO_ROOT / "tables" / "external_edge_mobile_context.csv"
    project_verified_csv = REPO_ROOT / "tables" / "external_edge_context_verified.csv"
    project_sources_csv = REPO_ROOT / "tables" / "external_edge_context_sources.csv"
    project_boundary_md = REPO_ROOT / "tables" / "external_edge_context_claim_boundary.md"
    project_status_csv = REPO_ROOT / "tables" / "edge_mobile_baseline_status.csv"
    status_rows = _baseline_status_rows()
    write_csv(context_csv, rows, EXTERNAL_EDGE_CONTEXT_FIELDS)
    write_csv(project_context_csv, rows, EXTERNAL_EDGE_CONTEXT_FIELDS)
    write_csv(verified_csv, verified_rows, EXTERNAL_EDGE_CONTEXT_VERIFIED_FIELDS)
    write_csv(project_verified_csv, verified_rows, EXTERNAL_EDGE_CONTEXT_VERIFIED_FIELDS)
    write_csv(sources_csv, source_rows, EXTERNAL_EDGE_CONTEXT_SOURCE_FIELDS)
    write_csv(project_sources_csv, source_rows, EXTERNAL_EDGE_CONTEXT_SOURCE_FIELDS)
    write_csv(status_csv, status_rows, EDGE_MOBILE_BASELINE_STATUS_FIELDS)
    write_csv(project_status_csv, status_rows, EDGE_MOBILE_BASELINE_STATUS_FIELDS)
    text = _boundary_markdown(rows)
    boundary_md.write_text(text, encoding="utf-8")
    write_text(project_boundary_md, text)

    manifest_path = output_dir / "external_edge_context_manifest.json"
    manifest = base_manifest("external_edge_context", EXTERNAL_CONTEXT_EVIDENCE_LABEL)
    manifest.update(
        {
            "status": "context_ready",
            "config": relative(config_path),
            "outputs": [
                relative(context_csv),
                relative(project_context_csv),
                relative(verified_csv),
                relative(project_verified_csv),
                relative(sources_csv),
                relative(project_sources_csv),
                relative(boundary_md),
                relative(project_boundary_md),
                relative(status_csv),
                relative(project_status_csv),
            ],
            "row_count": len(rows),
            "verified_context_row_count": len(verified_rows),
            "source_row_count": len(source_rows),
            "baseline_status_rows": len(status_rows),
            "verified_date": verified_date,
            "claim_boundary": E_LOCAL_CLAIM_BOUNDARY,
            "promotion_note": "Use only as mobile/edge motivation and methodology context; never compute HPAT speedup from these rows. Author-measured edge/mobile baseline remains blocked without real device logs.",
            "caffeinate_used": False,
            "caffeinate_reason": "Not used; this is a short static context refresh.",
        }
    )
    write_json(manifest_path, manifest)
    return {
        "context_csv": context_csv,
        "project_context_csv": project_context_csv,
        "verified_csv": verified_csv,
        "project_verified_csv": project_verified_csv,
        "sources_csv": sources_csv,
        "project_sources_csv": project_sources_csv,
        "boundary_md": boundary_md,
        "project_boundary_md": project_boundary_md,
        "status_csv": status_csv,
        "project_status_csv": project_status_csv,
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
