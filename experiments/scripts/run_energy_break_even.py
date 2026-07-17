from __future__ import annotations

import argparse
import json
import pathlib

from _common import (
    REPO_ROOT,
    base_manifest,
    ensure_dir,
    load_json,
    project_writes_enabled,
    read_csv,
    relative,
    sha256_file,
    write_csv,
    write_json,
)
from hpat_eval.e_local import (
    BREAK_EVEN_EVIDENCE_LABEL,
    E_LOCAL_CLAIM_BOUNDARY,
    ENERGY_ASSUMPTION_LEDGER_FIELDS,
    ENERGY_BREAK_EVEN_FIELDS,
    ENERGY_SENSITIVITY_RANK_FIELDS,
    energy_assumption_ledger_rows,
    energy_break_even_rows,
    energy_sensitivity_rank_rows,
)


def _first_existing(paths: list[pathlib.Path]) -> pathlib.Path:
    for path in paths:
        if path.exists() and path.stat().st_size > 0:
            return path
    return paths[-1]


def run(
    output_dir: pathlib.Path,
    config_path: pathlib.Path,
    component_csv: pathlib.Path | None,
    fig6_context_csv: pathlib.Path | None = None,
) -> dict[str, pathlib.Path]:
    ensure_dir(output_dir)
    tables_dir = ensure_dir(output_dir / "tables")
    _ = load_json(config_path)
    source = component_csv or _first_existing(
        [
            REPO_ROOT / "tables" / "hpat_energy_by_component_trace_driven.csv",
            REPO_ROOT / "tables" / "hpat_energy_by_component.csv",
        ]
    )
    fig6_source = fig6_context_csv
    manifest_path = output_dir / "energy_break_even_manifest.json"
    manifest = base_manifest("energy_break_even", BREAK_EVEN_EVIDENCE_LABEL)
    manifest.update(
        {
            "config": relative(config_path),
            "config_sha256": sha256_file(config_path),
            "component_source": relative(source),
            "component_source_sha256": sha256_file(source),
            "fig6_context_source": relative(fig6_source) if fig6_source else "",
            "fig6_context_source_sha256": sha256_file(fig6_source) if fig6_source else None,
            "claim_boundary": E_LOCAL_CLAIM_BOUNDARY,
            "caffeinate_used": False,
            "caffeinate_reason": "Not used; this is a short deterministic sensitivity sweep.",
        }
    )
    if not source.exists() or source.stat().st_size == 0:
        manifest.update(
            {
                "status": "blocked",
                "blocked_reason": "No HPAT component energy CSV exists for break-even analysis.",
                "promotion_note": "Run trace-driven activity or HPAT energy accounting first.",
            }
        )
        write_json(manifest_path, manifest)
        raise ValueError(manifest["blocked_reason"])
    if fig6_source is not None and (not fig6_source.exists() or fig6_source.stat().st_size == 0):
        manifest.update(
            {
                "status": "blocked",
                "blocked_reason": "The explicitly supplied Fig. 6 context table is missing or empty.",
                "promotion_note": "Supply a valid bounded reference-context table or omit the option.",
            }
        )
        write_json(manifest_path, manifest)
        raise ValueError(manifest["blocked_reason"])

    component_rows = read_csv(source)
    fig6_rows = read_csv(fig6_source) if fig6_source else []
    break_even = energy_break_even_rows(component_rows, fig6_rows)
    sensitivity = energy_sensitivity_rank_rows(component_rows)
    ledger = energy_assumption_ledger_rows()

    run_break_even = tables_dir / "energy_break_even_sweep.csv"
    run_sensitivity = tables_dir / "energy_sensitivity_rank.csv"
    run_ledger = tables_dir / "energy_assumption_ledger.csv"
    project_break_even = REPO_ROOT / "tables" / "energy_break_even_sweep.csv"
    project_sensitivity = REPO_ROOT / "tables" / "energy_sensitivity_rank.csv"
    project_ledger = REPO_ROOT / "tables" / "energy_assumption_ledger.csv"
    write_project = project_writes_enabled()
    write_csv(run_break_even, break_even, ENERGY_BREAK_EVEN_FIELDS)
    write_csv(project_break_even, break_even, ENERGY_BREAK_EVEN_FIELDS)
    write_csv(run_sensitivity, sensitivity, ENERGY_SENSITIVITY_RANK_FIELDS)
    write_csv(project_sensitivity, sensitivity, ENERGY_SENSITIVITY_RANK_FIELDS)
    write_csv(run_ledger, ledger, ENERGY_ASSUMPTION_LEDGER_FIELDS)
    write_csv(project_ledger, ledger, ENERGY_ASSUMPTION_LEDGER_FIELDS)

    manifest.update(
        {
            "status": "ready_with_limitations",
            "outputs": [
                relative(run_break_even),
                relative(run_sensitivity),
                relative(run_ledger),
            ]
            + (
                [relative(project_break_even), relative(project_sensitivity), relative(project_ledger)]
                if write_project
                else []
            ),
            "project_write_performed": write_project,
            "reference_context_available": bool(fig6_rows),
            "break_even_row_count": len(break_even),
            "sensitivity_row_count": len(sensitivity),
            "assumption_row_count": len(ledger),
            "promotion_note": (
                "Supports modelled assumption-region and sensitivity claims only. "
                "Reference comparisons are populated only when an explicit bounded context table is supplied."
            ),
        }
    )
    write_json(manifest_path, manifest)
    return {
        "break_even_csv": run_break_even,
        "project_break_even_csv": project_break_even,
        "sensitivity_csv": run_sensitivity,
        "project_sensitivity_csv": project_sensitivity,
        "assumption_ledger": run_ledger,
        "project_assumption_ledger": project_ledger,
        "manifest": manifest_path,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--config", default=str(REPO_ROOT / "experiments" / "config" / "hpat_experiment_config.json"))
    parser.add_argument("--component-csv", default="")
    parser.add_argument("--fig6-context-csv", default="")
    args = parser.parse_args()
    outputs = run(
        pathlib.Path(args.output_dir),
        pathlib.Path(args.config),
        pathlib.Path(args.component_csv) if args.component_csv else None,
        pathlib.Path(args.fig6_context_csv) if args.fig6_context_csv else None,
    )
    print(json.dumps({key: relative(value) for key, value in outputs.items()}, indent=2))


if __name__ == "__main__":
    main()
