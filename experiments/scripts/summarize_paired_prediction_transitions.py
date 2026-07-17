from __future__ import annotations

import argparse
import csv
import pathlib
from collections import defaultdict
from typing import Any

from _common import is_project_table_path, project_writes_enabled, write_csv


FIELDS = [
    "variant",
    "effect",
    "sweep_variable",
    "sweep_value",
    "trial_count",
    "sample_count",
    "new_error_rate_mean",
    "new_error_rate_p05",
    "new_error_rate_p50",
    "new_error_rate_p95",
    "recovery_rate_mean",
    "recovery_rate_p05",
    "recovery_rate_p50",
    "recovery_rate_p95",
    "net_top1_drop_mean",
    "prediction_change_rate_mean",
    "seeds",
    "metric_definition",
    "claim_boundary",
]


def quantile(values: list[float], q: float) -> float:
    ordered = sorted(values)
    if not ordered:
        return 0.0
    position = (len(ordered) - 1) * q
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    fraction = position - lower
    return ordered[lower] * (1.0 - fraction) + ordered[upper] * fraction


def summarize(input_path: pathlib.Path) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str, str, str, int], list[dict[str, str]]] = defaultdict(list)
    with input_path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            key = (
                row["variant"],
                row["effect"],
                row["sweep_variable"],
                row["sweep_value"],
                int(row["trial_seed"]),
            )
            grouped[key].append(row)

    by_severity: dict[tuple[str, str, str, str], list[dict[str, float | int]]] = defaultdict(list)
    for (variant, effect, variable, value, seed), rows in grouped.items():
        labelled = [row for row in rows if row["clean_correct_top1"] != "" and row["perturbed_correct_top1"] != ""]
        denominator = max(len(labelled), 1)
        new_errors = sum(int(row["clean_correct_top1"]) == 1 and int(row["perturbed_correct_top1"]) == 0 for row in labelled)
        recoveries = sum(int(row["clean_correct_top1"]) == 0 and int(row["perturbed_correct_top1"]) == 1 for row in labelled)
        changes = sum(int(row["changed"]) for row in labelled)
        by_severity[(variant, effect, variable, value)].append(
            {
                "seed": seed,
                "sample_count": len(labelled),
                "new_error_rate": 100.0 * new_errors / denominator,
                "recovery_rate": 100.0 * recoveries / denominator,
                "net_drop": 100.0 * (new_errors - recoveries) / denominator,
                "change_rate": 100.0 * changes / denominator,
            }
        )

    output: list[dict[str, Any]] = []
    for (variant, effect, variable, value), trials in sorted(
        by_severity.items(), key=lambda item: (item[0][0], item[0][1], float(item[0][3]))
    ):
        new_errors = [float(trial["new_error_rate"]) for trial in trials]
        recoveries = [float(trial["recovery_rate"]) for trial in trials]
        net_drops = [float(trial["net_drop"]) for trial in trials]
        changes = [float(trial["change_rate"]) for trial in trials]
        output.append(
            {
                "variant": variant,
                "effect": effect,
                "sweep_variable": variable,
                "sweep_value": value,
                "trial_count": len(trials),
                "sample_count": int(trials[0]["sample_count"]),
                "new_error_rate_mean": f"{sum(new_errors) / len(new_errors):.4f}",
                "new_error_rate_p05": f"{quantile(new_errors, 0.05):.4f}",
                "new_error_rate_p50": f"{quantile(new_errors, 0.50):.4f}",
                "new_error_rate_p95": f"{quantile(new_errors, 0.95):.4f}",
                "recovery_rate_mean": f"{sum(recoveries) / len(recoveries):.4f}",
                "recovery_rate_p05": f"{quantile(recoveries, 0.05):.4f}",
                "recovery_rate_p50": f"{quantile(recoveries, 0.50):.4f}",
                "recovery_rate_p95": f"{quantile(recoveries, 0.95):.4f}",
                "net_top1_drop_mean": f"{sum(net_drops) / len(net_drops):.4f}",
                "prediction_change_rate_mean": f"{sum(changes) / len(changes):.4f}",
                "seeds": ",".join(str(int(trial["seed"])) for trial in trials),
                "metric_definition": "percentage of all labelled samples that are clean-correct and perturbed-wrong; recovery and net-drop columns retained",
                "claim_boundary": "Imagenette-160 subset paired diagnostic; not full ImageNet or measured-device robustness",
            }
        )
    return output


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    input_path = pathlib.Path(args.input)
    output_path = pathlib.Path(args.output)
    if is_project_table_path(output_path) and not project_writes_enabled():
        parser.error(
            "writing repository tables requires explicit HPAT_WRITE_PROJECT_TABLES=1; "
            "choose an isolated --output path"
        )
    rows = summarize(input_path)
    write_csv(output_path, rows, FIELDS)
    print(output_path)


if __name__ == "__main__":
    main()
