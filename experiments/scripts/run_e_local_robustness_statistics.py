from __future__ import annotations

import argparse
import json
import pathlib
import random
from collections import defaultdict
from typing import Any

from _common import REPO_ROOT, base_manifest, ensure_dir, read_csv, relative, sha256_file, write_csv, write_json
from run_nonideality_accuracy_sweep import DATASET_CLAIM_BOUNDARY


EVIDENCE_LABEL = (
    "Imagenette validation external-public fixed-subset robustness statistics; "
    "derived from hook-injected MobileViT logits"
)

CLEAN_FIELDS = [
    "variant",
    "class_name",
    "synset",
    "sample_count",
    "clean_top1",
    "clean_top5",
    "evidence_label",
    "claim_boundary",
]

CLASSWISE_FIELDS = [
    "variant",
    "effect",
    "sweep_variable",
    "sweep_value",
    "class_name",
    "synset",
    "sample_count",
    "trial_count",
    "clean_top1_mean",
    "perturbed_top1_mean",
    "top1_drop_mean",
    "clean_top5_mean",
    "perturbed_top5_mean",
    "top5_drop_mean",
    "prediction_change_rate_mean",
    "margin_delta_mean",
    "top5_jaccard_mean",
    "evidence_label",
    "claim_boundary",
]

BOOTSTRAP_FIELDS = [
    "variant",
    "effect",
    "sweep_variable",
    "sweep_value",
    "metric",
    "bootstrap_repeats",
    "bootstrap_sample_cap",
    "sample_count",
    "trial_count",
    "mean",
    "p05",
    "p50",
    "p95",
    "evidence_label",
    "claim_boundary",
]

WORST_CLASS_FIELDS = [
    "variant",
    "effect",
    "sweep_variable",
    "worst_sweep_value",
    "worst_class_name",
    "worst_synset",
    "worst_top1_drop_mean",
    "worst_prediction_change_rate_mean",
    "sample_count",
    "trial_count",
    "evidence_label",
    "claim_boundary",
]

MARGIN_FIELDS = [
    "variant",
    "effect",
    "sweep_variable",
    "sweep_value",
    "sample_count",
    "trial_count",
    "margin_delta_mean",
    "margin_delta_p05",
    "margin_delta_p50",
    "margin_delta_p95",
    "top1_confidence_delta_mean",
    "top5_jaccard_mean",
    "evidence_label",
    "claim_boundary",
]


def _float(value: Any, default: float = 0.0) -> float:
    if value in ("", None):
        return default
    return float(value)


def _fmt(value: float, digits: int = 4) -> str:
    return f"{value:.{digits}f}"


def _mean(values: list[float]) -> float:
    return sum(values) / max(len(values), 1)


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    position = (len(ordered) - 1) * pct / 100.0
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    frac = position - lower
    return ordered[lower] * (1.0 - frac) + ordered[upper] * frac


def _latest_run_dir() -> pathlib.Path:
    result_root = REPO_ROOT / "experiments" / "results"
    candidates = sorted(
        [path for path in result_root.glob("run_*") if (path / "raw" / "nonideality_prediction_changes.csv").exists()],
        key=lambda path: path.name,
    )
    if not candidates:
        raise FileNotFoundError("No E-local run directory with nonideality raw outputs was found.")
    return candidates[-1]


def _source_path(run_dir: pathlib.Path, filename: str) -> pathlib.Path:
    candidate = run_dir / "raw" / filename
    if candidate.exists() and candidate.stat().st_size > 0:
        return candidate
    project_candidate = REPO_ROOT / "tables" / filename
    if project_candidate.exists() and project_candidate.stat().st_size > 0:
        return project_candidate
    return candidate


def _key(row: dict[str, str]) -> tuple[str, str, str, str]:
    return (row["variant"], row["effect"], row["sweep_variable"], row["sweep_value"])


def _class_key(row: dict[str, str]) -> tuple[str, str]:
    class_name = row.get("class_name", "").strip() or row.get("synset", "").strip() or f"label_{row.get('label', '')}"
    return class_name, row.get("synset", "").strip()


def _clean_accuracy_rows(rows: list[dict[str, str]]) -> list[dict[str, Any]]:
    seen: dict[tuple[str, str], dict[str, str]] = {}
    for row in rows:
        seen[(row["variant"], row["sample_index"])] = row
    grouped: dict[tuple[str, str, str], list[dict[str, str]]] = defaultdict(list)
    for row in seen.values():
        class_name, synset = _class_key(row)
        grouped[(row["variant"], class_name, synset)].append(row)
        grouped[(row["variant"], "__overall__", "")].append(row)
    out: list[dict[str, Any]] = []
    for (variant, class_name, synset), group in sorted(grouped.items()):
        top1 = [_float(row.get("clean_correct_top1")) for row in group if row.get("clean_correct_top1") not in ("", None)]
        top5 = [_float(row.get("clean_correct_top5")) for row in group if row.get("clean_correct_top5") not in ("", None)]
        out.append(
            {
                "variant": variant,
                "class_name": class_name,
                "synset": synset,
                "sample_count": len(group),
                "clean_top1": _fmt(100.0 * _mean(top1)) if top1 else "",
                "clean_top5": _fmt(100.0 * _mean(top5)) if top5 else "",
                "evidence_label": EVIDENCE_LABEL,
                "claim_boundary": DATASET_CLAIM_BOUNDARY,
            }
        )
    return out


def _classwise_rows(rows: list[dict[str, str]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str, str, str, str, str], list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        class_name, synset = _class_key(row)
        grouped[(*_key(row), class_name, synset)].append(row)
    out: list[dict[str, Any]] = []
    for (variant, effect, variable, value, class_name, synset), group in sorted(grouped.items()):
        clean_top1 = [_float(row.get("clean_correct_top1")) for row in group if row.get("clean_correct_top1") not in ("", None)]
        pert_top1 = [_float(row.get("perturbed_correct_top1")) for row in group if row.get("perturbed_correct_top1") not in ("", None)]
        clean_top5 = [_float(row.get("clean_correct_top5")) for row in group if row.get("clean_correct_top5") not in ("", None)]
        pert_top5 = [_float(row.get("perturbed_correct_top5")) for row in group if row.get("perturbed_correct_top5") not in ("", None)]
        change = [_float(row.get("changed")) for row in group]
        margin = [_float(row.get("margin_delta")) for row in group if row.get("margin_delta") not in ("", None)]
        jaccard = [_float(row.get("top5_jaccard")) for row in group if row.get("top5_jaccard") not in ("", None)]
        out.append(
            {
                "variant": variant,
                "effect": effect,
                "sweep_variable": variable,
                "sweep_value": value,
                "class_name": class_name,
                "synset": synset,
                "sample_count": len({row["sample_index"] for row in group}),
                "trial_count": len({(row.get("trial_seed", ""), row.get("trial_index", "")) for row in group}),
                "clean_top1_mean": _fmt(100.0 * _mean(clean_top1)) if clean_top1 else "",
                "perturbed_top1_mean": _fmt(100.0 * _mean(pert_top1)) if pert_top1 else "",
                "top1_drop_mean": _fmt(max(0.0, 100.0 * (_mean(clean_top1) - _mean(pert_top1)))) if clean_top1 and pert_top1 else "",
                "clean_top5_mean": _fmt(100.0 * _mean(clean_top5)) if clean_top5 else "",
                "perturbed_top5_mean": _fmt(100.0 * _mean(pert_top5)) if pert_top5 else "",
                "top5_drop_mean": _fmt(max(0.0, 100.0 * (_mean(clean_top5) - _mean(pert_top5)))) if clean_top5 and pert_top5 else "",
                "prediction_change_rate_mean": _fmt(100.0 * _mean(change)),
                "margin_delta_mean": f"{_mean(margin):.8f}" if margin else "",
                "top5_jaccard_mean": f"{_mean(jaccard):.8f}" if jaccard else "",
                "evidence_label": EVIDENCE_LABEL,
                "claim_boundary": DATASET_CLAIM_BOUNDARY,
            }
        )
    return out


def _metric_values(rows: list[dict[str, str]], metric: str) -> list[float]:
    if metric == "top1_drop":
        return [
            100.0 * (_float(row.get("clean_correct_top1")) - _float(row.get("perturbed_correct_top1")))
            for row in rows
            if row.get("clean_correct_top1") not in ("", None) and row.get("perturbed_correct_top1") not in ("", None)
        ]
    if metric == "top5_drop":
        return [
            100.0 * (_float(row.get("clean_correct_top5")) - _float(row.get("perturbed_correct_top5")))
            for row in rows
            if row.get("clean_correct_top5") not in ("", None) and row.get("perturbed_correct_top5") not in ("", None)
        ]
    if metric == "prediction_change_rate":
        return [100.0 * _float(row.get("changed")) for row in rows]
    if metric == "margin_delta":
        return [_float(row.get("margin_delta")) for row in rows if row.get("margin_delta") not in ("", None)]
    raise ValueError(metric)


def _bootstrap_summary(values: list[float], repeats: int, sample_cap: int, seed: int) -> tuple[float, float, float, float]:
    if not values:
        return 0.0, 0.0, 0.0, 0.0
    rng = random.Random(seed)
    source = values if len(values) <= sample_cap else rng.sample(values, sample_cap)
    draws: list[float] = []
    for _ in range(repeats):
        draws.append(_mean([source[rng.randrange(len(source))] for _sample in range(len(source))]))
    return _mean(values), _percentile(draws, 5), _percentile(draws, 50), _percentile(draws, 95)


def _bootstrap_rows(rows: list[dict[str, str]], repeats: int, sample_cap: int, seed: int) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str, str, str], list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        grouped[_key(row)].append(row)
    out: list[dict[str, Any]] = []
    for group_index, (key, group) in enumerate(sorted(grouped.items())):
        variant, effect, variable, value = key
        for metric in ["top1_drop", "top5_drop", "prediction_change_rate", "margin_delta"]:
            values = _metric_values(group, metric)
            if not values:
                continue
            mean, p05, p50, p95 = _bootstrap_summary(values, repeats, sample_cap, seed + group_index * 17 + len(metric))
            out.append(
                {
                    "variant": variant,
                    "effect": effect,
                    "sweep_variable": variable,
                    "sweep_value": value,
                    "metric": metric,
                    "bootstrap_repeats": repeats,
                    "bootstrap_sample_cap": min(sample_cap, len(values)),
                    "sample_count": len({row["sample_index"] for row in group}),
                    "trial_count": len({(row.get("trial_seed", ""), row.get("trial_index", "")) for row in group}),
                    "mean": f"{mean:.8f}",
                    "p05": f"{p05:.8f}",
                    "p50": f"{p50:.8f}",
                    "p95": f"{p95:.8f}",
                    "evidence_label": EVIDENCE_LABEL,
                    "claim_boundary": DATASET_CLAIM_BOUNDARY,
                }
            )
    return out


def _worst_class_rows(classwise: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in classwise:
        grouped[(str(row["variant"]), str(row["effect"]), str(row["sweep_variable"]))].append(row)
    out: list[dict[str, Any]] = []
    for (variant, effect, variable), group in sorted(grouped.items()):
        worst = max(
            group,
            key=lambda row: (_float(row.get("top1_drop_mean")), _float(row.get("prediction_change_rate_mean"))),
        )
        out.append(
            {
                "variant": variant,
                "effect": effect,
                "sweep_variable": variable,
                "worst_sweep_value": worst.get("sweep_value", ""),
                "worst_class_name": worst.get("class_name", ""),
                "worst_synset": worst.get("synset", ""),
                "worst_top1_drop_mean": worst.get("top1_drop_mean", ""),
                "worst_prediction_change_rate_mean": worst.get("prediction_change_rate_mean", ""),
                "sample_count": worst.get("sample_count", ""),
                "trial_count": worst.get("trial_count", ""),
                "evidence_label": EVIDENCE_LABEL,
                "claim_boundary": DATASET_CLAIM_BOUNDARY,
            }
        )
    return out


def _margin_rows(rows: list[dict[str, str]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str, str, str], list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        grouped[_key(row)].append(row)
    out: list[dict[str, Any]] = []
    for (variant, effect, variable, value), group in sorted(grouped.items()):
        margin = [_float(row.get("margin_delta")) for row in group if row.get("margin_delta") not in ("", None)]
        confidence_delta = [
            _float(row.get("perturbed_top1_confidence")) - _float(row.get("clean_top1_confidence"))
            for row in group
            if row.get("perturbed_top1_confidence") not in ("", None)
            and row.get("clean_top1_confidence") not in ("", None)
        ]
        jaccard = [_float(row.get("top5_jaccard")) for row in group if row.get("top5_jaccard") not in ("", None)]
        out.append(
            {
                "variant": variant,
                "effect": effect,
                "sweep_variable": variable,
                "sweep_value": value,
                "sample_count": len({row["sample_index"] for row in group}),
                "trial_count": len({(row.get("trial_seed", ""), row.get("trial_index", "")) for row in group}),
                "margin_delta_mean": f"{_mean(margin):.8f}" if margin else "",
                "margin_delta_p05": f"{_percentile(margin, 5):.8f}" if margin else "",
                "margin_delta_p50": f"{_percentile(margin, 50):.8f}" if margin else "",
                "margin_delta_p95": f"{_percentile(margin, 95):.8f}" if margin else "",
                "top1_confidence_delta_mean": f"{_mean(confidence_delta):.8f}" if confidence_delta else "",
                "top5_jaccard_mean": f"{_mean(jaccard):.8f}" if jaccard else "",
                "evidence_label": EVIDENCE_LABEL,
                "claim_boundary": DATASET_CLAIM_BOUNDARY,
            }
        )
    return out


def run(
    output_dir: pathlib.Path,
    run_dir: pathlib.Path | None,
    repeats: int,
    sample_cap: int,
    seed: int,
) -> dict[str, pathlib.Path]:
    ensure_dir(output_dir)
    tables_dir = ensure_dir(output_dir / "tables")
    source_run_dir = run_dir or _latest_run_dir()
    topk_source = _source_path(source_run_dir, "nonideality_prediction_topk_margin.csv")
    if not topk_source.exists() or topk_source.stat().st_size == 0:
        raise FileNotFoundError(
            f"Missing top-k/margin prediction detail CSV: {topk_source}. "
            "Run E-local with --save-prediction-detail topk-margin first."
        )
    rows = read_csv(topk_source)
    clean = _clean_accuracy_rows(rows)
    classwise = _classwise_rows(rows)
    bootstrap = _bootstrap_rows(rows, repeats=repeats, sample_cap=sample_cap, seed=seed)
    worst = _worst_class_rows(classwise)
    margin = _margin_rows(rows)

    outputs: dict[str, pathlib.Path] = {}
    for name, data, fields in [
        ("imagenette_clean_accuracy_by_model.csv", clean, CLEAN_FIELDS),
        ("nonideality_accuracy_classwise.csv", classwise, CLASSWISE_FIELDS),
        ("nonideality_accuracy_bootstrap_ci.csv", bootstrap, BOOTSTRAP_FIELDS),
        ("nonideality_accuracy_worst_class.csv", worst, WORST_CLASS_FIELDS),
        ("nonideality_margin_drift_by_severity.csv", margin, MARGIN_FIELDS),
    ]:
        path = tables_dir / name
        project_path = REPO_ROOT / "tables" / name
        write_csv(path, data, fields)
        write_csv(project_path, data, fields)
        outputs[name] = path

    manifest_path = output_dir / "e_local_robustness_statistics_manifest.json"
    manifest = base_manifest("e_local_robustness_statistics", EVIDENCE_LABEL)
    manifest.update(
        {
            "status": "ready_with_limitations",
            "source_run_dir": relative(source_run_dir),
            "source_topk_margin_csv": relative(topk_source),
            "source_topk_margin_sha256": sha256_file(topk_source),
            "bootstrap_repeats": repeats,
            "bootstrap_sample_cap": sample_cap,
            "bootstrap_seed": seed,
            "row_counts": {
                "raw_topk_margin": len(rows),
                "clean_accuracy": len(clean),
                "classwise": len(classwise),
                "bootstrap_ci": len(bootstrap),
                "worst_class": len(worst),
                "margin_drift": len(margin),
            },
            "outputs": [relative(path) for path in outputs.values()]
            + [relative(REPO_ROOT / "tables" / name) for name in outputs],
            "claim_boundary": DATASET_CLAIM_BOUNDARY,
            "promotion_note": (
                "Derived statistics strengthen fixed-subset robustness interpretation only. "
                "They do not promote the run to full ImageNet validation, silicon robustness, "
                "or measured edge/mobile deployment evidence."
            ),
            "caffeinate_used": False,
            "caffeinate_reason": "Not used; this is post-processing over an existing E-local run.",
        }
    )
    write_json(manifest_path, manifest)
    outputs["manifest"] = manifest_path
    return outputs


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--run-dir", default="")
    parser.add_argument("--bootstrap-repeats", type=int, default=500)
    parser.add_argument("--bootstrap-sample-cap", type=int, default=2048)
    parser.add_argument("--bootstrap-seed", type=int, default=20260706)
    parser.add_argument("--config", default=None, help="Accepted for run_all compatibility; unused.")
    args = parser.parse_args()
    outputs = run(
        pathlib.Path(args.output_dir),
        pathlib.Path(args.run_dir) if args.run_dir else None,
        max(1, args.bootstrap_repeats),
        max(1, args.bootstrap_sample_cap),
        args.bootstrap_seed,
    )
    print(json.dumps({key: relative(value) for key, value in outputs.items()}, indent=2))


if __name__ == "__main__":
    main()
