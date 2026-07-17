from __future__ import annotations

import argparse
import csv
import json
import math
import pathlib
from collections import defaultdict
from typing import Any

from _common import REPO_ROOT, base_manifest, ensure_dir, load_json, read_csv, relative, write_csv, write_json
from hpat_eval.e_local import energy_break_even_rows, energy_sensitivity_rank_rows
from hpat_eval.evidence_strength import energy_uncertainty_rows, energy_uncertainty_summary_rows
from hpat_eval.manifests import figure_sidecar


OUT_DIR = REPO_ROOT / "figures" / "data" / "matplotlib"

MODELS = ["MobileViT-XXS", "MobileViT-XS", "MobileViT-S"]
MODEL_LABELS = {"MobileViT-XXS": "XXS", "MobileViT-XS": "XS", "MobileViT-S": "S"}
MODEL_SHORT = ["XXS", "XS", "S"]

COLORS = {
    "blue": "#0072B2",
    "orange": "#E69F00",
    "green": "#009E73",
    "red": "#D55E00",
    "purple": "#CC79A7",
    "teal": "#56B4E9",
    "gold": "#F0E442",
    "gray": "#595959",
    "darkgray": "#333333",
    "lightgray": "#D9D9D9",
    "lavender": "#8E7CC3",
}

MODEL_COLORS = [COLORS["blue"], COLORS["orange"], COLORS["green"]]
EVIDENCE_SOURCES = [
    REPO_ROOT / "tables" / "p0_readiness_summary.json",
    REPO_ROOT / "tables" / "no_silicon_evidence_gate.md",
]
COMPONENT_LABELS = {
    "Optical source and passive loss budget": "Optical source/loss",
    "DAC and input modulation": "DAC/input mod.",
    "MRR programming/hold tuning": "MRR tuning",
    "Thermal tuning/tracking": "Thermal tracking",
    "O/E readout": "O/E readout",
    "SRAM/eDRAM local buffers": "Local buffers",
    "Electrical bus/data movement": "Electrical bus",
    "Digital accumulation/control": "Digital control",
    "LayerNorm/softmax/nonlinear electronics": "Nonlinear/norm",
    "Amortized calibration": "Calibration",
}


def _mpl():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "figure.dpi": 120,
            "savefig.dpi": 600,
            "font.family": "serif",
            "font.serif": ["Times New Roman", "Times", "Nimbus Roman", "DejaVu Serif"],
            "font.size": 8.5,
            "axes.titlesize": 9.5,
            "axes.labelsize": 8.5,
            "xtick.labelsize": 7.5,
            "ytick.labelsize": 7.5,
            "legend.fontsize": 7,
            "axes.linewidth": 0.8,
            "lines.linewidth": 1.5,
            "lines.markersize": 3.6,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.18,
            "grid.linewidth": 0.45,
            "savefig.facecolor": "white",
            "figure.facecolor": "white",
        }
    )
    return plt


def _path(name: str) -> pathlib.Path:
    ensure_dir(OUT_DIR)
    return OUT_DIR / name


def _save(fig: Any, path: pathlib.Path) -> pathlib.Path:
    tight_rect = getattr(fig, "_hpat_tight_rect", None)
    tight_kwargs = getattr(fig, "_hpat_tight_kwargs", {})
    if tight_rect is None:
        fig.tight_layout(pad=0.35, **tight_kwargs)
    else:
        fig.tight_layout(pad=0.35, rect=tight_rect, **tight_kwargs)
    fig.savefig(path, bbox_inches="tight", dpi=600, facecolor="white")
    import matplotlib.pyplot as plt

    plt.close(fig)
    return path


def _write_source(name: str, rows: list[dict[str, Any]], fieldnames: list[str]) -> pathlib.Path:
    path = _path(name)
    write_csv(path, rows, fieldnames)
    return path


def _safe_float(value: Any) -> float:
    if value in ("", None):
        return 0.0
    return float(value)


def _safe_float_or_none(value: Any) -> float | None:
    if value in ("", None):
        return None
    text = str(value).strip().lower()
    if text in {"n/a", "na", "nan", "not_collected", "none"}:
        return None
    try:
        if math.isnan(float(text)):
            return None
        return float(text)
    except ValueError:
        return None


def _first_existing(paths: list[pathlib.Path]) -> pathlib.Path:
    for path in paths:
        if path.exists() and path.stat().st_size > 0:
            return path
    return paths[-1]


def _existing(paths: list[pathlib.Path]) -> list[pathlib.Path]:
    return [path for path in paths if path.exists() and path.stat().st_size > 0]


def _resolved_energy_component_source() -> pathlib.Path:
    return _first_existing(
        [
            REPO_ROOT / "tables" / "hpat_energy_by_component_trace_driven.csv",
            REPO_ROOT / "tables" / "hpat_energy_by_component.csv",
        ]
    )


def _fig6_envelope_normalized_energy_rows(
    source: pathlib.Path, rows: list[dict[str, Any]]
) -> tuple[list[dict[str, Any]], list[pathlib.Path], bool]:
    config = load_json(REPO_ROOT / "experiments" / "config" / "hpat_experiment_config.json")
    envelope = config.get("energy_envelope_mj", {})
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[row.get("model_variant", "")].append(row)

    normalized: list[dict[str, Any]] = []
    changed = False
    for model in MODELS:
        model_rows = grouped.get(model, [])
        total = sum(_safe_float(row.get("energy_mj")) for row in model_rows)
        target = _safe_float(envelope.get(model, total))
        factor = target / total if total > 0 and target > 0 else 1.0
        if abs(factor - 1.0) > 0.01:
            changed = True
        for row in model_rows:
            updated = dict(row)
            raw_energy = _safe_float(row.get("energy_mj"))
            energy = raw_energy * factor
            updated["energy_mj"] = f"{energy:.6f}"
            updated["share_percent"] = f"{100.0 * energy / target if target else 0.0:.4f}"
            updated["raw_energy_mj"] = row.get("raw_energy_mj") or f"{raw_energy:.9f}"
            existing_factor = _safe_float(row.get("normalization_factor") or 1.0)
            updated["normalization_factor"] = f"{existing_factor * factor:.6f}"
            updated["normalization_target_mj"] = f"{target:.6f}" if target else row.get("normalization_target_mj", "")
            updated["evidence_label"] = (
                row.get("evidence_label", "")
                + "; envelope-normalized plotting source for Fig. 6"
            ).strip("; ")
            updated["evidence_tier"] = (
                row.get("evidence_tier", "")
                + "; envelope-normalized modelled proxy"
            ).strip("; ")
            normalized.append(updated)

    fieldnames = list(rows[0].keys()) if rows else ["status"]
    if changed:
        derived = _write_source("mpl_fig6_energy_envelope_normalized_source.csv", normalized, fieldnames)
        return normalized, [source, derived], True
    return rows, [source], False


def _resolved_uncertainty_rows(
    component_rows: list[dict[str, Any]], force_recompute: bool = False, source_prefix: str = "mpl"
) -> tuple[list[dict[str, Any]], list[pathlib.Path]]:
    summary_source = REPO_ROOT / "tables" / "energy_uncertainty_summary.csv"
    rows = read_csv(summary_source) if summary_source.exists() and summary_source.stat().st_size > 0 else []
    models_in_components = {row.get("model_variant", "") for row in component_rows if row.get("model_variant")}
    expected_cases = {"p05", "nominal", "p50", "p95"}
    complete = bool(rows) and all(
        expected_cases.issubset({row.get("case", "") for row in rows if row.get("model") == model})
        for model in models_in_components
    )
    if complete and not force_recompute:
        return rows, [summary_source, REPO_ROOT / "tables" / "energy_uncertainty_sweep.csv"]
    config = load_json(REPO_ROOT / "experiments" / "config" / "hpat_experiment_config.json")
    sweep_rows = energy_uncertainty_rows(component_rows, config)
    summary_rows = energy_uncertainty_summary_rows(sweep_rows)
    derived_sweep = _write_source(
        f"{source_prefix}_energy_uncertainty_sweep_resolved.csv",
        sweep_rows,
        list(sweep_rows[0].keys()) if sweep_rows else ["status"],
    )
    derived_summary = _write_source(
        f"{source_prefix}_energy_uncertainty_summary_resolved.csv",
        summary_rows,
        list(summary_rows[0].keys()) if summary_rows else ["status"],
    )
    source_paths = [] if force_recompute else [summary_source]
    return summary_rows, source_paths + [derived_sweep, derived_summary]


def _panel_label(ax: Any, label: str) -> None:
    ax.text(-0.12, 1.03, label, transform=ax.transAxes, fontsize=9, fontweight="bold", va="bottom")


def _fig6_platform_label(label: str) -> str:
    normalized = (
        label.replace(", draft-extracted/provisional", " provisional")
        .replace(", draft-extracted provenance", " provisional")
        .replace(", measured reference", " measured")
        .replace("Local MPS measured desktop reference", "Local MPS measured")
        .replace("HPAT estimated/modelled", "HPAT modelled")
    )
    if normalized.startswith("CPU desktop reference"):
        if "provisional" in normalized:
            return "Intel i9-13900\n(provisional)"
        return "Intel i9-13900"
    if normalized.startswith("GPU desktop reference") or normalized.startswith("GPU measured desktop reference"):
        if "provisional" in normalized:
            return "NVIDIA RTX 4060\n(provisional)"
        return "NVIDIA RTX 4060"
    if normalized.startswith("Apple M5 Pro MPS") or normalized.startswith("Local MPS measured"):
        return "Apple M5 Pro\nMPS"
    if normalized.startswith("HPAT modelled"):
        return "HPAT\nmodelled"
    return normalized


def _fig6_platform_rank(label: str) -> int:
    if label.startswith("CPU desktop reference"):
        return 0
    if label.startswith("GPU desktop reference") or label.startswith("GPU measured desktop reference"):
        return 1
    if label.startswith("Apple M5 Pro MPS") or label.startswith("Local MPS measured"):
        return 2
    if label.startswith("HPAT"):
        return 3
    return 10


def _fig6_platform_color(label: str) -> str:
    if label.startswith("CPU"):
        return COLORS["orange"]
    if label.startswith("GPU"):
        return COLORS["blue"]
    if label.startswith("HPAT"):
        return COLORS["green"]
    if label.startswith("Apple M5 Pro MPS") or label.startswith("Local MPS"):
        return COLORS["purple"]
    return COLORS["gray"]


def _fig6_missing_y(metric: str, metric_rows: list[dict[str, Any]]) -> float:
    values = [_safe_float_or_none(row.get("value")) for row in metric_rows]
    positive = [value for value in values if value is not None and value > 0]
    if not positive:
        return 0.0
    if metric == "energy":
        return max(0.8, min(positive) * 0.55)
    return max(0.25, min(positive) * 0.35)


def _fig7_mixed_evidence_context() -> tuple[pathlib.Path, list[pathlib.Path], str, str]:
    plt = _mpl()
    hpat_source = REPO_ROOT / "tables" / "fig6_evidence_repaired.csv"
    a16_source = REPO_ROOT / "figures" / "data" / "matplotlib" / "mpl_fig7_a16_hpat_context.csv"
    m5_gpu_source = REPO_ROOT / "experiments" / "results" / "mps_power_probe_latest" / "tables" / "mobilevit_mps_power_measured.csv"
    m5_cpu_source = (
        REPO_ROOT
        / "experiments"
        / "results"
        / "m5pro_cpu_power_probe_fig7_admin_20260709"
        / "tables"
        / "mobilevit_mps_power_measured.csv"
    )
    hpat_rows = read_csv(hpat_source)
    a16_rows = read_csv(a16_source) if a16_source.exists() else []
    m5_cpu_rows = read_csv(m5_cpu_source) if m5_cpu_source.exists() else []
    fieldnames = [
        "model_variant",
        "metric",
        "platform_key",
        "platform_label",
        "value",
        "unit",
        "evidence_tier",
        "source",
        "aggregation_level",
        "status",
        "safe_interpretation",
        "must_not_imply",
    ]
    source_rows: list[dict[str, Any]] = []

    for row in hpat_rows:
        label = row.get("platform_label", "")
        metric = row.get("metric", "")
        if metric not in {"latency", "energy", "power"}:
            continue
        platform: tuple[str, str] | None = None
        if label == "CPU desktop reference, measured reference":
            platform = ("i9_13900h", "i9-13900H CPU")
        elif label == "GPU measured desktop reference":
            platform = ("rtx4060_laptop", "RTX 4060 Laptop")
        elif label == "HPAT estimated/modelled":
            platform = ("hpat", "HPAT")
        if platform is None:
            continue
        key, display_label = platform
        source_rows.append(
            {
                "model_variant": row["model_variant"],
                "metric": metric,
                "platform_key": key,
                "platform_label": display_label,
                "value": row["value"],
                "unit": "mJ/inference" if metric == "energy" else row.get("unit", ""),
                "evidence_tier": row.get("evidence_tier", ""),
                "source": relative(hpat_source) if key == "hpat" else row.get("source", ""),
                "aggregation_level": "modelled" if key == "hpat" else "retained_measured_reference",
                "status": "",
                "safe_interpretation": (
                    "HPAT architecture-level modelled estimate."
                    if key == "hpat"
                    else f"{display_label} retained measured reference; source provenance is preserved in this row."
                ),
                "must_not_imply": row.get("must_not_imply", ""),
            }
        )

    for row in hpat_rows:
        if row.get("platform_label") != "Apple M5 Pro MPS desktop reference" or row.get("metric") not in {"latency", "energy", "power"}:
            continue
        source_rows.append(
            {
                "model_variant": row["model_variant"],
                "metric": row["metric"],
                "platform_key": "m5_gpu",
                "platform_label": "M5 Pro GPU",
                "value": row["value"],
                "unit": "mJ/inference" if row["metric"] == "energy" else row.get("unit", ""),
                "evidence_tier": row.get("evidence_tier", ""),
                "source": row.get("source", ""),
                "aggregation_level": "mps_gpu_reference",
                "status": "",
                "safe_interpretation": "Apple M5 Pro MPS/GPU local desktop reference with powermetrics energy when available.",
                "must_not_imply": row.get("must_not_imply", ""),
            }
        )

    m5_cpu_metric_fields = {
        "latency": ("latency_ms_mean", "ms"),
        "energy": ("energy_mj_per_inference_mean", "mJ/inference"),
        "power": ("idle_subtracted_power_w_mean", "W"),
    }
    for row in m5_cpu_rows:
        if row.get("status") != "ok" or row.get("backend") != "cpu":
            continue
        for metric, (field, unit) in m5_cpu_metric_fields.items():
            value = row.get(field, "")
            if _safe_float_or_none(value) is None:
                continue
            source_rows.append(
                {
                    "model_variant": row["variant"],
                    "metric": metric,
                    "platform_key": "m5_cpu",
                    "platform_label": "M5 Pro CPU",
                    "value": value,
                    "unit": unit,
                    "evidence_tier": "measured desktop reference",
                    "source": relative(m5_cpu_source),
                    "aggregation_level": "cpu_powermetrics_idle_subtracted",
                    "status": "",
                    "safe_interpretation": "Apple M5 Pro CPU local desktop reference with powermetrics idle-subtracted window power.",
                    "must_not_imply": "Mobile/edge deployment power, calibrated CPU rail power, HPAT silicon power, or cross-platform energy-efficiency superiority.",
                }
            )

    for row in a16_rows:
        if row.get("platform_key") != "a16_all" or row.get("metric") not in {"latency", "energy", "power"}:
            continue
        source_rows.append(
            {
                "model_variant": row["model_variant"].replace("-duration-allocated", ""),
                "metric": row["metric"],
                "platform_key": "a16_all",
                "platform_label": "A16 all",
                "value": row["value"],
                "unit": row.get("unit", ""),
                "evidence_tier": row.get("evidence_tier", ""),
                "source": row.get("source", relative(a16_source)),
                "aggregation_level": row.get("aggregation_level", ""),
                "status": row.get("status", ""),
                "safe_interpretation": row.get("safe_interpretation", "A16 Core ML all-policy context."),
                "must_not_imply": row.get("must_not_imply", "HPAT mobile deployment or calibrated per-rail power."),
            }
        )

    display_rows: list[dict[str, Any]] = []
    for row in source_rows:
        metric = row.get("metric", "")
        if metric == "latency":
            display_rows.append(row)
        elif metric == "energy":
            energy_mj = _safe_float_or_none(row.get("value"))
            if energy_mj is None or energy_mj <= 0:
                continue
            display_rows.append(
                {
                    **row,
                    "metric": "energy_efficiency",
                    "value": f"{1000.0 / energy_mj:.6f}",
                    "unit": "inf./J",
                    "aggregation_level": f"derived_from_{row.get('aggregation_level', 'energy')}_energy_mj_per_inference",
                    "safe_interpretation": (
                        f"Energy efficiency derived as 1000 / energy_mJ_per_inference from {row.get('platform_label', 'this row')}."
                    ),
                    "must_not_imply": (
                        row.get("must_not_imply", "")
                        + " Do not treat derived inf./J as a separately measured power counter."
                    ).strip(),
                }
            )
    source_rows = display_rows

    source_csv = _write_source(
        "mpl_fig7_requested_hpat_context.csv",
        source_rows,
        fieldnames,
    )

    metrics = ["latency", "energy_efficiency"]
    units = {"latency": "ms (log)", "energy_efficiency": "inf./J (log, higher better)"}
    platforms = ["a16_all", "i9_13900h", "rtx4060_laptop", "m5_cpu", "m5_gpu", "hpat"]
    platforms = [platform for platform in platforms if any(row["platform_key"] == platform for row in source_rows)]
    platform_labels = {
        "a16_all": "A16 all",
        "i9_13900h": "i9-13900H",
        "rtx4060_laptop": "RTX4060 Laptop",
        "m5_cpu": "M5 Pro CPU",
        "m5_gpu": "M5 Pro GPU",
        "hpat": "HPAT",
    }
    platform_colors = {
        "a16_all": COLORS["orange"],
        "i9_13900h": COLORS["gray"],
        "rtx4060_laptop": COLORS["blue"],
        "m5_cpu": COLORS["teal"],
        "m5_gpu": COLORS["purple"],
        "hpat": COLORS["green"],
    }

    fig, axes = plt.subplots(1, 2, figsize=(8.4, 4.05))
    for ax, metric in zip(axes, metrics):
        metric_rows = [r for r in source_rows if r["metric"] == metric]
        x = list(range(len(MODELS)))
        width = 0.12
        for idx, platform in enumerate(platforms):
            values = []
            for model in MODELS:
                match = [r for r in metric_rows if r["model_variant"] == model and r["platform_key"] == platform]
                values.append(_safe_float_or_none(match[0]["value"]) if match else None)
            offset = (idx - (len(platforms) - 1) / 2.0) * width
            xpos = [v + offset for v in x]
            bar_x = [xv for xv, yv in zip(xpos, values) if yv is not None]
            bar_y = [yv for yv in values if yv is not None]
            if bar_x:
                ax.bar(
                    bar_x,
                    bar_y,
                    width=width,
                    label=platform_labels[platform],
                    color=platform_colors[platform],
                    hatch="//" if platform == "hpat" else None,
                    edgecolor="#222222" if platform == "hpat" else "white",
                    linewidth=0.45,
                )
            missing_x = [xv for xv, yv in zip(xpos, values) if yv is None]
            if missing_x:
                missing_y = _fig6_missing_y(metric, metric_rows)
                for mx in missing_x:
                    ax.text(
                        mx,
                        missing_y,
                        "n/a",
                        color=platform_colors[platform],
                        ha="center",
                        va="bottom",
                        rotation=90,
                        fontsize=6.1,
                        fontweight="bold",
                    )
        ax.set_title({"latency": "Latency", "energy_efficiency": "Energy efficiency"}[metric])
        ax.set_xticks(x, MODEL_SHORT)
        ax.set_ylabel(units[metric])
        ax.set_yscale("log")
        ax.set_axisbelow(True)
    from matplotlib.patches import Patch

    legend_handles = [
        Patch(
            facecolor=platform_colors[platform],
            edgecolor="#222222" if platform == "hpat" else "white",
            hatch="//" if platform == "hpat" else None,
            label=platform_labels[platform],
        )
        for platform in platforms
    ]
    fig.legend(
        legend_handles,
        [platform_labels[platform] for platform in platforms],
        loc="lower center",
        ncol=3,
        frameon=False,
        bbox_to_anchor=(0.5, 0.115),
    )
    fig.text(
        0.5,
        0.025,
        "Bars are ordered approximately from weaker to stronger context. A16 uses Core ML all-policy rows; "
        "M5 Pro CPU/GPU use local CPU and MPS/powermetrics rows. Energy efficiency = 1000 / energy per inference (mJ). "
        "HPAT rows are modelled architecture estimates.",
        ha="center",
        va="bottom",
        fontsize=7,
    )
    fig.suptitle("Latency and energy-efficiency context vs. HPAT modelled estimates", y=0.99, fontsize=11)
    fig._hpat_tight_rect = (0.0, 0.22, 1.0, 0.91)
    png = _save(fig, _path("mpl_fig7_mixed_evidence_context.png"))
    source_paths = [source_csv, hpat_source, a16_source, m5_gpu_source, m5_cpu_source] + _existing(
        [
            REPO_ROOT / "tables" / "mobilevit_desktop_baseline_measured.csv",
            REPO_ROOT / "experiments" / "results" / "iphone14promax_a16_compute_units_full_matrix_4h_20260709_031715" / "analysis" / "iphone14promax_a16_coreml_compute_units_latency.csv",
        ]
    )
    return (
        png,
        source_paths,
        "mixed: retained measured references / author-measured A16 phone all-policy rows / local M5 Pro CPU-GPU rows / modelled HPAT",
        "Matplotlib-rendered requested Fig. 7 context using grouped latency and derived energy-efficiency panels. "
        "Compared rows are i9-13900H display label from retained CPU reference, RTX 4060 Laptop display label from retained GPU reference, "
        "M5 Pro CPU local powermetrics reference, M5 Pro GPU/MPS local powermetrics reference, "
        "A16 Core ML all-policy rows, and HPAT modelled architecture estimates. "
        "Energy efficiency is derived as 1000 / energy per inference in mJ from each source row. "
        "A16 phone energy remains a coarse battery-discharge diagnostic rather than a calibrated rail measurement; "
        "HPAT rows are modelled and not measured silicon or mobile deployment results.",
    )


def _fig5_operator_amdahl_combo() -> tuple[pathlib.Path, list[pathlib.Path], str, str]:
    plt = _mpl()
    operator_source = REPO_ROOT / "tables" / "mobilevit_mapping_scenarios.csv"
    bound_source = REPO_ROOT / "tables" / "mapping_scenario_speedup_bound.csv"
    operator_rows = read_csv(operator_source)
    bound_rows = read_csv(bound_source)

    scenarios = [
        ("linear_only", "Linear", COLORS["green"]),
        ("plus_pointwise_attention", "+PW+attn", "#2A9D8F"),
        ("plus_all_convolution", "All-conv ceiling", "#E9A000"),
    ]
    source_rows: list[dict[str, Any]] = []
    for row in operator_rows:
        source_rows.append(
            {
                "panel": "operator_coverage",
                "model": row["model"],
                "scenario": row["scenario"],
                "metric": "mapped_mac_share_percent",
                "assumption": "",
                "value": row["mapped_mac_share_percent"],
                "evidence_label": f"{row.get('evidence_tier', '')}; {row.get('claim_status', '')}",
            }
        )

    assumptions = sorted({int(float(r["optical_speedup_assumption"])) for r in bound_rows})
    for row in bound_rows:
        source_rows.append(
            {
                "panel": "amdahl_bound",
                "model": row["model"],
                "scenario": row["scenario"],
                "metric": "e2e_speedup_upper_bound",
                "assumption": row["optical_speedup_assumption"],
                "value": row["e2e_speedup_upper_bound"],
                "evidence_label": row.get("evidence_label", ""),
            }
        )
    derived = _write_source(
        "mpl_fig5_operator_amdahl_combo.csv",
        source_rows,
        ["panel", "model", "scenario", "metric", "assumption", "value", "evidence_label"],
    )

    fig, axes = plt.subplots(1, 2, figsize=(7.16, 3.05), gridspec_kw={"width_ratios": [0.92, 1.08]})
    ax0, ax1 = axes
    x = list(range(len(MODELS)))
    width = 0.24
    for scenario_index, (scenario, label, color) in enumerate(scenarios):
        values = [
            _safe_float(next(r for r in operator_rows if r["model"] == model and r["scenario"] == scenario)["mapped_mac_share_percent"])
            for model in MODELS
        ]
        bars = ax0.bar(
            [value + (scenario_index - 1) * width for value in x],
            values,
            width,
            color=color,
            edgecolor="#333333",
            linewidth=0.4,
            hatch="///" if scenario == "plus_all_convolution" else None,
            label=label,
        )
        for bar, value in zip(bars, values):
            text_value = f"{value:.0f}*" if scenario == "plus_all_convolution" else f"{value:.1f}"
            ax0.text(bar.get_x() + bar.get_width() / 2, value + 1.5, text_value, ha="center", va="bottom", fontsize=6.8)
    ax0.set_xticks(x, MODEL_SHORT)
    ax0.set_ylim(0, 106)
    ax0.set_ylabel("Mapped MAC share (%)")
    ax0.set_title("Mapping opportunity by boundary")
    ax0.legend(loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=3, frameon=False, fontsize=5.8, columnspacing=0.8, handlelength=1.8)
    _panel_label(ax0, "(a)")

    for model, color in zip(MODELS, MODEL_COLORS):
        for scenario, scenario_label, linestyle in [
            ("linear_only", "Linear", "-"),
            ("plus_pointwise_attention", "Extension", "--"),
        ]:
            vals = sorted(
                [r for r in bound_rows if r["model"] == model and r["scenario"] == scenario],
                key=lambda r: _safe_float(r["optical_speedup_assumption"]),
            )
            ax1.plot(
                [_safe_float(r["optical_speedup_assumption"]) for r in vals],
                [_safe_float(r["e2e_speedup_upper_bound"]) for r in vals],
                marker="o",
                markersize=3.0,
                color=color,
                linestyle=linestyle,
                label=f"{MODEL_LABELS[model]} {scenario_label}",
            )
    ax1.set_xscale("log", base=2)
    ax1.set_xticks(assumptions)
    ax1.set_xticklabels([f"{v}x" for v in assumptions])
    ax1.set_xlabel("Mapped-subgraph speedup assumption")
    ax1.set_ylabel("Whole-model design bound")
    ax1.set_title("Amdahl-style scenario bounds")
    ax1.legend(frameon=False, loc="upper left", ncol=2, fontsize=6.2)
    _panel_label(ax1, "(b)")

    png = _save(fig, _path("mpl_fig5_operator_amdahl_combo.png"))
    return (
        png,
        [operator_source, bound_source, derived]
        + _existing(EVIDENCE_SOURCES + [REPO_ROOT / "tables" / "p1_readiness_summary.json"]),
        "local trace/shape-derived mapping scenarios and modelled bounds; not measured HPAT speedup",
        "Mapping-optimization Fig. 5: conservative Linear, pointwise/attention extension, and all-convolution MAC ceiling with Amdahl design bounds. Not measured HPAT silicon, edge deployment, or speedup.",
    )


def _fig6_energy_uncertainty_combo() -> tuple[pathlib.Path, list[pathlib.Path], str, str]:
    plt = _mpl()
    energy_source = _resolved_energy_component_source()
    raw_energy_rows = read_csv(energy_source)
    energy_rows, energy_plot_sources, normalized_to_envelope = _fig6_envelope_normalized_energy_rows(
        energy_source, raw_energy_rows
    )
    uncertainty_rows, uncertainty_sources = _resolved_uncertainty_rows(
        energy_rows,
        force_recompute=normalized_to_envelope,
        source_prefix="mpl_fig6_energy_envelope",
    )

    components = []
    for row in energy_rows:
        if row["component_group"] not in components:
            components.append(row["component_group"])
    component_palette = [
        COLORS["blue"],
        COLORS["orange"],
        COLORS["green"],
        COLORS["purple"],
        COLORS["red"],
        COLORS["teal"],
        COLORS["gold"],
        COLORS["gray"],
        COLORS["lavender"],
        "#7AA650",
    ]

    source_rows: list[dict[str, Any]] = []
    for row in energy_rows:
        source_rows.append(
            {
                "panel": "component_energy",
                "model": row["model_variant"],
                "metric": row["component_group"],
                "case": "",
                "value": row["energy_mj"],
                "evidence_label": row.get("evidence_label", ""),
            }
        )
    for row in uncertainty_rows:
        source_rows.append(
            {
                "panel": "uncertainty_envelope",
                "model": row["model"],
                "metric": "energy_mj",
                "case": row["case"],
                "value": row["energy_mj"],
                "evidence_label": row.get("evidence_label", ""),
            }
        )
    derived = _write_source(
        "mpl_fig6_energy_uncertainty_combo.csv",
        source_rows,
        ["panel", "model", "metric", "case", "value", "evidence_label"],
    )

    fig, axes = plt.subplots(1, 2, figsize=(7.16, 3.25), gridspec_kw={"width_ratios": [1.18, 0.82]})
    ax0, ax1 = axes
    bottoms = [0.0, 0.0, 0.0]
    handles = []
    for idx, component in enumerate(components):
        values = []
        for model in MODELS:
            match = [r for r in energy_rows if r["model_variant"] == model and r["component_group"] == component]
            values.append(_safe_float(match[0]["energy_mj"]) if match else 0.0)
        bars = ax0.bar(MODEL_SHORT, values, bottom=bottoms, color=component_palette[idx % len(component_palette)], label=COMPONENT_LABELS.get(component, component))
        handles.append(bars[0])
        bottoms = [a + b for a, b in zip(bottoms, values)]
    ax0.set_ylabel("Modelled energy (mJ)")
    ax0.set_title("Component energy breakdown")
    _panel_label(ax0, "(a)")

    x = list(range(len(MODELS)))
    p05 = []
    nominal = []
    p50 = []
    p95 = []
    for model in MODELS:
        by_case = {r["case"]: _safe_float(r["energy_mj"]) for r in uncertainty_rows if r["model"] == model}
        p05.append(by_case["p05"])
        nominal.append(by_case["nominal"])
        p50.append(by_case["p50"])
        p95.append(by_case["p95"])
    lower = [max(0.0, n - lo) for n, lo in zip(nominal, p05)]
    upper = [hi - n for n, hi in zip(nominal, p95)]
    ax1.errorbar(
        x,
        nominal,
        yerr=[lower, upper],
        fmt="o",
        color=COLORS["blue"],
        ecolor=COLORS["gray"],
        elinewidth=1.1,
        capsize=3.0,
        label="default estimate, uncertainty range",
    )
    ax1.scatter(x, p50, marker="D", s=20, color=COLORS["orange"], zorder=3, label="middle scenario")
    ax1.set_xticks(x, MODEL_SHORT)
    ax1.set_ylabel("Modelled energy (mJ)")
    ax1.set_title("Energy uncertainty range")
    ax1.legend(frameon=False, loc="upper left")
    _panel_label(ax1, "(b)")

    fig.legend(
        handles,
        [COMPONENT_LABELS.get(component, component) for component in components],
        loc="lower center",
        ncol=5,
        frameon=False,
        bbox_to_anchor=(0.5, -0.08),
    )
    fig.suptitle("Model-based HPAT energy and uncertainty", y=1.02, fontsize=10)
    png = _save(fig, _path("mpl_fig6_energy_uncertainty_combo.png"))
    normalization_note = (
        " Component values and uncertainty range are envelope-normalized to the retained HPAT energy estimates so Fig. 6 uses one mJ scale."
        if normalized_to_envelope
        else ""
    )
    return (
        png,
        [*energy_plot_sources, *uncertainty_sources, derived]
        + _existing(
            EVIDENCE_SOURCES
            + [
                REPO_ROOT / "tables" / "energy_unit_cost_source_ledger.csv",
                REPO_ROOT / "tables" / "p1_readiness_summary.json",
            ]
        ),
        "model-based energy/uncertainty; not silicon energy",
        "Matplotlib-rendered evidence-strengthening Fig. 6: modelled HPAT component energy plus uncertainty range."
        + normalization_note
        + " Supports retained energy discussion; values are modelled proxies, not HPAT silicon or edge measurements.",
    )


def _supp_energy_break_even_sensitivity() -> tuple[pathlib.Path, list[pathlib.Path], str, str]:
    plt = _mpl()
    break_even_source = REPO_ROOT / "tables" / "energy_break_even_sweep.csv"
    sensitivity_source = REPO_ROOT / "tables" / "energy_sensitivity_rank.csv"
    fig6_source = REPO_ROOT / "tables" / "fig6_evidence_repaired.csv"
    component_source = _first_existing(
        [
            REPO_ROOT / "tables" / "hpat_energy_by_component_trace_driven.csv",
            REPO_ROOT / "tables" / "hpat_energy_by_component.csv",
        ]
    )
    sources = [fig6_source, component_source]
    if break_even_source.exists() and sensitivity_source.exists():
        break_even_rows = read_csv(break_even_source)
        sensitivity_rows = read_csv(sensitivity_source)
        sources.extend([break_even_source, sensitivity_source])
    else:
        break_even_rows = energy_break_even_rows(read_csv(component_source), read_csv(fig6_source))
        sensitivity_rows = energy_sensitivity_rank_rows(read_csv(component_source))
    derived_break_even = _write_source(
        "mpl_supp_energy_break_even_source.csv",
        break_even_rows,
        list(break_even_rows[0].keys()) if break_even_rows else ["status"],
    )
    derived_sensitivity = _write_source(
        "mpl_supp_energy_sensitivity_source.csv",
        sensitivity_rows,
        list(sensitivity_rows[0].keys()) if sensitivity_rows else ["status"],
    )

    model = "MobileViT-S" if any(row.get("model_variant") == "MobileViT-S" for row in break_even_rows) else break_even_rows[0]["model_variant"]
    heat_rows = [
        row
        for row in break_even_rows
        if row["model_variant"] == model
        and abs(_safe_float(row["memory_bus_multiplier"]) - 1.0) < 1e-9
        and abs(_safe_float(row["thermal_calibration_multiplier"]) - 1.0) < 1e-9
        and abs(_safe_float(row["digital_remainder_multiplier"]) - 1.0) < 1e-9
        and abs(_safe_float(row["calibration_overhead_multiplier"]) - 1.0) < 1e-9
        and int(float(row["precision_bits"])) == 8
        and row["weight_mode"] == "resident"
    ]
    x_vals = sorted({_safe_float(row["converter_multiplier"]) for row in heat_rows})
    y_vals = sorted({_safe_float(row["optical_source_multiplier"]) for row in heat_rows})
    grid = [[0.0 for _ in x_vals] for _ in y_vals]
    for row in heat_rows:
        x_idx = x_vals.index(_safe_float(row["converter_multiplier"]))
        y_idx = y_vals.index(_safe_float(row["optical_source_multiplier"]))
        if row.get("energy_vs_reference_percent"):
            grid[y_idx][x_idx] = _safe_float(row["energy_vs_reference_percent"])
        else:
            grid[y_idx][x_idx] = 100.0 * _safe_float(row["scenario_energy_mj"]) / max(_safe_float(row["nominal_energy_mj"]), 1e-12)

    fig, axes = plt.subplots(1, 2, figsize=(7.16, 3.15), gridspec_kw={"width_ratios": [1.0, 1.0]})
    ax0, ax1 = axes
    image = ax0.imshow(grid, origin="lower", cmap="viridis_r", aspect="auto")
    ax0.set_xticks(range(len(x_vals)), [f"{value:g}x" for value in x_vals])
    ax0.set_yticks(range(len(y_vals)), [f"{value:g}x" for value in y_vals])
    ax0.set_xlabel("Converter energy multiplier")
    ax0.set_ylabel("Optical-source multiplier")
    ax0.set_title(f"Break-even stress ({MODEL_LABELS.get(model, model)})")
    for yi, _y in enumerate(y_vals):
        for xi, _x in enumerate(x_vals):
            ax0.text(xi, yi, f"{grid[yi][xi]:.0f}", ha="center", va="center", color="white" if grid[yi][xi] > 60 else "black", fontsize=6.8)
    cbar = fig.colorbar(image, ax=ax0, fraction=0.046, pad=0.04)
    cbar.set_label("Energy/reference (%)")
    _panel_label(ax0, "(a)")

    rank_rows = [
        row for row in sensitivity_rows if row["model_variant"] == model and int(float(row["rank_within_model"])) <= 6
    ]
    rank_rows = sorted(rank_rows, key=lambda row: _safe_float(row["swing_percent_of_nominal"]))
    labels = [
        row["factor"]
        .replace("_multiplier", "")
        .replace("_overhead", "")
        .replace("thermal_calibration", "thermal/calib.")
        .replace("digital_remainder", "digital rem.")
        .replace("optical_source", "optical src.")
        .replace("memory_bus", "mem/bus")
        .replace("precision_bits", "precision")
        .replace("weight_mode", "weight mode")
        for row in rank_rows
    ]
    values = [_safe_float(row["swing_percent_of_nominal"]) for row in rank_rows]
    ax1.barh(range(len(rank_rows)), values, color=COLORS["blue"])
    ax1.set_yticks(range(len(rank_rows)), labels)
    ax1.set_xlabel("Energy swing (% of nominal)")
    ax1.set_title("Sensitivity rank")
    _panel_label(ax1, "(b)")

    fig.suptitle("Evidence strengthening: modelled energy break-even and sensitivity", y=1.02, fontsize=10)
    png = _save(fig, _path("mpl_supp_energy_break_even_sensitivity.png"))
    return (
        png,
        sources
        + [derived_break_even, derived_sensitivity]
        + _existing(EVIDENCE_SOURCES + [REPO_ROOT / "tables" / "e_local_readiness_summary.json"]),
        "evidence-strengthening modelled break-even/sensitivity; not measured deployment energy",
        "Matplotlib-rendered supplemental/rebuttal-reserve modelled energy break-even stress and sensitivity rank. Reference context uses explicit evidence labels; this is not measured HPAT deployment energy.",
    )


def _energy_breakdown() -> tuple[pathlib.Path, list[pathlib.Path], str, str]:
    plt = _mpl()
    source = _resolved_energy_component_source()
    rows = read_csv(source)
    calibrated = any(r.get("activity_source") == "simulator_export" for r in rows) and all(
        _safe_float(r.get("normalization_factor") or 1.0) == 1.0 for r in rows
    )
    components = []
    for r in rows:
        if r["component_group"] not in components:
            components.append(r["component_group"])
    fig, ax = plt.subplots(figsize=(7.6, 4.2))
    bottoms = [0.0, 0.0, 0.0]
    palette = [COLORS["blue"], COLORS["orange"], COLORS["green"], COLORS["purple"], COLORS["red"], COLORS["teal"], COLORS["gold"], COLORS["gray"], "#7AA650", "#6A74B8"]
    for idx, comp in enumerate(components):
        values = []
        for model in MODELS:
            match = [r for r in rows if r["model_variant"] == model and r["component_group"] == comp]
            values.append(_safe_float(match[0]["energy_mj"]) if match else 0.0)
        ax.bar(MODEL_SHORT, values, bottom=bottoms, label=comp, color=palette[idx % len(palette)])
        bottoms = [a + b for a, b in zip(bottoms, values)]
    ax.set_ylabel("Energy (mJ)")
    ax.set_title("Evidence-strengthening modelled energy breakdown")
    ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5), frameon=False)
    png = _save(fig, _path("mpl_fig_energy_breakdown_stacked.png"))
    return (
        png,
        [source],
        "modelled from simulator activity counts and explicit unit costs"
        if calibrated
        else "modelled / normalized energy allocation",
        "Matplotlib-rendered evidence-strengthening HPAT component energy breakdown from simulator activity and explicit unit costs. Not silicon-measured energy."
        if calibrated
        else "Matplotlib-rendered evidence-strengthening HPAT component energy breakdown. Values are normalized/modelled unless HPAT simulator activity is supplied.",
    )


def _operator_coverage() -> tuple[pathlib.Path, list[pathlib.Path], str, str]:
    plt = _mpl()
    source = REPO_ROOT / "tables" / "mobilevit_operator_domain_summary.csv"
    rows = read_csv(source)
    pdpu = []
    elec = []
    for model in MODELS:
        match = [r for r in rows if r["model"] == model][0]
        pdpu.append(_safe_float(match["pdpu_candidate_mac_share_percent"]))
        elec.append(_safe_float(match["electronic_remainder_mac_share_percent"]))
    fig, ax = plt.subplots(figsize=(5.2, 3.2))
    ax.bar(MODEL_SHORT, pdpu, color=COLORS["green"], label="PDPU-candidate MAC share")
    ax.bar(MODEL_SHORT, elec, bottom=pdpu, color=COLORS["gray"], label="Electronic remainder")
    for i, value in enumerate(pdpu):
        ax.text(i, value / 2, f"{value:.1f}%", ha="center", va="center", color="white", fontsize=8)
    ax.set_ylim(0, 100)
    ax.set_ylabel("Traced MAC share (%)")
    ax.set_title("Evidence-strengthening operator-domain coverage")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=2, frameon=False)
    png = _save(fig, _path("mpl_fig_operator_domain_coverage.png"))
    return (
        png,
        [source],
        "local torch/timm hook trace summary; not edge evidence",
        "Matplotlib-rendered evidence-strengthening operator coverage summary from local torch/timm hooks. It supports bounded mapping evidence, not edge or silicon claims.",
    )


def _speedup_bound() -> tuple[pathlib.Path, list[pathlib.Path], str, str]:
    plt = _mpl()
    source = REPO_ROOT / "tables" / "e2e_speedup_bound.csv"
    rows = read_csv(source)
    fig, ax = plt.subplots(figsize=(5.8, 3.4))
    for model, color in zip(MODELS, [COLORS["blue"], COLORS["orange"], COLORS["green"]]):
        vals = [r for r in rows if r["model"] == model]
        x = [math.log2(_safe_float(r["optical_speedup_assumption"])) for r in vals]
        y = [_safe_float(r["e2e_speedup_upper_bound"]) for r in vals]
        ax.plot(x, y, marker="o", label=MODEL_LABELS[model], color=color, linewidth=1.8, markersize=4)
    ax.set_xlabel("log2(optical speedup assumption)")
    ax.set_ylabel("E2E speedup upper bound")
    ax.set_title("Evidence-strengthening Amdahl-style speedup bound")
    ax.legend(frameon=False)
    png = _save(fig, _path("mpl_fig_e2e_speedup_bound.png"))
    return (
        png,
        [source],
        "Amdahl-style bound from local hook trace",
        "Matplotlib-rendered evidence-strengthening Amdahl-style upper bound from traced electronic remainder. This is not measured HPAT speedup.",
    )


def _qkv_traffic() -> tuple[pathlib.Path, list[pathlib.Path], str, str]:
    plt = _mpl()
    source = _first_existing(
        [REPO_ROOT / "tables" / "qkv_traffic_calibrated.csv", REPO_ROOT / "tables" / "qkv_traffic_sensitivity.csv"]
    )
    rows = [r for r in read_csv(source) if int(float(r["bit_width"])) == 8 and int(float(r["n_tokens"])) == 196]
    components = [
        ("Input", "activation_input_bytes", "input_bits"),
        ("Q/K/V output", "qkv_projection_output_bytes", "qkv_output_bits"),
        ("Attention", "attention_score_bytes", ""),
        ("Value", "value_product_bytes", ""),
        ("Electronic", "electronic_remainder_bytes", ""),
        ("Weight stream", "weight_stream_bytes", "weight_stream_bits"),
        ("Programming", "programming_bytes", "programming_bits"),
        ("Bus", "bus_bytes", "bus_bits"),
    ]
    cases = []
    for model in MODELS:
        for mode in ["resident", "streamed", "reprogrammed"]:
            cases.append((model, mode))
    labels = [f"{MODEL_LABELS[m]}\n{mode}" for m, mode in cases]
    fig, ax = plt.subplots(figsize=(9.2, 3.8))
    bottoms = [0.0 for _ in cases]
    colors = [COLORS["blue"], COLORS["green"], COLORS["teal"], COLORS["purple"], COLORS["gray"], COLORS["orange"], COLORS["red"], COLORS["gold"]]
    for idx, (label, byte_key, legacy_bits_key) in enumerate(components):
        values = []
        for model, mode in cases:
            match = [r for r in rows if r["variant"] == model and r["weight_mode"] == mode][0]
            if byte_key in match:
                values.append(_safe_float(match[byte_key]) / 1024.0)
            elif legacy_bits_key and legacy_bits_key in match:
                values.append(_safe_float(match[legacy_bits_key]) / 8.0 / 1024.0)
            else:
                values.append(0.0)
        ax.bar(range(len(cases)), values, bottom=bottoms, color=colors[idx], label=label)
        bottoms = [a + b for a, b in zip(bottoms, values)]
    ax.set_xticks(range(len(cases)), labels)
    ax.set_ylabel("Traffic (KiB)")
    ax.set_title("Evidence-strengthening Q/K/V traffic at 8-bit, N=196")
    ax.legend(ncol=5, loc="upper center", bbox_to_anchor=(0.5, -0.18), frameon=False)
    derived = _write_source(
        "mpl_fig_qkv_traffic_sensitivity.csv",
        [{"case": label, "total_kib": f"{total:.6f}"} for label, total in zip(labels, bottoms)],
        ["case", "total_kib"],
    )
    png = _save(fig, _path("mpl_fig_qkv_traffic_sensitivity.png"))
    return (
        png,
        [source, derived]
        + _existing(
            [
                REPO_ROOT / "tables" / "mobilevit_operator_activity.csv",
                REPO_ROOT / "tables" / "p1_readiness_summary.json",
            ]
        ),
        "local/modelled P1 Q/K/V traffic calibration",
        "Matplotlib-rendered evidence-strengthening Q/K/V traffic calibration. Traffic is local/modelled and not measured memory energy.",
    )


def _nonideality() -> tuple[pathlib.Path, list[pathlib.Path], str, str]:
    plt = _mpl()
    source = REPO_ROOT / "tables" / "nonideality_accuracy_sweep.csv"
    short = {
        "gaussian_pd_tia_noise": "PD/TIA noise",
        "wdm_adjacent_crosstalk": "WDM crosstalk",
        "uniform_converter_quantization": "Quantization",
        "insertion_loss": "Insertion loss",
        "wavelength_detuning": "Detuning",
        "mrr_variation": "MRR variation",
        "thermal_drift": "Thermal drift",
    }
    source_rows = read_csv(source)
    use_accuracy = any(int(float(r.get("label_count") or 0)) > 0 and r.get("top1_delta") not in ("", None) for r in source_rows)
    buckets: dict[tuple[str, str], float] = defaultdict(float)
    for r in source_rows:
        key = (short.get(r["effect"], r["effect"]), r["variant"])
        value = abs(_safe_float(r.get("top1_delta"))) if use_accuracy else _safe_float(r["mean_relative_error"])
        buckets[key] = max(buckets[key], value)
    effects = list(dict.fromkeys(k[0] for k in buckets.keys()))
    fig, ax = plt.subplots(figsize=(7.0, 4.2))
    y = list(range(len(effects)))
    height = 0.23
    for idx, model in enumerate(MODELS):
        values = [buckets.get((effect, model), 0.0) for effect in effects]
        ypos = [v + (idx - 1) * height for v in y]
        ax.barh(ypos, values, height=height, label=MODEL_LABELS[model], color=[COLORS["blue"], COLORS["orange"], COLORS["green"]][idx])
    ax.set_yticks(y, effects)
    ax.set_xlabel("Worst top-1 accuracy drop (%)" if use_accuracy else "Worst mean relative error across sweep")
    ax.set_title("Evidence-strengthening selected non-ideality sensitivity" if use_accuracy else "Evidence-strengthening non-ideality sensitivity proxy")
    ax.legend(frameon=False)
    png = _save(fig, _path("mpl_fig_nonideality_sensitivity.png"))
    derived = _write_source(
        "mpl_fig_nonideality_sensitivity.csv",
        [
            {
                "effect": effect,
                "model": model,
                "top1_accuracy_drop_percent" if use_accuracy else "max_mean_relative_error": f"{buckets.get((effect, model), 0.0):.8f}",
            }
            for effect in effects
            for model in MODELS
        ],
        ["effect", "model", "top1_accuracy_drop_percent" if use_accuracy else "max_mean_relative_error"],
    )
    return (
        png,
        [source, derived],
        "dataset-coupled MobileViT accuracy subset" if use_accuracy else "modelled selected non-ideality / analytical sensitivity",
        "Matplotlib-rendered evidence-strengthening top-1 accuracy drop on a fixed labeled subset. It is not silicon robustness."
        if use_accuracy
        else "Matplotlib-rendered evidence-strengthening non-ideality sensitivity proxy. It is not silicon robustness or ImageNet accuracy evidence.",
    )


def _fixed_subset_dose_response() -> tuple[pathlib.Path, list[pathlib.Path], str, str]:
    plt = _mpl()
    source = REPO_ROOT / "tables" / "nonideality_accuracy_by_severity.csv"
    if not source.exists() or source.stat().st_size == 0:
        raise FileNotFoundError(source)
    rows = read_csv(source)
    if not rows:
        raise ValueError("nonideality_accuracy_by_severity.csv has no rows")
    selected = {
        "gaussian_pd_tia_noise": "PD/TIA noise",
        "wdm_adjacent_crosstalk": "WDM crosstalk",
        "mrr_variation": "MRR variation",
        "thermal_drift": "Thermal drift",
    }
    xlabels = {
        "gaussian_pd_tia_noise": "noise (LSB)",
        "wdm_adjacent_crosstalk": "crosstalk alpha",
        "mrr_variation": "MRR sigma (%)",
        "thermal_drift": "delta T (C)",
    }
    xticks = {
        "gaussian_pd_tia_noise": [0.0, 0.25, 0.5, 1.0],
        "wdm_adjacent_crosstalk": [0.0, 0.01, 0.03, 0.05],
        "mrr_variation": [0.0, 1.0, 3.0, 5.0],
        "thermal_drift": [0.0, 2.0, 5.0, 10.0],
    }
    effects = [effect for effect in selected if any(row["effect"] == effect for row in rows)]
    fig, axes = plt.subplots(2, 2, figsize=(7.16, 4.85), squeeze=False, sharey=True)
    derived_rows: list[dict[str, Any]] = []
    for effect_index, effect in enumerate(effects):
        ax = axes[effect_index // 2][effect_index % 2]
        effect_rows = [row for row in rows if row["effect"] == effect]
        variable = effect_rows[0]["sweep_variable"]
        for model, color in zip(MODELS, MODEL_COLORS):
            vals = sorted(
                [row for row in effect_rows if row["variant"] == model],
                key=lambda row: _safe_float(row["sweep_value"]),
            )
            if not vals:
                continue
            x = [_safe_float(row["sweep_value"]) for row in vals]
            y = [_safe_float(row["top1_drop_mean"]) for row in vals]
            lo = [_safe_float(row["top1_drop_p05"]) for row in vals]
            hi = [_safe_float(row["top1_drop_p95"]) for row in vals]
            ax.plot(x, y, marker="o", color=color, label=MODEL_LABELS[model])
            if any(abs(a - b) > 1e-9 for a, b in zip(lo, hi)):
                ax.fill_between(x, lo, hi, color=color, alpha=0.14, linewidth=0)
            for row, yy in zip(vals, y):
                derived_rows.append(
                    {
                        "effect": effect,
                        "sweep_variable": variable,
                        "sweep_value": row["sweep_value"],
                        "model": model,
                        "top1_drop_mean": f"{yy:.6f}",
                        "top1_drop_p05": row.get("top1_drop_p05", ""),
                        "top1_drop_p95": row.get("top1_drop_p95", ""),
                        "trial_count": row.get("trial_count", ""),
                        "evidence_label": row.get("evidence_label", ""),
                    }
                )
        ax.set_title(selected.get(effect, effect))
        ax.set_xlabel(xlabels.get(effect, variable.replace("_", " ")))
        if effect_index % 2 == 0:
            ax.set_ylabel("Top-1 drop (%)")
        ax.set_xticks(xticks.get(effect, []))
        ax.set_ylim(-0.35, 10.25)
        ax.axhline(5.0, color=COLORS["red"], linewidth=0.8, linestyle="--", alpha=0.75)
        if effect_index == 0:
            ax.text(
                0.98,
                5.15,
                "5% threshold",
                transform=ax.get_yaxis_transform(),
                ha="right",
                va="bottom",
                fontsize=6.5,
                color=COLORS["red"],
            )
    for empty_index in range(len(effects), 4):
        axes[empty_index // 2][empty_index % 2].axis("off")
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 0.02))
    fig.suptitle("Imagenette fixed-subset HPAT-mapping sensitivity", y=0.99, fontsize=10)
    fig._hpat_tight_rect = (0.0, 0.10, 1.0, 0.94)
    fig._hpat_tight_kwargs = {"h_pad": 2.0}
    derived = _write_source(
        "mpl_fig8_fixed_subset_dose_response.csv",
        derived_rows,
        [
            "effect",
            "sweep_variable",
            "sweep_value",
            "model",
            "top1_drop_mean",
            "top1_drop_p05",
            "top1_drop_p95",
            "trial_count",
            "evidence_label",
        ],
    )
    png = _save(fig, _path("mpl_fig8_fixed_subset_dose_response.png"))
    return (
        png,
        [source, derived]
        + _existing(
            [
                REPO_ROOT / "tables" / "fixed_subset_imagenette160_valid.csv",
                REPO_ROOT / "tables" / "fixed_subset_imagenette160_valid_source_ledger.csv",
                REPO_ROOT / "tables" / "e_local_readiness_summary.json",
            ]
        ),
        "Imagenette validation external-public fixed-subset robustness; not full ImageNet or device/silicon robustness",
        "Matplotlib-rendered Fig. 8: selected HPAT-mapping sensitivity on the Imagenette validation external-public fixed subset. It shows top-1 drop for low-risk interpreted perturbations, with stochastic seed envelopes where applicable; not full ImageNet validation, not silicon/device robustness, and not measured edge/mobile device robustness.",
    )


def _supp_fixed_subset_stress_modes() -> tuple[pathlib.Path, list[pathlib.Path], str, str]:
    plt = _mpl()
    source = REPO_ROOT / "tables" / "nonideality_accuracy_by_severity.csv"
    if not source.exists() or source.stat().st_size == 0:
        raise FileNotFoundError(source)
    rows = read_csv(source)
    if not rows:
        raise ValueError("nonideality_accuracy_by_severity.csv has no rows")
    stress = {
        "uniform_converter_quantization": "Unit-range clipping +\nquantization stress",
        "insertion_loss": "Uncompensated\ninsertion-loss stress",
        "wavelength_detuning": "Uncompensated\nwavelength-detuning stress",
    }
    xlabels = {
        "uniform_converter_quantization": "ADC/DAC bits",
        "insertion_loss": "path loss (dB)",
        "wavelength_detuning": "delta lambda (pm)",
    }
    xticks = {
        "uniform_converter_quantization": [12.0, 10.0, 8.0, 6.0, 4.0],
        "insertion_loss": [0.0, 1.0, 2.0, 3.0],
        "wavelength_detuning": [0.0, 5.0, 10.0, 20.0],
    }
    effects = [effect for effect in stress if any(row["effect"] == effect for row in rows)]
    fig, axes = plt.subplots(1, 3, figsize=(7.16, 2.75), squeeze=False)
    derived_rows: list[dict[str, Any]] = []
    for effect_index, effect in enumerate(effects):
        ax = axes[0][effect_index]
        effect_rows = [row for row in rows if row["effect"] == effect]
        variable = effect_rows[0]["sweep_variable"]
        for model, color in zip(MODELS, MODEL_COLORS):
            vals = sorted(
                [row for row in effect_rows if row["variant"] == model],
                key=lambda row: _safe_float(row["sweep_value"]),
                reverse=effect == "uniform_converter_quantization",
            )
            if not vals:
                continue
            x = [_safe_float(row["sweep_value"]) for row in vals]
            y = [_safe_float(row["top1_drop_mean"]) for row in vals]
            lo = [_safe_float(row["top1_drop_p05"]) for row in vals]
            hi = [_safe_float(row["top1_drop_p95"]) for row in vals]
            ax.plot(x, y, marker="o", color=color, label=MODEL_LABELS[model])
            if any(abs(a - b) > 1e-9 for a, b in zip(lo, hi)):
                ax.fill_between(x, lo, hi, color=color, alpha=0.14, linewidth=0)
            for row, yy in zip(vals, y):
                derived_rows.append(
                    {
                        "effect": effect,
                        "sweep_variable": variable,
                        "sweep_value": row["sweep_value"],
                        "model": model,
                        "top1_drop_mean": f"{yy:.6f}",
                        "top1_drop_p05": row.get("top1_drop_p05", ""),
                        "top1_drop_p95": row.get("top1_drop_p95", ""),
                        "trial_count": row.get("trial_count", ""),
                        "evidence_label": row.get("evidence_label", ""),
                    }
                )
        ax.set_title(stress.get(effect, effect))
        ax.set_xlabel(xlabels.get(effect, variable.replace("_", " ")))
        ax.set_ylabel("Top-1 drop (%)" if effect_index == 0 else "")
        ax.set_xticks(xticks.get(effect, []))
        if effect == "uniform_converter_quantization":
            ax.invert_xaxis()
        ax.axhline(5.0, color=COLORS["red"], linewidth=0.8, linestyle="--", alpha=0.75)
    for empty_index in range(len(effects), 3):
        axes[0][empty_index].axis("off")
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 0.02))
    fig.suptitle("Supplemental fixed-subset stress and failure-mode diagnostics", y=0.99, fontsize=10)
    fig._hpat_tight_rect = (0.0, 0.18, 1.0, 0.90)
    derived = _write_source(
        "mpl_supp_fixed_subset_stress_modes.csv",
        derived_rows,
        [
            "effect",
            "sweep_variable",
            "sweep_value",
            "model",
            "top1_drop_mean",
            "top1_drop_p05",
            "top1_drop_p95",
            "trial_count",
            "evidence_label",
        ],
    )
    png = _save(fig, _path("mpl_supp_fixed_subset_stress_modes.png"))
    return (
        png,
        [source, derived]
        + _existing(
            [
                REPO_ROOT / "tables" / "fixed_subset_imagenette160_valid.csv",
                REPO_ROOT / "tables" / "fixed_subset_imagenette160_valid_source_ledger.csv",
                REPO_ROOT / "tables" / "e_local_readiness_summary.json",
            ]
        ),
        "fixed-subset stress/failure-mode diagnostics; not full ImageNet or device/silicon robustness",
        "Matplotlib-rendered supplemental fixed-subset stress modes: unit-range clipping plus quantization, uncompensated insertion loss, and uncompensated wavelength detuning. These diagnostics are not calibrated converter quantization robustness, not full ImageNet validation, not silicon/device robustness, and not measured edge/mobile robustness.",
    )


def _fixed_subset_safe_region() -> tuple[pathlib.Path, list[pathlib.Path], str, str]:
    plt = _mpl()
    safe_source = REPO_ROOT / "tables" / "nonideality_accuracy_safe_region.csv"
    severity_source = REPO_ROOT / "tables" / "nonideality_accuracy_by_severity.csv"
    if not safe_source.exists() or safe_source.stat().st_size == 0:
        raise FileNotFoundError(safe_source)
    safe_rows = read_csv(safe_source)
    severity_rows = read_csv(severity_source) if severity_source.exists() else []
    if not safe_rows:
        raise ValueError("nonideality_accuracy_safe_region.csv has no rows")
    effect_order = [
        "gaussian_pd_tia_noise",
        "wdm_adjacent_crosstalk",
        "uniform_converter_quantization",
        "insertion_loss",
        "wavelength_detuning",
        "mrr_variation",
        "thermal_drift",
    ]
    effect_order = [effect for effect in effect_order if any(row["effect"] == effect for row in safe_rows)]
    short = {
        "gaussian_pd_tia_noise": "PD/TIA\nnoise",
        "wdm_adjacent_crosstalk": "WDM\ncrosstalk",
        "uniform_converter_quantization": "Quant.\nbits",
        "insertion_loss": "Insertion\nloss",
        "wavelength_detuning": "Wave.\ndetune",
        "mrr_variation": "MRR\nvar.",
        "thermal_drift": "Thermal\ndrift",
    }
    max_index: dict[tuple[str, str], int] = {}
    safe_index: dict[tuple[str, str], float] = {}
    for model in MODELS:
        for effect in effect_order:
            values = sorted({_safe_float(row["sweep_value"]) for row in severity_rows if row["variant"] == model and row["effect"] == effect})
            if effect == "uniform_converter_quantization":
                values = sorted(values, reverse=True)
            max_index[(model, effect)] = max(len(values) - 1, 1)
            safe_value_rows = [row for row in safe_rows if row["variant"] == model and row["effect"] == effect]
            if not safe_value_rows or safe_value_rows[0].get("safe_sweep_value") in ("", None):
                safe_index[(model, effect)] = 0.0
            else:
                safe_value = _safe_float(safe_value_rows[0]["safe_sweep_value"])
                try:
                    idx = values.index(safe_value)
                except ValueError:
                    idx = 0
                safe_index[(model, effect)] = idx / max_index[(model, effect)]

    matrix = [[safe_index.get((model, effect), 0.0) for effect in effect_order] for model in MODELS]
    fig, ax = plt.subplots(figsize=(7.16, 2.65))
    image = ax.imshow(matrix, cmap="YlGnBu", vmin=0.0, vmax=1.0, aspect="auto")
    ax.set_xticks(range(len(effect_order)), [short.get(effect, effect) for effect in effect_order])
    ax.set_yticks(range(len(MODELS)), MODEL_SHORT)
    ax.set_title("Imagenette fixed-subset safe region within sweep grid")
    derived_rows: list[dict[str, Any]] = []
    for y, model in enumerate(MODELS):
        for x, effect in enumerate(effect_order):
            row = next((r for r in safe_rows if r["variant"] == model and r["effect"] == effect), None)
            if row is None:
                label = "n/a"
                safe_value = ""
                status = "missing"
            else:
                safe_value = row.get("safe_sweep_value", "")
                status = row.get("safe_status", "")
                if safe_value in ("", None):
                    label = "none"
                elif effect == "uniform_converter_quantization":
                    label = f">={safe_value}b"
                else:
                    label = f"<={safe_value}"
            ax.text(x, y, label, ha="center", va="center", fontsize=7.0, color="#0B1F2A")
            derived_rows.append(
                {
                    "model": model,
                    "effect": effect,
                    "safe_sweep_value": safe_value,
                    "safe_grid_fraction": f"{safe_index.get((model, effect), 0.0):.6f}",
                    "safe_status": status,
                    "evidence_label": row.get("evidence_label", "") if row else "",
                }
            )
    cbar = fig.colorbar(image, ax=ax, fraction=0.045, pad=0.025)
    cbar.set_label("Safe grid coverage")
    ax.set_xlabel("Non-ideality effect")
    ax.set_ylabel("Model")
    derived = _write_source(
        "mpl_fig9_fixed_subset_safe_region.csv",
        derived_rows,
        ["model", "effect", "safe_sweep_value", "safe_grid_fraction", "safe_status", "evidence_label"],
    )
    png = _save(fig, _path("mpl_fig9_fixed_subset_safe_region.png"))
    return (
        png,
        [safe_source, severity_source, derived]
        + _existing(
            [
                REPO_ROOT / "tables" / "fixed_subset_imagenette160_valid.csv",
                REPO_ROOT / "tables" / "fixed_subset_imagenette160_valid_source_ledger.csv",
                REPO_ROOT / "tables" / "nonideality_accuracy_failure_thresholds.csv",
                REPO_ROOT / "tables" / "e_local_readiness_summary.json",
            ]
        ),
        "Imagenette validation external-public fixed-subset safe-region summary; not full ImageNet or device/silicon robustness",
        "Matplotlib-rendered Fig. 9: safe severity region on the Imagenette validation external-public fixed subset. Color denotes safe grid coverage within the declared sweep, not cross-effect unit comparability; not full ImageNet validation, silicon robustness, or measured device robustness.",
    )


def _fixed_subset_worst_class_drop() -> tuple[pathlib.Path, list[pathlib.Path], str, str]:
    plt = _mpl()
    source = REPO_ROOT / "tables" / "nonideality_accuracy_worst_class.csv"
    if not source.exists() or source.stat().st_size == 0:
        raise FileNotFoundError(source)
    rows = read_csv(source)
    if not rows:
        raise ValueError("nonideality_accuracy_worst_class.csv has no rows")
    rows = sorted(rows, key=lambda row: _safe_float(row.get("worst_top1_drop_mean")), reverse=True)[:12]
    labels = [
        f"{row['variant'].replace('MobileViT-', '')}\n{row['effect'].replace('_', ' ')}\n{row.get('worst_class_name', '')}"
        for row in rows
    ]
    values = [_safe_float(row.get("worst_top1_drop_mean")) for row in rows]
    fig, ax = plt.subplots(figsize=(7.16, 3.15))
    colors = [MODEL_COLORS[MODELS.index(row["variant"])] if row["variant"] in MODELS else COLORS["gray"] for row in rows]
    ax.bar(range(len(rows)), values, color=colors)
    ax.set_xticks(range(len(rows)), labels, rotation=45, ha="right")
    ax.set_ylabel("Worst class top-1 drop (%)")
    ax.set_title("Imagenette fixed-subset worst-class stress cases")
    ax.axhline(5.0, color=COLORS["red"], linestyle="--", linewidth=0.8, alpha=0.75)
    derived = _write_source(
        "mpl_fig10_fixed_subset_worst_class_drop.csv",
        rows,
        list(rows[0].keys()),
    )
    png = _save(fig, _path("mpl_fig10_fixed_subset_worst_class_drop.png"))
    return (
        png,
        [source, derived] + _existing([REPO_ROOT / "tables" / "nonideality_accuracy_classwise.csv"]),
        "Imagenette validation external-public fixed-subset class-wise robustness; not full ImageNet or device/silicon robustness",
        "Matplotlib-rendered fixed-subset worst-class drop figure. It is derived from Imagenette validation external-public subset statistics and is not full ImageNet validation, silicon robustness, or measured edge/mobile robustness.",
    )


def _fixed_subset_margin_drift() -> tuple[pathlib.Path, list[pathlib.Path], str, str]:
    plt = _mpl()
    source = REPO_ROOT / "tables" / "nonideality_margin_drift_by_severity.csv"
    if not source.exists() or source.stat().st_size == 0:
        raise FileNotFoundError(source)
    rows = read_csv(source)
    if not rows:
        raise ValueError("nonideality_margin_drift_by_severity.csv has no rows")
    effects = [
        "gaussian_pd_tia_noise",
        "wdm_adjacent_crosstalk",
        "uniform_converter_quantization",
        "insertion_loss",
        "wavelength_detuning",
        "mrr_variation",
        "thermal_drift",
    ]
    effects = [effect for effect in effects if any(row["effect"] == effect for row in rows)]
    ncols = 4
    nrows = math.ceil(len(effects) / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(7.16, 1.55 * nrows + 0.35), squeeze=False)
    derived_rows: list[dict[str, Any]] = []
    for effect_index, effect in enumerate(effects):
        ax = axes[effect_index // ncols][effect_index % ncols]
        effect_rows = [row for row in rows if row["effect"] == effect]
        variable = effect_rows[0]["sweep_variable"]
        for model, color in zip(MODELS, MODEL_COLORS):
            vals = sorted(
                [row for row in effect_rows if row["variant"] == model],
                key=lambda row: _safe_float(row["sweep_value"]),
                reverse=effect == "uniform_converter_quantization",
            )
            if not vals:
                continue
            x = [_safe_float(row["sweep_value"]) for row in vals]
            y = [_safe_float(row["margin_delta_mean"]) for row in vals]
            ax.plot(x, y, marker="o", color=color, label=MODEL_LABELS[model])
            for row, yy in zip(vals, y):
                derived_rows.append(
                    {
                        "effect": effect,
                        "sweep_variable": variable,
                        "sweep_value": row["sweep_value"],
                        "model": model,
                        "margin_delta_mean": f"{yy:.8f}",
                        "margin_delta_p05": row.get("margin_delta_p05", ""),
                        "margin_delta_p95": row.get("margin_delta_p95", ""),
                        "top5_jaccard_mean": row.get("top5_jaccard_mean", ""),
                    }
                )
        ax.set_title(effect.replace("_", " "))
        ax.set_xlabel(variable.replace("_", " "))
        ax.set_ylabel("Margin drift")
        ax.axhline(0.0, color=COLORS["darkgray"], linewidth=0.7)
        if effect == "uniform_converter_quantization":
            ax.invert_xaxis()
    for empty_index in range(len(effects), nrows * ncols):
        axes[empty_index // ncols][empty_index % ncols].axis("off")
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.02))
    fig.suptitle("Imagenette fixed-subset margin drift", y=1.02, fontsize=10)
    derived = _write_source(
        "mpl_fig11_fixed_subset_margin_drift.csv",
        derived_rows,
        [
            "effect",
            "sweep_variable",
            "sweep_value",
            "model",
            "margin_delta_mean",
            "margin_delta_p05",
            "margin_delta_p95",
            "top5_jaccard_mean",
        ],
    )
    png = _save(fig, _path("mpl_fig11_fixed_subset_margin_drift.png"))
    return (
        png,
        [source, derived] + _existing([REPO_ROOT / "tables" / "nonideality_accuracy_bootstrap_ci.csv"]),
        "Imagenette validation external-public fixed-subset confidence/margin sensitivity; not full ImageNet or silicon robustness",
        "Matplotlib-rendered fixed-subset margin drift figure. It supports sensitivity interpretation only and is not full ImageNet validation, measured device robustness, or silicon validation.",
    )


def _boundary_ablation() -> tuple[pathlib.Path, list[pathlib.Path], str, str]:
    plt = _mpl()
    source = REPO_ROOT / "tables" / "nonideality_boundary_ablation_summary.csv"
    delta_source = REPO_ROOT / "tables" / "nonideality_boundary_ablation_delta.csv"
    if not source.exists() or source.stat().st_size == 0:
        raise FileNotFoundError(source)
    rows = read_csv(source)
    if not rows:
        raise ValueError("nonideality_boundary_ablation_summary.csv has no rows")
    selected = [row for row in rows if row["effect"] in {"gaussian_pd_tia_noise", "mrr_variation", "uniform_converter_quantization"}]
    selected = selected[:]
    cases = []
    for row in selected:
        key = (row["variant"], row["effect"], row["sweep_value"])
        if key not in cases:
            cases.append(key)
    cases = cases[:12]
    labels = [f"{model.replace('MobileViT-', '')}\n{effect.replace('_', ' ')}\n{value}" for model, effect, value in cases]
    hpat = []
    all_linear = []
    for model, effect, value in cases:
        hpat_row = next(
            (
                row
                for row in rows
                if row["boundary"] == "hpat-mapping"
                and row["variant"] == model
                and row["effect"] == effect
                and row["sweep_value"] == value
            ),
            {},
        )
        all_row = next(
            (
                row
                for row in rows
                if row["boundary"] == "all-linear-smoke"
                and row["variant"] == model
                and row["effect"] == effect
                and row["sweep_value"] == value
            ),
            {},
        )
        hpat.append(_safe_float(hpat_row.get("top1_drop_mean")))
        all_linear.append(_safe_float(all_row.get("top1_drop_mean")))
    x = list(range(len(cases)))
    width = 0.36
    fig, ax = plt.subplots(figsize=(7.16, 3.25))
    ax.bar([v - width / 2 for v in x], hpat, width=width, color=COLORS["green"], label="HPAT mapping")
    ax.bar([v + width / 2 for v in x], all_linear, width=width, color=COLORS["gray"], label="All-linear diagnostic")
    ax.set_xticks(x, labels, rotation=45, ha="right")
    ax.set_ylabel("Top-1 drop (%)")
    ax.set_title("Boundary ablation on fixed-subset non-ideality injection")
    ax.legend(frameon=False)
    derived_rows = [
        {
            "case": label,
            "hpat_top1_drop": f"{h:.6f}",
            "all_linear_top1_drop": f"{a:.6f}",
            "diagnostic_delta": f"{a - h:.6f}",
        }
        for label, h, a in zip(labels, hpat, all_linear)
    ]
    derived = _write_source(
        "mpl_fig12_boundary_ablation.csv",
        derived_rows,
        ["case", "hpat_top1_drop", "all_linear_top1_drop", "diagnostic_delta"],
    )
    png = _save(fig, _path("mpl_fig12_boundary_ablation.png"))
    sources = [source, derived] + _existing([delta_source])
    return (
        png,
        sources,
        "fixed-subset boundary diagnostic; all-linear is not HPAT-mapping claim evidence",
        "Matplotlib-rendered boundary ablation figure. HPAT-mapping rows retain fixed-subset limitations; all-linear rows are diagnostic only and do not support HPAT-mapped execution claims.",
    )


def _scalability() -> tuple[pathlib.Path, list[pathlib.Path], str, str]:
    plt = _mpl()
    source = _first_existing(
        [REPO_ROOT / "tables" / "scalability_physical_proxy.csv", REPO_ROOT / "tables" / "scalability_sweep.csv"]
    )
    rows = []
    for r in read_csv(source):
        adc = r.get("adc_parallelism", r.get("adc_count_proxy", "0"))
        memory_bw = r.get("memory_bandwidth_gbps", r.get("memory_bandwidth_budget_gbps", "0"))
        thermal = r.get("thermal_calibration_multiplier", "1.0")
        if (
            int(float(r["pdpu_banks"])) == 2
            and int(float(r["tiles"])) == 2
            and int(float(adc)) == 16
            and float(memory_bw) == 128.0
            and float(thermal) == 1.0
        ):
            rows.append(r)
    fig, ax = plt.subplots(figsize=(5.8, 3.4))
    for model, color in zip(MODELS, [COLORS["blue"], COLORS["orange"], COLORS["green"]]):
        vals = sorted([r for r in rows if r["variant"] == model], key=lambda r: _safe_float(r["wavelengths"]))
        ax.plot(
            [_safe_float(r["wavelengths"]) for r in vals],
            [_safe_float(r["latency_estimate_ns"]) for r in vals],
            marker="o",
            linewidth=1.8,
            color=color,
            label=MODEL_LABELS[model],
        )
    ax.set_xlabel("Wavelength channels")
    ax.set_ylabel("Latency estimate (ns)")
    ax.set_title("Evidence-strengthening scalability proxy")
    ax.legend(frameon=False)
    png = _save(fig, _path("mpl_fig_scalability_sweep.png"))
    return (
        png,
        [source] + _existing([REPO_ROOT / "tables" / "p1_readiness_summary.json"]),
        "local/modelled scalability physical proxy",
        "Matplotlib-rendered evidence-strengthening scalability physical proxy. It is not physical layout closure or fabricated deployment evidence.",
    )


def _architecture_ablation() -> tuple[pathlib.Path, list[pathlib.Path], str, str]:
    plt = _mpl()
    source = REPO_ROOT / "tables" / "hpat_architecture_ablation.csv"
    rows = read_csv(source)
    wanted = [
        "baseline",
        "no_broadcast",
        "reprogrammed_weights",
        "wdm_channels_8",
        "wdm_channels_32",
        "pdpu_banks_1",
        "pdpu_banks_4",
        "precision_4bit",
        "precision_12bit",
        "optimistic_optical_only",
        "calibration_interval_100",
    ]
    fig, ax = plt.subplots(figsize=(8.4, 4.4))
    y = list(range(len(wanted)))
    height = 0.23
    for idx, model in enumerate(MODELS):
        values = []
        for ablation in wanted:
            match = [r for r in rows if r["variant"] == model and r["ablation"] == ablation]
            values.append(100.0 + _safe_float(match[0]["delta_energy_vs_baseline_percent"]) if match else 100.0)
        ypos = [v + (idx - 1) * height for v in y]
        ax.barh(ypos, values, height=height, label=MODEL_LABELS[model], color=[COLORS["blue"], COLORS["orange"], COLORS["green"]][idx])
    ax.set_yticks(y, wanted)
    ax.set_xlabel("Energy vs baseline (%)")
    ax.set_title("Evidence-strengthening modelled architecture ablation")
    ax.axvline(100, color="#222222", linewidth=0.8)
    ax.legend(frameon=False)
    png = _save(fig, _path("mpl_fig_architecture_ablation.png"))
    derived_rows = [
        {
            "ablation": ablation,
            "model": model,
            "energy_vs_baseline_percent": f"{100.0 + next((_safe_float(r['delta_energy_vs_baseline_percent']) for r in rows if r['variant'] == model and r['ablation'] == ablation), 0.0):.6f}",
        }
        for ablation in wanted
        for model in MODELS
    ]
    derived = _write_source(
        "mpl_fig_architecture_ablation.csv",
        derived_rows,
        ["ablation", "model", "energy_vs_baseline_percent"],
    )
    return (
        png,
        [source, derived] + _existing([REPO_ROOT / "tables" / "p1_readiness_summary.json"]),
        "local/modelled P1 architecture ablation",
        "Matplotlib-rendered evidence-strengthening HPAT architecture ablation. This is modelled/proxy evidence, not measured hardware evidence.",
    )


def _energy_uncertainty() -> tuple[pathlib.Path, list[pathlib.Path], str, str]:
    plt = _mpl()
    component_source = _resolved_energy_component_source()
    component_rows = read_csv(component_source)
    rows, uncertainty_sources = _resolved_uncertainty_rows(component_rows)
    cases = ["p05", "nominal", "p50", "p95"]
    models = [model for model in MODELS if any(row["model"] == model for row in rows)]
    fig, ax = plt.subplots(figsize=(6.2, 3.5))
    x = list(range(len(models)))
    width = 0.18
    colors = [COLORS["blue"], COLORS["orange"], COLORS["green"], COLORS["purple"]]
    for idx, case in enumerate(cases):
        values = []
        for model in models:
            match = [r for r in rows if r["model"] == model and r["case"] == case]
            values.append(_safe_float(match[0]["energy_mj"]) if match else 0.0)
        ax.bar([v + (idx - 1.5) * width for v in x], values, width=width, label=case, color=colors[idx])
    ax.set_xticks(x, [MODEL_LABELS.get(model, model) for model in models])
    ax.set_ylabel("Energy (mJ)")
    ax.set_title("Evidence-strengthening modelled energy uncertainty")
    ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.13), frameon=False)
    png = _save(fig, _path("mpl_fig_energy_uncertainty_sweep.png"))
    return (
        png,
        [component_source, *uncertainty_sources]
        + _existing(
            [
                REPO_ROOT / "tables" / "energy_unit_cost_source_ledger.csv",
                REPO_ROOT / "tables" / "p1_readiness_summary.json",
            ]
        ),
        "modelled component uncertainty sensitivity",
        "Matplotlib-rendered evidence-strengthening component uncertainty envelope around the normalized HPAT energy model. This is not calibrated silicon energy.",
    )


def _p2_layout_area() -> tuple[pathlib.Path, list[pathlib.Path], str, str]:
    plt = _mpl()
    source = REPO_ROOT / "tables" / "layout_area_feasibility_proxy.csv"
    rows = [
        r
        for r in read_csv(source)
        if int(float(r["wavelengths"])) == 16 and int(float(r["pdpu_banks"])) == 2 and int(float(r["tiles"])) == 2
    ]
    labels = [r["variant"].replace("MobileViT-", "") for r in rows]
    components = [
        ("MRR", "mrr_area_proxy_mm2", COLORS["green"]),
        ("Converters", "converter_area_proxy_mm2", COLORS["orange"]),
        ("Interconnect", "interconnect_area_proxy_mm2", COLORS["gray"]),
    ]
    fig, ax = plt.subplots(figsize=(6.0, 3.5))
    bottoms = [0.0 for _ in rows]
    for label, key, color in components:
        values = [_safe_float(r[key]) for r in rows]
        ax.bar(labels, values, bottom=bottoms, label=label, color=color)
        bottoms = [a + b for a, b in zip(bottoms, values)]
    ax.set_ylabel("Area proxy (mm2)")
    ax.set_title("Evidence-strengthening layout/area feasibility proxy")
    ax.legend(frameon=False)
    png = _save(fig, _path("mpl_fig_layout_area_feasibility_proxy.png"))
    return (
        png,
        [source, *_existing([REPO_ROOT / "tables" / "p2_readiness_summary.json"])],
        "local/modelled P2 layout-area proxy",
        "Matplotlib-rendered evidence-strengthening layout/area proxy for the fixed 16-wavelength, 2-bank, 2-tile configuration. Not physical-design closure.",
    )


def _p2_thermal_stress() -> tuple[pathlib.Path, list[pathlib.Path], str, str]:
    plt = _mpl()
    source = REPO_ROOT / "tables" / "thermal_tuning_stress.csv"
    rows = [
        r
        for r in read_csv(source)
        if int(float(r["retune_interval_inferences"])) == 1000
        and abs(float(r["thermal_calibration_multiplier"]) - 1.0) < 1e-9
    ]
    fig, ax = plt.subplots(figsize=(6.2, 3.5))
    variants = []
    for row in rows:
        if row["variant"] not in variants:
            variants.append(row["variant"])
    for variant, color in zip(variants, [COLORS["blue"], COLORS["orange"], COLORS["green"], COLORS["purple"]]):
        vals = sorted([r for r in rows if r["variant"] == variant], key=lambda r: _safe_float(r["thermal_drift_c"]))
        ax.plot(
            [_safe_float(r["thermal_drift_c"]) for r in vals],
            [_safe_float(r["energy_overhead_mj_proxy"]) for r in vals],
            marker="o",
            label=variant.replace("MobileViT-", ""),
            color=color,
        )
    ax.set_xlabel("Thermal drift (C)")
    ax.set_ylabel("Energy overhead proxy (mJ)")
    ax.set_title("Evidence-strengthening thermal tuning stress proxy")
    ax.legend(frameon=False)
    png = _save(fig, _path("mpl_fig_thermal_tuning_stress.png"))
    return (
        png,
        [source, *_existing([REPO_ROOT / "tables" / "p2_readiness_summary.json"])],
        "local/modelled P2 thermal tuning stress proxy",
        "Matplotlib-rendered evidence-strengthening thermal tuning stress proxy. Not packaged-device thermal validation.",
    )


def _p2_additional_family() -> tuple[pathlib.Path, list[pathlib.Path], str, str]:
    plt = _mpl()
    source = REPO_ROOT / "tables" / "additional_model_family_operator_summary.csv"
    rows = [r for r in read_csv(source) if int(float(r.get("row_count") or 0)) > 0]
    labels = [r["variant"].replace("EfficientFormer-", "EF-") for r in rows]
    x = list(range(len(rows)))
    width = 0.26
    fig, ax = plt.subplots(figsize=(7.0, 3.6))
    series = [
        ("PDPU-candidate", "pdpu_candidate_mac_share_percent", COLORS["green"], -width),
        ("Electronic remainder", "electronic_remainder_mac_share_percent", COLORS["gray"], 0.0),
        ("Hybrid support", "hybrid_support_mac_share_percent", COLORS["teal"], width),
    ]
    for label, key, color, offset in series:
        ax.bar([v + offset for v in x], [_safe_float(r[key]) for r in rows], width=width, label=label, color=color)
    ax.set_xticks(x, labels)
    ax.set_ylabel("MAC share (%)")
    ax.set_title("Evidence-strengthening additional-family mapping check")
    ax.legend(frameon=False)
    png = _save(fig, _path("mpl_fig_additional_model_family_mapping.png"))
    return (
        png,
        [source, *_existing([REPO_ROOT / "tables" / "p2_readiness_summary.json"])],
        "local/modelled P2 additional-family mapping proxy",
        "Matplotlib-rendered evidence-strengthening additional-family hook trace summary. Supports bounded mapping plausibility only.",
    )


FIGURE_BUILDERS = [
    _fig5_operator_amdahl_combo,
    _fig6_energy_uncertainty_combo,
    _fig7_mixed_evidence_context,
    _supp_energy_break_even_sensitivity,
    _energy_breakdown,
    _operator_coverage,
    _speedup_bound,
    _qkv_traffic,
    _nonideality,
    _fixed_subset_dose_response,
    _supp_fixed_subset_stress_modes,
    _fixed_subset_safe_region,
    _fixed_subset_worst_class_drop,
    _fixed_subset_margin_drift,
    _boundary_ablation,
    _scalability,
    _architecture_ablation,
    _energy_uncertainty,
    _p2_layout_area,
    _p2_thermal_stress,
    _p2_additional_family,
]


def run(output_dir: pathlib.Path) -> dict[str, Any]:
    ensure_dir(output_dir)
    ensure_dir(OUT_DIR)
    manifest = base_manifest("render_matplotlib_evidence_figures", "matplotlib-rendered no-silicon evidence figures")
    rendered: list[dict[str, str]] = []
    skipped: list[dict[str, str]] = []
    for build in FIGURE_BUILDERS:
        try:
            png, sources, evidence_label, caption = build()
            sidecar = figure_sidecar(
                output_path=png,
                repo_root=REPO_ROOT,
                source_paths=sources,
                evidence_label=evidence_label,
                caption=caption,
                notes=[
                    "Rendered with matplotlib as a raster PNG data figure.",
                    "No SVG/PDF/TikZ/vector architecture output is generated by this script.",
                ],
            )
            rendered.append({"figure": relative(png), "sidecar": relative(sidecar)})
        except Exception as exc:
            skipped.append({"figure": build.__name__.removeprefix("_"), "reason": str(exc)})

    manifest_path = output_dir / "render_matplotlib_evidence_figures_manifest.json"
    manifest.update(
        {
            "status": "ok" if not skipped else "partial",
            "figures_dir": relative(OUT_DIR),
            "rendered": rendered,
            "skipped": skipped,
            "caffeinate_used": False,
            "caffeinate_reason": "Not used; matplotlib figure rendering is short and deterministic.",
        }
    )
    write_json(manifest_path, manifest)
    return {"manifest": manifest_path, "rendered": rendered, "skipped": skipped}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--config", default=None, help="Accepted for run_all compatibility; unused.")
    args = parser.parse_args()
    outputs = run(pathlib.Path(args.output_dir))
    print(json.dumps({k: relative(v) if isinstance(v, pathlib.Path) else v for k, v in outputs.items()}, indent=2))


if __name__ == "__main__":
    main()
