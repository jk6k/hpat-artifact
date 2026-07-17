from __future__ import annotations

import argparse
import json
import math
import pathlib
from typing import Any

from _common import REPO_ROOT, base_manifest, ensure_dir, read_csv, relative, sha256_file, write_csv, write_json
from hpat_eval.manifests import figure_sidecar
from hpat_eval.plotting import grouped_metric_panels, horizontal_grouped_bar, line_panel, stacked_bar


def _exists(path: pathlib.Path) -> bool:
    return path.exists() and path.stat().st_size > 0


def _first_existing(paths: list[pathlib.Path]) -> pathlib.Path | None:
    for path in paths:
        if _exists(path):
            return path
    return None


def _existing(paths: list[pathlib.Path]) -> list[pathlib.Path]:
    return [path for path in paths if _exists(path)]


def _copy_rows(path: pathlib.Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> pathlib.Path:
    write_csv(path, rows, fieldnames)
    return path


def _run_record(path: pathlib.Path, output_dir: pathlib.Path) -> str:
    return path.resolve().relative_to(output_dir.resolve()).as_posix()


def _energy_rows(tables_dir: pathlib.Path) -> tuple[list[dict[str, Any]], pathlib.Path | None]:
    component_path = tables_dir / "hpat_energy_by_component.csv"
    if _exists(component_path):
        rows = read_csv(component_path)
        return rows, component_path
    legacy = tables_dir / "energy_breakdown.csv"
    if not _exists(legacy):
        return [], None
    rows = []
    for row in read_csv(legacy):
        for model, key in [
            ("MobileViT-XXS", "xxs_mj"),
            ("MobileViT-XS", "xs_mj"),
            ("MobileViT-S", "s_mj"),
        ]:
            rows.append(
                {
                    "model_variant": model,
                    "component_group": row["component_group"],
                    "energy_mj": row[key],
                    "evidence_label": row.get("claim_status", "modelled allocation"),
                }
            )
    return rows, legacy


def _operator_domain_rows(path: pathlib.Path) -> list[dict[str, Any]]:
    buckets: dict[tuple[str, str], float] = {}
    for row in read_csv(path):
        key = (row["model"], row["execution_domain"])
        buckets[key] = buckets.get(key, 0.0) + float(row.get("estimated_macs") or 0.0)
    return [
        {"model_variant": model, "execution_domain": domain, "estimated_macs": f"{value:.0f}"}
        for (model, domain), value in sorted(buckets.items())
    ]


def _qkv_figure_rows(path: pathlib.Path) -> list[dict[str, Any]]:
    rows = []
    for row in read_csv(path):
        if int(float(row["bit_width"])) != 8 or int(float(row["n_tokens"])) != 196:
            continue
        group = f"{row['variant'].replace('MobileViT-', '')} {row['weight_mode']}"
        for component, key in [
            ("input", "activation_input_bytes"),
            ("Q/K/V output", "qkv_projection_output_bytes"),
            ("attention score", "attention_score_bytes"),
            ("value product", "value_product_bytes"),
            ("electronic remainder", "electronic_remainder_bytes"),
            ("weight stream", "weight_stream_bytes"),
            ("programming", "programming_bytes"),
            ("bus", "bus_bytes"),
        ]:
            legacy_bits_key = {
                "activation_input_bytes": "input_bits",
                "qkv_projection_output_bytes": "qkv_output_bits",
                "weight_stream_bytes": "weight_stream_bits",
                "programming_bytes": "programming_bits",
                "bus_bytes": "bus_bits",
            }.get(key)
            if key in row:
                traffic_kib = float(row[key]) / 1024.0
            elif legacy_bits_key and legacy_bits_key in row:
                traffic_kib = float(row[legacy_bits_key]) / 8.0 / 1024.0
            else:
                traffic_kib = 0.0
            rows.append(
                {
                    "case": group,
                    "traffic_component": component,
                    "traffic_kib": f"{traffic_kib:.6f}",
                }
            )
    return rows


def _nonideality_summary_rows(path: pathlib.Path) -> list[dict[str, Any]]:
    short = {
        "gaussian_pd_tia_noise": "PD/TIA noise",
        "wdm_adjacent_crosstalk": "WDM crosstalk",
        "uniform_converter_quantization": "converter quantization",
        "insertion_loss": "insertion loss",
        "wavelength_detuning": "wavelength detuning",
        "mrr_variation": "MRR variation",
        "thermal_drift": "thermal drift",
    }
    buckets: dict[tuple[str, str], float] = {}
    for row in read_csv(path):
        key = (short.get(row["effect"], row["effect"]), row["variant"].replace("MobileViT-", ""))
        buckets[key] = max(buckets.get(key, 0.0), float(row["mean_relative_error"]))
    return [
        {
            "effect": effect,
            "variant": variant,
            "max_mean_relative_error": f"{value:.8f}",
        }
        for (effect, variant), value in sorted(buckets.items())
    ]


def _nonideality_accuracy_rows(path: pathlib.Path) -> list[dict[str, Any]]:
    buckets: dict[tuple[str, str], float] = {}
    for row in read_csv(path):
        if int(float(row.get("label_count") or 0)) <= 0 or row.get("top1_delta") in ("", None):
            continue
        key = (row["effect"], row["variant"].replace("MobileViT-", ""))
        buckets[key] = max(buckets.get(key, 0.0), abs(float(row["top1_delta"])))
    return [
        {"effect": effect, "variant": variant, "top1_accuracy_drop_percent": f"{value:.6f}"}
        for (effect, variant), value in sorted(buckets.items())
    ]


def _scalability_figure_rows(path: pathlib.Path) -> list[dict[str, Any]]:
    rows = []
    for row in read_csv(path):
        adc = row.get("adc_parallelism", row.get("adc_count_proxy", "0"))
        memory_bw = row.get("memory_bandwidth_gbps", row.get("memory_bandwidth_budget_gbps", "0"))
        thermal = row.get("thermal_calibration_multiplier", "1.0")
        if (
            int(float(row["pdpu_banks"])) == 2
            and int(float(row["tiles"])) == 2
            and int(float(adc)) == 16
            and float(memory_bw) == 128.0
            and float(thermal) == 1.0
        ):
            rows.append(
                {
                    "panel": "PDPU banks=2, tiles=2, adc=16, mem=128Gbps",
                    "variant": row["variant"].replace("MobileViT-", ""),
                    "wavelengths": row["wavelengths"],
                    "latency_estimate_ns": row["latency_estimate_ns"],
                }
            )
    return rows


def _architecture_ablation_figure_rows(path: pathlib.Path) -> list[dict[str, Any]]:
    wanted = {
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
    }
    rows = []
    for row in read_csv(path):
        if row["ablation"] not in wanted:
            continue
        rows.append(
            {
                "ablation": row["ablation"],
                "variant": row["variant"].replace("MobileViT-", ""),
                "energy_vs_baseline_percent": f"{100.0 + float(row['delta_energy_vs_baseline_percent']):.6f}",
            }
        )
    return rows


def _speedup_bound_rows(path: pathlib.Path) -> list[dict[str, Any]]:
    rows = []
    for row in read_csv(path):
        rows.append(
            {
                "panel": "Amdahl bound from traced electronic remainder",
                "model": row["model"].replace("MobileViT-", ""),
                "optical_speedup_assumption": row["optical_speedup_assumption"],
                "optical_speedup_log2": f"{math.log2(float(row['optical_speedup_assumption'])):.6f}",
                "e2e_speedup_upper_bound": row["e2e_speedup_upper_bound"],
            }
        )
    return rows


def _energy_uncertainty_figure_rows(path: pathlib.Path) -> list[dict[str, Any]]:
    rows = []
    for row in read_csv(path):
        rows.append(
            {
                "model": row["model"],
                "case": row["case"],
                "metric": "energy uncertainty",
                "unit": "mJ",
                "energy_mj": row["energy_mj"],
            }
        )
    return rows


def _layout_area_figure_rows(path: pathlib.Path) -> list[dict[str, Any]]:
    rows = []
    for row in read_csv(path):
        if (
            int(float(row["wavelengths"])) != 16
            or int(float(row["pdpu_banks"])) != 2
            or int(float(row["tiles"])) != 2
        ):
            continue
        case = row["variant"].replace("MobileViT-", "")
        for component, key in [
            ("MRR proxy", "mrr_area_proxy_mm2"),
            ("converter proxy", "converter_area_proxy_mm2"),
            ("interconnect proxy", "interconnect_area_proxy_mm2"),
        ]:
            rows.append({"case": case, "area_component": component, "area_mm2": row[key]})
    return rows


def _thermal_stress_figure_rows(path: pathlib.Path) -> list[dict[str, Any]]:
    rows = []
    for row in read_csv(path):
        if int(float(row["retune_interval_inferences"])) != 1000:
            continue
        if abs(float(row["thermal_calibration_multiplier"]) - 1.0) > 1e-9:
            continue
        rows.append(
            {
                "panel": "retune interval=1000, multiplier=1.0",
                "variant": row["variant"].replace("MobileViT-", ""),
                "thermal_drift_c": row["thermal_drift_c"],
                "energy_overhead_mj_proxy": row["energy_overhead_mj_proxy"],
            }
        )
    return rows


def _additional_family_figure_rows(path: pathlib.Path) -> list[dict[str, Any]]:
    rows = []
    for row in read_csv(path):
        if int(float(row.get("row_count") or 0)) <= 0:
            continue
        for metric, key in [
            ("PDPU-candidate MAC share", "pdpu_candidate_mac_share_percent"),
            ("electronic remainder MAC share", "electronic_remainder_mac_share_percent"),
            ("hybrid support MAC share", "hybrid_support_mac_share_percent"),
        ]:
            rows.append({"variant": row["variant"], "metric": metric, "share_percent": row[key]})
    return rows


def run(output_dir: pathlib.Path) -> dict[str, Any]:
    output_dir = output_dir.resolve()
    ensure_dir(output_dir)
    tables_dir = ensure_dir(output_dir / "tables")
    fig_dir = ensure_dir(output_dir / "figures")
    manifest = base_manifest("render_experiment_figures", "experiment-result figure rendering")
    rendered: list[dict[str, Any]] = []
    skipped: list[dict[str, str]] = []

    try:
        import PIL  # noqa: F401
    except Exception as exc:
        manifest.update({"status": "blocked", "blocked_reason": f"PIL/Pillow unavailable: {exc}"})
        manifest_path = output_dir / "render_experiment_figures_manifest.json"
        write_json(manifest_path, manifest)
        return {"manifest": manifest_path, "rendered": rendered, "skipped": skipped}

    fig6_csv = tables_dir / "fig6_evidence_repaired.csv"
    if _exists(fig6_csv):
        rows = read_csv(fig6_csv)
        source = _copy_rows(fig_dir / "fig6_mixed_evidence_context.csv", rows, list(rows[0].keys()))
        png = grouped_metric_panels(
            fig_dir / "fig6_mixed_evidence_context.png",
            rows,
            title="Mixed-evidence MobileViT comparison context",
            group_key="model_variant",
            series_key="platform_label",
            metric_key="metric",
            value_key="value",
            unit_key="unit",
        )
        sidecar = figure_sidecar(
            output_path=png,
            repo_root=output_dir,
            source_paths=[source, fig6_csv],
            evidence_label="mixed: provisional / measured desktop reference / modelled",
            caption="Mixed-evidence latency, energy, and power context. HPAT rows are estimated/modelled, not measured edge or silicon results.",
        )
        rendered.append({"figure": _run_record(png, output_dir), "sidecar": _run_record(sidecar, output_dir)})
    else:
        skipped.append({"figure": "fig6_mixed_evidence_context", "reason": "missing tables/fig6_evidence_repaired.csv"})

    energy_rows, energy_source = _energy_rows(tables_dir)
    if energy_rows and energy_source:
        calibrated = any(row.get("activity_source") == "simulator_export" for row in energy_rows) and all(
            float(row.get("normalization_factor") or 1.0) == 1.0 for row in energy_rows
        )
        energy_evidence_label = (
            "modelled from simulator activity counts and explicit unit costs"
            if calibrated
            else "modelled / normalized energy allocation"
        )
        energy_caption = (
            "System-level HPAT energy breakdown by component, modelled from simulator activity counts and explicit unit costs. This is not silicon-measured energy."
            if calibrated
            else "System-level HPAT energy breakdown by component. Values are modelled and normalized to the HPAT energy envelope unless simulator activity is provided."
        )
        source = _copy_rows(fig_dir / "fig_energy_breakdown_stacked.csv", energy_rows, list(energy_rows[0].keys()))
        png = stacked_bar(
            fig_dir / "fig_energy_breakdown_stacked.png",
            energy_rows,
            title="System-level HPAT energy breakdown",
            group_key="model_variant",
            stack_key="component_group",
            value_key="energy_mj",
            ylabel="Energy (mJ)",
        )
        sidecar = figure_sidecar(
            output_path=png,
            repo_root=output_dir,
            source_paths=[source, energy_source],
            evidence_label=energy_evidence_label,
            caption=energy_caption,
        )
        rendered.append({"figure": _run_record(png, output_dir), "sidecar": _run_record(sidecar, output_dir)})
    else:
        skipped.append({"figure": "fig_energy_breakdown_stacked", "reason": "missing energy CSV"})

    op_csv = tables_dir / "mobilevit_operator_activity.csv"
    if _exists(op_csv):
        rows = _operator_domain_rows(op_csv)
        source = _copy_rows(fig_dir / "fig_operator_domain_breakdown.csv", rows, list(rows[0].keys()))
        png = stacked_bar(
            fig_dir / "fig_operator_domain_breakdown.png",
            rows,
            title="MobileViT operator-domain breakdown",
            group_key="model_variant",
            stack_key="execution_domain",
            value_key="estimated_macs",
            ylabel="Estimated MACs",
        )
        sidecar = figure_sidecar(
            output_path=png,
            repo_root=output_dir,
            source_paths=[source, op_csv],
            evidence_label="local trace or model/config-derived proxy",
            caption="Operator-domain breakdown showing PDPU-candidate linear/MVM work versus electronic remainder. Proxy rows must not be described as measured MobileViT runtime.",
        )
        rendered.append({"figure": _run_record(png, output_dir), "sidecar": _run_record(sidecar, output_dir)})
    else:
        skipped.append({"figure": "fig_operator_domain_breakdown", "reason": "missing mobilevit_operator_activity.csv"})

    qkv_csv = _first_existing(
        [tables_dir / "qkv_traffic_calibrated.csv", tables_dir / "qkv_traffic_sensitivity.csv"]
    )
    if qkv_csv:
        rows = _qkv_figure_rows(qkv_csv)
        source = _copy_rows(fig_dir / "fig_qkv_traffic_sensitivity.csv", rows, list(rows[0].keys()))
        png = stacked_bar(
            fig_dir / "fig_qkv_traffic_sensitivity.png",
            rows,
            title="Q/K/V traffic sensitivity at 8-bit, N=196",
            group_key="case",
            stack_key="traffic_component",
            value_key="traffic_kib",
            ylabel="Traffic (KiB)",
        )
        sidecar = figure_sidecar(
            output_path=png,
            repo_root=output_dir,
            source_paths=[source, qkv_csv]
            + _existing(
                [
                    tables_dir / "mobilevit_operator_activity.csv",
                    tables_dir / "p1_readiness_summary.json",
                ]
            ),
            evidence_label="local/modelled P1 Q/K/V traffic calibration",
            caption="Q/K/V activation, attention, value-product, electronic-remainder, weight, programming, and bus traffic. This is modelled/proxy, not measured memory energy.",
        )
        rendered.append({"figure": _run_record(png, output_dir), "sidecar": _run_record(sidecar, output_dir)})
    else:
        skipped.append({"figure": "fig_qkv_traffic_sensitivity", "reason": "missing qkv_traffic_sensitivity.csv"})

    non_csv = tables_dir / "nonideality_accuracy_sweep.csv"
    if _exists(non_csv):
        accuracy_rows = _nonideality_accuracy_rows(non_csv)
        rows = accuracy_rows or _nonideality_summary_rows(non_csv)
        source = _copy_rows(fig_dir / "fig_nonideality_sensitivity.csv", rows, list(rows[0].keys()))
        png = horizontal_grouped_bar(
            fig_dir / "fig_nonideality_sensitivity.png",
            rows,
            title="Dataset accuracy drop under selected non-idealities" if accuracy_rows else "Selected non-ideality and analytical sensitivity proxy",
            group_key="effect",
            series_key="variant",
            value_key="top1_accuracy_drop_percent" if accuracy_rows else "max_mean_relative_error",
            xlabel="Worst top-1 accuracy drop (%)" if accuracy_rows else "Worst mean relative error across configured sweep",
        )
        sidecar = figure_sidecar(
            output_path=png,
            repo_root=output_dir,
            source_paths=[source, non_csv],
            evidence_label="dataset-coupled MobileViT accuracy subset" if accuracy_rows else "modelled selected non-ideality / analytical sensitivity",
            caption=(
                "Top-1 accuracy drop on a fixed labeled MobileViT subset under selected non-ideality perturbations. Not silicon robustness."
                if accuracy_rows
                else "Sensitivity proxy across noise, crosstalk, precision, insertion loss, detuning, MRR variation, and thermal drift. Not silicon robustness."
            ),
        )
        rendered.append({"figure": _run_record(png, output_dir), "sidecar": _run_record(sidecar, output_dir)})
    else:
        skipped.append({"figure": "fig_nonideality_sensitivity", "reason": "missing nonideality_accuracy_sweep.csv"})

    scale_csv = _first_existing(
        [tables_dir / "scalability_physical_proxy.csv", tables_dir / "scalability_sweep.csv"]
    )
    if scale_csv:
        rows = _scalability_figure_rows(scale_csv)
        source = _copy_rows(fig_dir / "fig_scalability_sweep.csv", rows, list(rows[0].keys()))
        png = line_panel(
            fig_dir / "fig_scalability_sweep.png",
            rows,
            title="Modelled scalability trend across WDM configurations",
            x_key="wavelengths",
            y_key="latency_estimate_ns",
            series_key="variant",
            panel_key="panel",
            ylabel="Latency (ns)",
        )
        sidecar = figure_sidecar(
            output_path=png,
            repo_root=output_dir,
            source_paths=[source, scale_csv, * _existing([tables_dir / "p1_readiness_summary.json"])],
            evidence_label="local/modelled scalability physical proxy",
            caption="Modelled latency trend across wavelength counts for a fixed PDPU/memory configuration with resource proxies. Not physical layout closure or fabricated deployment evidence.",
        )
        rendered.append({"figure": _run_record(png, output_dir), "sidecar": _run_record(sidecar, output_dir)})
    else:
        skipped.append({"figure": "fig_scalability_sweep", "reason": "missing scalability_sweep.csv"})

    ablation_csv = tables_dir / "hpat_architecture_ablation.csv"
    if _exists(ablation_csv):
        rows = _architecture_ablation_figure_rows(ablation_csv)
        source = _copy_rows(fig_dir / "fig_architecture_ablation.csv", rows, list(rows[0].keys()))
        png = horizontal_grouped_bar(
            fig_dir / "fig_architecture_ablation.png",
            rows,
            title="Modelled HPAT architecture ablation",
            group_key="ablation",
            series_key="variant",
            value_key="energy_vs_baseline_percent",
            xlabel="Energy vs baseline (%)",
        )
        sidecar = figure_sidecar(
            output_path=png,
            repo_root=output_dir,
            source_paths=[source, ablation_csv, * _existing([tables_dir / "p1_readiness_summary.json"])],
            evidence_label="local/modelled P1 architecture ablation",
            caption="Modelled HPAT architecture ablation relative to the resident-weight, broadcast-enabled baseline. This is not measured hardware evidence.",
        )
        rendered.append({"figure": _run_record(png, output_dir), "sidecar": _run_record(sidecar, output_dir)})
    else:
        skipped.append({"figure": "fig_architecture_ablation", "reason": "missing hpat_architecture_ablation.csv"})

    speed_csv = tables_dir / "e2e_speedup_bound.csv"
    if _exists(speed_csv):
        rows = _speedup_bound_rows(speed_csv)
        source = _copy_rows(fig_dir / "fig_e2e_speedup_bound.csv", rows, list(rows[0].keys()))
        png = line_panel(
            fig_dir / "fig_e2e_speedup_bound.png",
            rows,
            title="End-to-end speedup bound from electronic remainder",
            x_key="optical_speedup_log2",
            y_key="e2e_speedup_upper_bound",
            series_key="model",
            panel_key="panel",
            ylabel="E2E speedup upper bound",
            xlabel="log2(optical speedup assumption)",
        )
        sidecar = figure_sidecar(
            output_path=png,
            repo_root=output_dir,
            source_paths=[source, speed_csv],
            evidence_label="Amdahl-style bound from local hook trace",
            caption="Upper bound on end-to-end speedup under optical speedup assumptions, limited by traced electronic remainder. Not measured HPAT speedup.",
        )
        rendered.append({"figure": _run_record(png, output_dir), "sidecar": _run_record(sidecar, output_dir)})
    else:
        skipped.append({"figure": "fig_e2e_speedup_bound", "reason": "missing e2e_speedup_bound.csv"})

    uncertainty_csv = tables_dir / "energy_uncertainty_summary.csv"
    full_uncertainty_csv = tables_dir / "energy_uncertainty_sweep.csv"
    if _exists(uncertainty_csv):
        rows = _energy_uncertainty_figure_rows(uncertainty_csv)
        source = _copy_rows(fig_dir / "fig_energy_uncertainty_sweep.csv", rows, list(rows[0].keys()))
        png = grouped_metric_panels(
            fig_dir / "fig_energy_uncertainty_sweep.png",
            rows,
            title="Modelled HPAT energy uncertainty envelope",
            group_key="model",
            series_key="case",
            metric_key="metric",
            value_key="energy_mj",
            unit_key="unit",
        )
        sidecar = figure_sidecar(
            output_path=png,
            repo_root=output_dir,
            source_paths=[source, uncertainty_csv, full_uncertainty_csv]
            + _existing(
                [
                    tables_dir / "energy_unit_cost_source_ledger.csv",
                    tables_dir / "p1_readiness_summary.json",
                ]
            ),
            evidence_label="modelled component uncertainty sensitivity",
            caption="Component multiplier sensitivity around the normalized HPAT energy model. This is not calibrated silicon energy.",
        )
        rendered.append({"figure": _run_record(png, output_dir), "sidecar": _run_record(sidecar, output_dir)})
    else:
        skipped.append({"figure": "fig_energy_uncertainty_sweep", "reason": "missing energy_uncertainty_summary.csv"})

    layout_csv = tables_dir / "layout_area_feasibility_proxy.csv"
    if _exists(layout_csv):
        rows = _layout_area_figure_rows(layout_csv)
        if rows:
            source = _copy_rows(fig_dir / "fig_layout_area_feasibility_proxy.csv", rows, list(rows[0].keys()))
            png = stacked_bar(
                fig_dir / "fig_layout_area_feasibility_proxy.png",
                rows,
                title="P2 layout/area feasibility proxy",
                group_key="case",
                stack_key="area_component",
                value_key="area_mm2",
                ylabel="Area proxy (mm2)",
            )
            sidecar = figure_sidecar(
                output_path=png,
                repo_root=output_dir,
                source_paths=[source, layout_csv, *_existing([tables_dir / "p2_readiness_summary.json"])],
                evidence_label="local/modelled P2 layout-area proxy",
                caption="Layout/area feasibility proxy for the fixed 16-wavelength, 2-bank, 2-tile configuration. This is not physical-design closure.",
            )
            rendered.append({"figure": _run_record(png, output_dir), "sidecar": _run_record(sidecar, output_dir)})
        else:
            skipped.append({"figure": "fig_layout_area_feasibility_proxy", "reason": "no fixed 16wl/2bank/2tile rows"})
    else:
        skipped.append({"figure": "fig_layout_area_feasibility_proxy", "reason": "missing layout_area_feasibility_proxy.csv"})

    thermal_csv = tables_dir / "thermal_tuning_stress.csv"
    if _exists(thermal_csv):
        rows = _thermal_stress_figure_rows(thermal_csv)
        if rows:
            source = _copy_rows(fig_dir / "fig_thermal_tuning_stress.csv", rows, list(rows[0].keys()))
            png = line_panel(
                fig_dir / "fig_thermal_tuning_stress.png",
                rows,
                title="P2 thermal tuning stress proxy",
                x_key="thermal_drift_c",
                y_key="energy_overhead_mj_proxy",
                series_key="variant",
                panel_key="panel",
                ylabel="Energy overhead proxy (mJ)",
                xlabel="Thermal drift (C)",
            )
            sidecar = figure_sidecar(
                output_path=png,
                repo_root=output_dir,
                source_paths=[source, thermal_csv, *_existing([tables_dir / "p2_readiness_summary.json"])],
                evidence_label="local/modelled P2 thermal tuning stress proxy",
                caption="Thermal tuning stress proxy across configured drift values at fixed retune interval and multiplier. This is not packaged-device thermal validation.",
            )
            rendered.append({"figure": _run_record(png, output_dir), "sidecar": _run_record(sidecar, output_dir)})
        else:
            skipped.append({"figure": "fig_thermal_tuning_stress", "reason": "no fixed retune/multiplier rows"})
    else:
        skipped.append({"figure": "fig_thermal_tuning_stress", "reason": "missing thermal_tuning_stress.csv"})

    family_csv = tables_dir / "additional_model_family_operator_summary.csv"
    if _exists(family_csv):
        rows = _additional_family_figure_rows(family_csv)
        if rows:
            source = _copy_rows(fig_dir / "fig_additional_model_family_mapping.csv", rows, list(rows[0].keys()))
            png = horizontal_grouped_bar(
                fig_dir / "fig_additional_model_family_mapping.png",
                rows,
                title="P2 additional model-family mapping check",
                group_key="variant",
                series_key="metric",
                value_key="share_percent",
                xlabel="MAC share (%)",
            )
            sidecar = figure_sidecar(
                output_path=png,
                repo_root=output_dir,
                source_paths=[source, family_csv, *_existing([tables_dir / "p2_readiness_summary.json"])],
                evidence_label="local/modelled P2 additional-family mapping proxy",
                caption="Additional-family hook trace summary showing PDPU-candidate and electronic-remainder MAC shares. This supports bounded mapping plausibility only.",
            )
            rendered.append({"figure": _run_record(png, output_dir), "sidecar": _run_record(sidecar, output_dir)})
        else:
            skipped.append({"figure": "fig_additional_model_family_mapping", "reason": "no trace-backed additional-family rows"})
    else:
        skipped.append({"figure": "fig_additional_model_family_mapping", "reason": "missing additional_model_family_operator_summary.csv"})

    manifest_path = output_dir / "render_experiment_figures_manifest.json"
    manifest.update(
        {
            "status": "ok",
            "figures_dir": _run_record(fig_dir, output_dir),
            "rendered": rendered,
            "skipped": skipped,
            "caffeinate_used": False,
            "caffeinate_reason": "Not used; figure rendering is short and deterministic.",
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
