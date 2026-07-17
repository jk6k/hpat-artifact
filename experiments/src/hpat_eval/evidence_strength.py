from __future__ import annotations

from typing import Any


def _f(row: dict[str, Any], key: str) -> float:
    value = row.get(key, 0)
    if value in ("", None):
        return 0.0
    return float(value)


def operator_domain_summary_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_model: dict[str, dict[str, Any]] = {}
    for row in rows:
        model = row["model"]
        bucket = by_model.setdefault(
            model,
            {
                "model": model,
                "backend": row.get("backend", ""),
                "trace_source": row.get("trace_source", ""),
                "total_rows": 0,
                "total_macs": 0.0,
                "pdpu_candidate_macs": 0.0,
                "electronic_remainder_macs": 0.0,
                "hybrid_support_macs": 0.0,
                "total_input_bytes": 0.0,
                "total_output_bytes": 0.0,
                "total_weight_bytes": 0.0,
                "nonlinear_ops": 0.0,
            },
        )
        macs = _f(row, "estimated_macs")
        bucket["total_rows"] += 1
        bucket["total_macs"] += macs
        bucket["total_input_bytes"] += _f(row, "input_bytes")
        bucket["total_output_bytes"] += _f(row, "output_bytes")
        bucket["total_weight_bytes"] += _f(row, "weight_bytes")
        bucket["nonlinear_ops"] += _f(row, "nonlinear_ops")
        domain = row.get("execution_domain", "")
        if domain == "PDPU-candidate linear/MVM":
            bucket["pdpu_candidate_macs"] += macs
        elif domain == "electronic remainder":
            bucket["electronic_remainder_macs"] += macs
        else:
            bucket["hybrid_support_macs"] += macs

    out: list[dict[str, Any]] = []
    order = {"MobileViT-XXS": 0, "MobileViT-XS": 1, "MobileViT-S": 2}
    for model, bucket in sorted(by_model.items(), key=lambda item: order.get(item[0], 99)):
        total = bucket["total_macs"] or 1.0
        electronic = bucket["electronic_remainder_macs"] + bucket["hybrid_support_macs"]
        out.append(
            {
                "model": model,
                "backend": bucket["backend"],
                "trace_source": bucket["trace_source"],
                "total_rows": bucket["total_rows"],
                "total_macs": f"{bucket['total_macs']:.0f}",
                "pdpu_candidate_macs": f"{bucket['pdpu_candidate_macs']:.0f}",
                "electronic_remainder_macs": f"{electronic:.0f}",
                "pdpu_candidate_mac_share_percent": f"{100.0 * bucket['pdpu_candidate_macs'] / total:.4f}",
                "electronic_remainder_mac_share_percent": f"{100.0 * electronic / total:.4f}",
                "total_input_mib": f"{bucket['total_input_bytes'] / 1024.0 / 1024.0:.6f}",
                "total_output_mib": f"{bucket['total_output_bytes'] / 1024.0 / 1024.0:.6f}",
                "total_weight_mib": f"{bucket['total_weight_bytes'] / 1024.0 / 1024.0:.6f}",
                "nonlinear_ops": f"{bucket['nonlinear_ops']:.0f}",
                "evidence_label": "local torch/timm hook trace summary; not edge evidence",
            }
        )
    return out


def speedup_bound_rows(summary_rows: list[dict[str, Any]], optical_speedups: list[float]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for row in summary_rows:
        f_elec = float(row["electronic_remainder_mac_share_percent"]) / 100.0
        for speedup in optical_speedups:
            bound = 1.0 / (f_elec + (1.0 - f_elec) / float(speedup)) if speedup > 0 else 1.0
            rows.append(
                {
                    "model": row["model"],
                    "electronic_fraction": f"{f_elec:.8f}",
                    "pdpu_candidate_fraction": f"{1.0 - f_elec:.8f}",
                    "optical_speedup_assumption": f"{float(speedup):.6f}",
                    "e2e_speedup_upper_bound": f"{bound:.6f}",
                    "evidence_label": (
                        "Conservative traced-Linear baseline Amdahl bound; "
                        "not the paper-facing reasonable-high boundary and not measured HPAT speedup"
                    ),
                }
            )
    return rows


MAPPING_SCENARIOS = [
    {
        "scenario": "linear_only",
        "label": "Traced Linear only",
        "groups": {
            "pointwise_projection",
            "qkv_projection",
            "attention_output_projection",
            "ffn_linear",
            "classifier_linear",
        },
        "evidence_tier": "local module-hook trace",
        "claim_status": "conservative trace-only baseline",
    },
    {
        "scenario": "plus_pointwise_attention",
        "label": "Reasonable-high: + 1x1 conv + attention matmuls",
        "groups": {
            "pointwise_projection",
            "qkv_projection",
            "attention_output_projection",
            "ffn_linear",
            "classifier_linear",
            "pointwise_conv",
            "attention_score",
            "attention_value",
        },
        "evidence_tier": "local module trace plus attention-shape-derived function-op estimate",
        "claim_status": "paper-facing reasonable-high boundary",
    },
    {
        "scenario": "maximal_all_mac",
        "label": "Maximal direct-streaming all-MAC mapping",
        "groups": {
            "pointwise_projection",
            "qkv_projection",
            "attention_output_projection",
            "ffn_linear",
            "classifier_linear",
            "pointwise_conv",
            "attention_score",
            "attention_value",
            "spatial_conv",
            "depthwise_conv",
        },
        "evidence_tier": "local shape/MAC trace with analytical direct sliding-window convolution lowering",
        "claim_status": "engineering-only analytical ceiling; not paper-facing",
    },
]


def operator_mapping_scenario_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Summarize increasingly broad mapping boundaries without promoting them to measurements."""
    by_model: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        by_model.setdefault(row["model"], []).append(row)
    order = {"MobileViT-XXS": 0, "MobileViT-XS": 1, "MobileViT-S": 2}
    out: list[dict[str, Any]] = []
    for model, model_rows in sorted(by_model.items(), key=lambda item: order.get(item[0], 99)):
        total = sum(_f(row, "estimated_macs") for row in model_rows) or 1.0
        for scenario in MAPPING_SCENARIOS:
            mapped = sum(
                _f(row, "estimated_macs")
                for row in model_rows
                if row.get("op_group") in scenario["groups"]
            )
            remainder = max(total - mapped, 0.0)
            out.append(
                {
                    "model": model,
                    "scenario": scenario["scenario"],
                    "scenario_label": scenario["label"],
                    "total_macs": f"{total:.0f}",
                    "mapped_macs": f"{mapped:.0f}",
                    "electronic_remainder_macs": f"{remainder:.0f}",
                    "mapped_mac_share_percent": f"{100.0 * mapped / total:.4f}",
                    "electronic_remainder_share_percent": f"{100.0 * remainder / total:.4f}",
                    "evidence_tier": scenario["evidence_tier"],
                    "claim_status": scenario["claim_status"],
                    "claim_boundary": (
                        "Mapping opportunity and Amdahl design bound only; not measured HPAT runtime, "
                        "energy, edge deployment, or fabricated-silicon evidence."
                    ),
                }
            )
    return out


def scenario_speedup_bound_rows(
    scenario_rows: list[dict[str, Any]], optical_speedups: list[float]
) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for row in scenario_rows:
        f_map = float(row["mapped_mac_share_percent"]) / 100.0
        for speedup in optical_speedups:
            bound = 1.0 / ((1.0 - f_map) + f_map / speedup) if speedup > 0 else 1.0
            out.append(
                {
                    "model": row["model"],
                    "scenario": row["scenario"],
                    "scenario_label": row["scenario_label"],
                    "mapped_fraction": f"{f_map:.8f}",
                    "optical_speedup_assumption": f"{float(speedup):.6f}",
                    "e2e_speedup_upper_bound": f"{bound:.6f}",
                    "evidence_tier": row["evidence_tier"],
                    "claim_status": row["claim_status"],
                    "claim_boundary": row["claim_boundary"],
                }
            )
    return out


COMPONENT_GROUPS = {
    "optical": {"Optical source and passive loss budget"},
    "converters": {"DAC and input modulation", "O/E readout"},
    "memory_bus": {"SRAM/eDRAM local buffers", "Electrical bus/data movement"},
    "thermal_calibration": {"MRR programming/hold tuning", "Thermal tuning/tracking", "Amortized calibration"},
    "digital_remainder": {"Digital accumulation/control", "LayerNorm/softmax/nonlinear electronics"},
}


def energy_uncertainty_rows(component_rows: list[dict[str, Any]], config: dict[str, Any]) -> list[dict[str, Any]]:
    grid = config.get("energy_uncertainty", {})
    optical = grid.get("optical", [0.75, 1.0, 1.5])
    converters = grid.get("converters", [0.75, 1.0, 2.0])
    memory_bus = grid.get("memory_bus", [0.5, 1.0, 2.0])
    thermal_calibration = grid.get("thermal_calibration", [0.5, 1.0, 3.0])
    digital_remainder = grid.get("digital_remainder", [0.75, 1.0, 1.5])
    by_model: dict[str, list[dict[str, Any]]] = {}
    for row in component_rows:
        by_model.setdefault(row["model_variant"], []).append(row)
    out: list[dict[str, Any]] = []
    order = {"MobileViT-XXS": 0, "MobileViT-XS": 1, "MobileViT-S": 2}
    for model, rows in sorted(by_model.items(), key=lambda item: order.get(item[0], 99)):
        nominal = sum(_f(row, "energy_mj") for row in rows) or 1.0
        scenario_id = 0
        for m_opt in optical:
            for m_conv in converters:
                for m_mem in memory_bus:
                    for m_therm in thermal_calibration:
                        for m_dig in digital_remainder:
                            multipliers = {
                                "optical": float(m_opt),
                                "converters": float(m_conv),
                                "memory_bus": float(m_mem),
                                "thermal_calibration": float(m_therm),
                                "digital_remainder": float(m_dig),
                            }
                            total = 0.0
                            for row in rows:
                                component = row["component_group"]
                                multiplier = 1.0
                                for family, names in COMPONENT_GROUPS.items():
                                    if component in names:
                                        multiplier = multipliers[family]
                                        break
                                total += _f(row, "energy_mj") * multiplier
                            out.append(
                                {
                                    "scenario_id": scenario_id,
                                    "model": model,
                                    "optical_multiplier": f"{multipliers['optical']:.4f}",
                                    "converter_multiplier": f"{multipliers['converters']:.4f}",
                                    "memory_bus_multiplier": f"{multipliers['memory_bus']:.4f}",
                                    "thermal_calibration_multiplier": f"{multipliers['thermal_calibration']:.4f}",
                                    "digital_remainder_multiplier": f"{multipliers['digital_remainder']:.4f}",
                                    "nominal_energy_mj": f"{nominal:.6f}",
                                    "total_energy_mj": f"{total:.6f}",
                                    "delta_vs_nominal_percent": f"{100.0 * (total - nominal) / nominal:.4f}",
                                    "evidence_label": "modelled component uncertainty sensitivity; not calibrated silicon energy",
                                }
                            )
                            scenario_id += 1
    return out


def energy_uncertainty_summary_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_model: dict[str, list[float]] = {}
    nominal: dict[str, float] = {}
    for row in rows:
        by_model.setdefault(row["model"], []).append(float(row["total_energy_mj"]))
        nominal[row["model"]] = float(row["nominal_energy_mj"])
    out: list[dict[str, Any]] = []
    order = {"MobileViT-XXS": 0, "MobileViT-XS": 1, "MobileViT-S": 2}
    for model, values in sorted(by_model.items(), key=lambda item: order.get(item[0], 99)):
        values = sorted(values)
        n = len(values)
        p05 = values[int(0.05 * (n - 1))]
        p50 = values[int(0.50 * (n - 1))]
        p95 = values[int(0.95 * (n - 1))]
        for case, value in [("p05", p05), ("nominal", nominal[model]), ("p50", p50), ("p95", p95)]:
            out.append(
                {
                    "model": model,
                    "case": case,
                    "energy_mj": f"{value:.6f}",
                    "evidence_label": "modelled component uncertainty sensitivity summary",
                }
            )
    return out


OPERATOR_DOMAIN_SUMMARY_FIELDS = [
    "model",
    "backend",
    "trace_source",
    "total_rows",
    "total_macs",
    "pdpu_candidate_macs",
    "electronic_remainder_macs",
    "pdpu_candidate_mac_share_percent",
    "electronic_remainder_mac_share_percent",
    "total_input_mib",
    "total_output_mib",
    "total_weight_mib",
    "nonlinear_ops",
    "evidence_label",
]


SPEEDUP_BOUND_FIELDS = [
    "model",
    "electronic_fraction",
    "pdpu_candidate_fraction",
    "optical_speedup_assumption",
    "e2e_speedup_upper_bound",
    "evidence_label",
]


OPERATOR_MAPPING_SCENARIO_FIELDS = [
    "model",
    "scenario",
    "scenario_label",
    "total_macs",
    "mapped_macs",
    "electronic_remainder_macs",
    "mapped_mac_share_percent",
    "electronic_remainder_share_percent",
    "evidence_tier",
    "claim_status",
    "claim_boundary",
]


SCENARIO_SPEEDUP_BOUND_FIELDS = [
    "model",
    "scenario",
    "scenario_label",
    "mapped_fraction",
    "optical_speedup_assumption",
    "e2e_speedup_upper_bound",
    "evidence_tier",
    "claim_status",
    "claim_boundary",
]


ENERGY_UNCERTAINTY_FIELDS = [
    "scenario_id",
    "model",
    "optical_multiplier",
    "converter_multiplier",
    "memory_bus_multiplier",
    "thermal_calibration_multiplier",
    "digital_remainder_multiplier",
    "nominal_energy_mj",
    "total_energy_mj",
    "delta_vs_nominal_percent",
    "evidence_label",
]


ENERGY_UNCERTAINTY_SUMMARY_FIELDS = ["model", "case", "energy_mj", "evidence_label"]
