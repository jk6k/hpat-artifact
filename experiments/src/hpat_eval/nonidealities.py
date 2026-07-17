from __future__ import annotations

import math
import random
import statistics
from typing import Any

from .mobilevit_loader import variants_from_config


def dot(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


def roll_one(x: list[float]) -> list[float]:
    return [x[-1]] + x[:-1] if x else x


def quantize_unit(x: float, bits: int) -> float:
    levels = (1 << bits) - 1
    clipped = min(1.0, max(-1.0, x))
    q = round((clipped + 1.0) * levels / 2.0)
    return (2.0 * q / levels) - 1.0


def summarize(values: list[float]) -> dict[str, float]:
    ordered = sorted(values)
    if not ordered:
        return {key: 0.0 for key in ["mean", "median", "p95", "max"]}
    return {
        "mean": statistics.fmean(ordered),
        "median": statistics.median(ordered),
        "p95": ordered[int(0.95 * (len(ordered) - 1))],
        "max": max(ordered),
    }


def _proxy_score(mean_relative_error: float, severity: float = 1.0) -> float:
    return max(0.0, 100.0 - 100.0 * severity * min(mean_relative_error, 1.0))


def precision_rows(config: dict[str, Any]) -> list[dict[str, Any]]:
    rng = random.Random(int(config.get("seed", 1)))
    trials = int(config.get("nonideality", {}).get("trials", 200))
    rows: list[dict[str, Any]] = []
    for variant in variants_from_config(config):
        dim = int(variant["embedding_dim"])
        baseline_energy = float(config.get("energy_envelope_mj", {}).get(variant["variant"], 1.0))
        for bits in config.get("precision_bit_width_sweep", [4, 6, 8, 10, 12]):
            errors: list[float] = []
            for _ in range(trials):
                x = [rng.uniform(-1.0, 1.0) for _ in range(dim)]
                w = [rng.uniform(-1.0, 1.0) for _ in range(dim)]
                y = dot(x, w)
                xq = [quantize_unit(v, int(bits)) for v in x]
                wq = [quantize_unit(v, int(bits)) for v in w]
                y_hat = dot(xq, wq)
                errors.append(abs(y_hat - y) / max(abs(y), 1e-9))
            stats = summarize(errors)
            converter_energy_multiplier = (float(bits) / 8.0) ** 1.35
            rows.append(
                {
                    "variant": variant["variant"],
                    "embedding_dim": dim,
                    "adc_dac_bits": int(bits),
                    "trials": trials,
                    "mean_relative_error": f"{stats['mean']:.8f}",
                    "p95_relative_error": f"{stats['p95']:.8f}",
                    "proxy_score_percent": f"{_proxy_score(stats['mean'], severity=0.25):.4f}",
                    "converter_energy_multiplier_vs_8bit": f"{converter_energy_multiplier:.6f}",
                    "estimated_energy_mj": f"{baseline_energy * converter_energy_multiplier:.6f}",
                    "metric_kind": "synthetic transfer proxy, not ImageNet top-1",
                    "evidence_label": "analytical/modelled precision sensitivity",
                }
            )
    return rows


def nonideality_rows(config: dict[str, Any]) -> list[dict[str, Any]]:
    rng = random.Random(int(config.get("seed", 1)) + 99)
    cfg = config.get("nonideality", {})
    trials = int(cfg.get("trials", 200))
    rows: list[dict[str, Any]] = []
    sweep_plan = [
        ("gaussian_pd_tia_noise", "noise_lsb", cfg.get("noise_lsb", [0.0, 0.25, 0.5, 1.0])),
        ("wdm_adjacent_crosstalk", "crosstalk_alpha", cfg.get("crosstalk_alpha", [0.0, 0.01, 0.03, 0.05])),
        ("uniform_converter_quantization", "quant_bits", cfg.get("quant_bits", [4, 6, 8, 10])),
        ("insertion_loss", "path_db", cfg.get("insertion_loss_db", [0.0, 1.0, 2.0, 3.0])),
        ("wavelength_detuning", "delta_lambda_pm", cfg.get("detuning_pm", [0.0, 5.0, 10.0, 20.0])),
        ("mrr_variation", "sigma_percent", cfg.get("mrr_variation_percent", [0.0, 1.0, 3.0, 5.0])),
        ("thermal_drift", "delta_c", cfg.get("thermal_drift_c", [0.0, 2.0, 5.0, 10.0])),
    ]
    for variant in variants_from_config(config):
        dim = int(variant["embedding_dim"])
        for effect, variable, values in sweep_plan:
            for value in values:
                errors: list[float] = []
                energy_multiplier = 1.0
                retuning_overhead_percent = 0.0
                for _ in range(trials):
                    x = [rng.uniform(-1.0, 1.0) for _ in range(dim)]
                    w = [rng.uniform(-1.0, 1.0) for _ in range(dim)]
                    y = dot(x, w)
                    if effect == "gaussian_pd_tia_noise":
                        scale = max(abs(y), 1.0) / 255.0
                        y_hat = y + rng.gauss(0.0, float(value) * scale)
                    elif effect == "wdm_adjacent_crosstalk":
                        mixed = [(1.0 - float(value)) * a + float(value) * b for a, b in zip(x, roll_one(x))]
                        y_hat = dot(mixed, w)
                    elif effect == "uniform_converter_quantization":
                        xq = [quantize_unit(v, int(value)) for v in x]
                        wq = [quantize_unit(v, int(value)) for v in w]
                        y_hat = dot(xq, wq)
                    elif effect == "insertion_loss":
                        loss_linear = 10.0 ** (-float(value) / 20.0)
                        y_hat = y * loss_linear
                        energy_multiplier = 10.0 ** (float(value) / 10.0)
                    elif effect == "wavelength_detuning":
                        transfer_error = (float(value) / 40.0) ** 2
                        y_hat = y * (1.0 - min(0.5, transfer_error))
                    elif effect == "mrr_variation":
                        y_hat = y * (1.0 + rng.gauss(0.0, float(value) / 100.0))
                    else:
                        drift = float(value)
                        y_hat = y * (1.0 - min(0.4, drift / 100.0))
                        retuning_overhead_percent = drift * 0.8
                    errors.append(abs(y_hat - y) / max(abs(y), 1e-9))
                stats = summarize(errors)
                label = "modelled selected non-ideality" if effect in {
                    "gaussian_pd_tia_noise",
                    "wdm_adjacent_crosstalk",
                    "uniform_converter_quantization",
                } else "analytical sensitivity / future validation"
                rows.append(
                    {
                        "variant": variant["variant"],
                        "effect": effect,
                        "sweep_variable": variable,
                        "sweep_value": value,
                        "trials": trials,
                        "mean_relative_error": f"{stats['mean']:.8f}",
                        "p95_relative_error": f"{stats['p95']:.8f}",
                        "proxy_score_percent": f"{_proxy_score(stats['mean'], severity=0.30):.4f}",
                        "laser_energy_multiplier": f"{energy_multiplier:.6f}",
                        "retuning_overhead_percent": f"{retuning_overhead_percent:.4f}",
                        "metric_kind": "synthetic/proxy transfer sensitivity, not silicon robustness",
                        "evidence_label": label,
                    }
                )
    return rows


PRECISION_FIELDS = [
    "variant",
    "embedding_dim",
    "adc_dac_bits",
    "trials",
    "mean_relative_error",
    "p95_relative_error",
    "proxy_score_percent",
    "converter_energy_multiplier_vs_8bit",
    "estimated_energy_mj",
    "metric_kind",
    "evidence_label",
]


NONIDEALITY_FIELDS = [
    "variant",
    "effect",
    "sweep_variable",
    "sweep_value",
    "trials",
    "mean_relative_error",
    "p95_relative_error",
    "proxy_score_percent",
    "laser_energy_multiplier",
    "retuning_overhead_percent",
    "metric_kind",
    "evidence_label",
]
