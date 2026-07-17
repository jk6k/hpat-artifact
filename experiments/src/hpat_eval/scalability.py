from __future__ import annotations

from typing import Any

from .mobilevit_loader import primary_token_count, variants_from_config


def scalability_rows(config: dict[str, Any]) -> list[dict[str, Any]]:
    scfg = config.get("scalability", {})
    wavelengths = scfg.get("wavelengths", [8, 16, 32])
    pdpu_banks = scfg.get("pdpu_banks", [1, 2, 4])
    tiles = scfg.get("tiles", [1, 2])
    adc_parallelism = scfg.get("adc_parallelism", [8, 16, 32])
    memory_bandwidth = scfg.get("memory_bandwidth_gbps", [64, 128])
    thermal_multipliers = scfg.get("thermal_calibration_multipliers", [1.0, 1.5])
    rows: list[dict[str, Any]] = []
    for variant in variants_from_config(config):
        d = int(variant["embedding_dim"])
        n = primary_token_count(variant, config)
        base_energy = float(config.get("energy_envelope_mj", {}).get(variant["variant"], 1.0))
        base_ops = 3 * n * d * d + 2 * n * n * d + 2 * n * d * (2 * d)
        traffic_bits = (4 * n * d + 3 * d * d) * int(config.get("qkv", {}).get("default_bit_width", 8))
        for w in wavelengths:
            for bank in pdpu_banks:
                for tile in tiles:
                    for adc in adc_parallelism:
                        for bw in memory_bandwidth:
                            for thermal in thermal_multipliers:
                                optical_parallel = max(int(w) * int(bank) * int(tile), 1)
                                compute_ns = base_ops / (optical_parallel * 250000.0)
                                adc_ns = (4 * n * d) / max(int(adc), 1) * 0.25
                                memory_ns = traffic_bits / (float(bw) * 1e9) * 1e9
                                thermal_ns = 40.0 * float(thermal) * max(1, bank / 2)
                                latency_ns = compute_ns + adc_ns + memory_ns + thermal_ns
                                utilization = min(1.0, base_ops / (optical_parallel * 250000.0 * max(latency_ns, 1e-9)))
                                bottleneck = max(
                                    [
                                        ("optical_compute", compute_ns),
                                        ("adc_dac_parallelism", adc_ns),
                                        ("memory_bandwidth", memory_ns),
                                        ("thermal_calibration", thermal_ns),
                                    ],
                                    key=lambda item: item[1],
                                )[0]
                                energy_multiplier = 1.0 + 0.015 * int(w) + 0.06 * int(bank) + 0.04 * int(tile)
                                energy_multiplier += 0.08 * (float(thermal) - 1.0)
                                rows.append(
                                    {
                                        "variant": variant["variant"],
                                        "n_tokens": n,
                                        "embedding_dim": d,
                                        "wavelengths": int(w),
                                        "pdpu_banks": int(bank),
                                        "tiles": int(tile),
                                        "mrr_array_size_proxy": int(w) * d * int(bank),
                                        "adc_parallelism": int(adc),
                                        "memory_bandwidth_gbps": float(bw),
                                        "thermal_calibration_multiplier": float(thermal),
                                        "latency_estimate_ns": f"{latency_ns:.6f}",
                                        "energy_estimate_mj": f"{base_energy * energy_multiplier:.6f}",
                                        "utilization_proxy": f"{utilization:.6f}",
                                        "bottleneck": bottleneck,
                                        "evidence_label": "modelled scalability sensitivity",
                                    }
                                )
    return rows


SCALABILITY_FIELDS = [
    "variant",
    "n_tokens",
    "embedding_dim",
    "wavelengths",
    "pdpu_banks",
    "tiles",
    "mrr_array_size_proxy",
    "adc_parallelism",
    "memory_bandwidth_gbps",
    "thermal_calibration_multiplier",
    "latency_estimate_ns",
    "energy_estimate_mj",
    "utilization_proxy",
    "bottleneck",
    "evidence_label",
]
