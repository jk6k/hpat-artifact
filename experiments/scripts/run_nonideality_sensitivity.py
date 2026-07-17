from __future__ import annotations

import argparse
import json
import math
import pathlib
import random
import statistics
from typing import Any

from _common import REPO_ROOT, base_manifest, ensure_dir, load_json, relative, sha256_file, write_csv, write_json


def dot(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


def roll_one(x: list[float]) -> list[float]:
    if not x:
        return x
    return [x[-1]] + x[:-1]


def quantize_unit(x: float, bits: int) -> float:
    levels = (1 << bits) - 1
    clipped = min(1.0, max(-1.0, x))
    q = round((clipped + 1.0) * levels / 2.0)
    return (2.0 * q / levels) - 1.0


def summarize(values: list[float]) -> dict[str, float]:
    ordered = sorted(values)
    p95 = ordered[int(0.95 * (len(ordered) - 1))]
    return {
        "mean": statistics.fmean(values),
        "median": statistics.median(values),
        "p95": p95,
        "max": max(values),
    }


def run(output_dir: pathlib.Path, config_path: pathlib.Path) -> dict[str, pathlib.Path]:
    ensure_dir(output_dir)
    config = load_json(config_path)
    rng = random.Random(int(config["seed"]))
    cfg = config["nonideality"]
    trials = int(cfg["trials"])
    eps = 1e-9
    rows: list[dict[str, Any]] = []

    for dim in cfg["dimensions"]:
        for effect_name, sweep_key in [
            ("gaussian_output_noise_lsb", "noise_lsb"),
            ("adjacent_channel_crosstalk", "crosstalk_alpha"),
            ("uniform_quantization", "quant_bits"),
        ]:
            for value in cfg[sweep_key]:
                errors: list[float] = []
                for _ in range(trials):
                    x = [rng.uniform(-1.0, 1.0) for _ in range(dim)]
                    w = [rng.uniform(-1.0, 1.0) for _ in range(dim)]
                    y = dot(x, w)
                    if effect_name == "gaussian_output_noise_lsb":
                        scale = max(abs(y), 1.0) / 255.0
                        y_hat = y + rng.gauss(0.0, float(value) * scale)
                    elif effect_name == "adjacent_channel_crosstalk":
                        alpha = float(value)
                        xr = roll_one(x)
                        mixed = [(1.0 - alpha) * a + alpha * b for a, b in zip(x, xr)]
                        y_hat = dot(mixed, w)
                    else:
                        bits = int(value)
                        xq = [quantize_unit(v, bits) for v in x]
                        wq = [quantize_unit(v, bits) for v in w]
                        y_hat = dot(xq, wq)
                    errors.append(abs(y_hat - y) / max(abs(y), eps))
                stats = summarize(errors)
                rows.append(
                    {
                        "effect": effect_name,
                        "dimension": dim,
                        "sweep_value": value,
                        "trials": trials,
                        "mean_relative_error": f"{stats['mean']:.8f}",
                        "median_relative_error": f"{stats['median']:.8f}",
                        "p95_relative_error": f"{stats['p95']:.8f}",
                        "max_relative_error": f"{stats['max']:.8f}",
                        "evidence_label": "smoke / analytical synthetic vector sensitivity",
                    }
                )

    out_csv = output_dir / "nonideality_synthetic_sensitivity.csv"
    manifest_path = output_dir / "nonideality_sensitivity_manifest.json"
    write_csv(
        out_csv,
        rows,
        [
            "effect",
            "dimension",
            "sweep_value",
            "trials",
            "mean_relative_error",
            "median_relative_error",
            "p95_relative_error",
            "max_relative_error",
            "evidence_label",
        ],
    )
    manifest = base_manifest("nonideality_synthetic_sensitivity", "smoke / analytical synthetic vector sensitivity")
    manifest.update(
        {
            "config": relative(config_path),
            "config_sha256": sha256_file(config_path),
            "outputs": [relative(out_csv)],
            "seed": config["seed"],
            "promotion_note": "This is a synthetic vector sanity check, not MobileViT accuracy and not fabricated-device robustness.",
            "caffeinate_used": False,
            "caffeinate_reason": "Not used; this is a short analytical smoke run.",
        }
    )
    write_json(manifest_path, manifest)
    return {"csv": out_csv, "manifest": manifest_path}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--config", default=str(REPO_ROOT / "experiments" / "config" / "hpat_experiment_config.json"))
    args = parser.parse_args()
    outputs = run(pathlib.Path(args.output_dir), pathlib.Path(args.config))
    print(json.dumps({k: relative(v) for k, v in outputs.items()}, indent=2))


if __name__ == "__main__":
    main()
