from __future__ import annotations

import argparse
import json
import subprocess

from _common import base_manifest, ensure_dir, import_status, relative, write_json


def collect(output_dir):
    ensure_dir(output_dir)
    packages = import_status(["torch", "torchvision", "timm", "numpy", "pandas", "matplotlib", "PIL"])
    torch_mps = {
        "available": False,
        "is_built": False,
        "reason": "torch is not importable in this Python environment",
    }
    if packages["torch"]["available"]:
        try:
            import torch  # type: ignore

            torch_mps = {
                "available": bool(torch.backends.mps.is_available()),
                "is_built": bool(torch.backends.mps.is_built()),
                "reason": "",
            }
        except Exception as exc:  # pragma: no cover - diagnostic only
            torch_mps = {"available": False, "is_built": False, "reason": str(exc)}

    sw_vers = None
    try:
        proc = subprocess.run(["sw_vers"], check=False, text=True, capture_output=True)
        sw_vers = proc.stdout.strip()
    except Exception as exc:  # pragma: no cover
        sw_vers = f"sw_vers unavailable: {exc}"

    manifest = base_manifest("environment_manifest", "smoke / reproducibility")
    manifest.update(
        {
            "packages": packages,
            "torch_mps": torch_mps,
            "macos_sw_vers": sw_vers,
            "caffeinate_used": False,
            "caffeinate_reason": "Not used; environment collection is a short smoke command.",
        }
    )
    out = output_dir / "environment_manifest.json"
    write_json(out, manifest)
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()
    out = collect(__import__("pathlib").Path(args.output_dir))
    print(json.dumps({"wrote": relative(out)}, indent=2))


if __name__ == "__main__":
    main()
