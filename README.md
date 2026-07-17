# HPAT experimental reproducibility artifact

This anonymous repository contains the code, configuration, tests, and
machine-readable reference results needed to reproduce the bounded HPAT
architecture experiments. It intentionally contains no manuscript source,
submission PDF, paper snapshot, bibliography, reviewer material, or
publication artwork.

The results are local architecture/model diagnostics. They are **not**
fabricated-silicon measurements, measured HPAT timing or energy, mobile/edge
deployment results, or full-ImageNet validation.

## Canonical experiment profile

The locked run-of-record configuration is
[`experiments/config/paper_v1.json`](experiments/config/paper_v1.json). The
identifier `paper_v1` is retained only for compatibility with the frozen
experiment manifests; it does not refer to, identify, or include a manuscript.
It fixes:

- MobileViT variants and the reasonable-high mapping boundary;
- component-visible modelled energy assumptions;
- PD/TIA noise, WDM crosstalk, MRR variation, and thermal-drift diagnostics;
- precision, preprocessing, output policy, and five experiment seeds;
- a deterministic 1,024-sample Imagenette-160 slice selected with seed
  `20260706`.

Each of ten classes contributes 102 samples, with one additional sample from
the first four lexically sorted synsets. The generated ledger records relative
paths, labels, and per-file SHA-256 hashes. Dataset images and pretrained model
weights are obtained by the user and are never redistributed.

`experiments/config/hpat_experiment_config.json` is retained only for legacy
smoke and unit-test compatibility. It cannot be promoted as the canonical run.

## Quick start

Install [uv](https://docs.astral.sh/uv/), then create the locked Python 3.12.13
environment:

```bash
uv sync --locked --extra ml --extra dev
```

Run the explicit CPU smoke profile:

```bash
uv run hpat-repro run --profile smoke --device cpu --output-dir runs/smoke
uv run hpat-repro verify --run-dir runs/smoke
```

On an Apple Silicon Mac with PyTorch MPS available, reproduce the canonical
experiment chain:

```bash
uv run hpat-repro prepare-data --profile paper
HPAT_CAFFEINATE_USED=1 caffeinate -dimsu uv run hpat-repro run \
  --profile paper \
  --device mps \
  --output-dir runs/paper_v1
uv run hpat-repro verify --run-dir runs/paper_v1
uv run hpat-repro promote --run-dir runs/paper_v1
uv run hpat-repro freeze \
  --run-dir runs/paper_v1 \
  --output-dir artifacts/reference/v1.0.0
```

The `paper` profile name is likewise a compatibility identifier for this
canonical experiment protocol. It does not download, compile, or emit a paper.
The run never silently falls back to CPU.

Convenience targets are `make setup`, `make smoke`, `make reproduce`,
`make verify`, `make freeze`, and `make release-audit`.

## Repository contents

| Path | Purpose |
| --- | --- |
| `experiments/config/` | Locked experiment and release contracts |
| `experiments/src/hpat_eval/` | Experiment library and `hpat-repro` CLI |
| `experiments/scripts/` | Experiment collection, accounting, validation, and freeze tools |
| `experiments/tests/` | Unit, smoke, determinism, provenance, and anonymity tests |
| `tables/` | Canonical machine-readable experiment reference results |
| `docs/claim_boundary.md` | Evidence scope and prohibited claim upgrades |

The public tree explicitly rejects `paper/`, `paper_src/`, `manuscript/`,
`*.pdf`, and `*.tex`. Local datasets, weights, runs, device logs, caches,
review packets, and generated release trees are also excluded.

## Release and evidence policy

The `v1.0.0` GitHub Release contains a deterministic
`hpat-artifact-v1.0.0.tar.gz` archive of sanitized experiment outputs plus
checksums. It contains no dataset images, model weights, logits, device traces,
host logs, PDF, TeX, or publication figures.

The canonical manifest records configuration/data/weight hashes, backend,
device, OS and package versions, seeds, dtype, synchronization and warmup
policy, output hashes, evidence tier, and claim boundary. The non-ideality
result remains labelled `paper_eligible_with_limitations` and
`local-modelled diagnostic`; that label is an evidence status, not an
included manuscript.

P0-E1, P0-E2, and P0-E4 remain explicitly blocked. The complete MPS collection
is a local release gate; GitHub Actions runs CPU smoke tests and package audits
without claiming cross-platform performance equivalence.

See [`REPRODUCIBILITY.md`](REPRODUCIBILITY.md) for the full protocol.

## Licensing and citation

Software is licensed under Apache-2.0. Original documentation and tabular
experiment data are licensed under CC BY 4.0. Dataset images, model weights,
device logs, and other third-party payloads are not included. See
[`NOTICE`](NOTICE) and [`LICENSES/`](LICENSES/).

During double-blind review, cite the software using the anonymous
[`CITATION.cff`](CITATION.cff) entry.
