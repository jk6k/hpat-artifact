# Reproducibility guide

## Scope

This guide reproduces the canonical HPAT mapping, modelled energy, and
fixed-slice non-ideality experiments. The run of record is a local PyTorch MPS
run on Apple Silicon. CPU and CUDA runs may be useful comparisons, but cannot
replace the MPS reference.

The repository contains no manuscript, submission PDF, or publication artwork.
The internal identifiers `paper` and `paper_v1` are retained only to remain
compatible with the frozen experiment manifests.

The artifact does not establish silicon timing/energy, calibrated layout or
device energy, mobile deployment, production speedup, or full-ImageNet
robustness.

## 1. Prerequisites

- macOS on Apple Silicon for the canonical run;
- Python `3.12.13`;
- uv `0.9.18`;
- PyTorch with MPS built and available;
- network access for the pinned Imagenette archive and timm weights;
- sufficient local storage for downloaded inputs and outputs.

```bash
uv sync --locked --extra ml --extra dev
uv run python -c "import torch; assert torch.backends.mps.is_built(); assert torch.backends.mps.is_available(); print(torch.__version__)"
```

Do not set `PYTORCH_ENABLE_MPS_FALLBACK=1`. Unsupported operations must fail
visibly; mixed MPS/CPU execution is not canonical evidence.

## 2. CPU smoke validation

The smoke profile uses generated metadata-free fixtures and does not download
datasets or weights:

```bash
uv run hpat-repro run --profile smoke --device cpu --output-dir runs/smoke
uv run hpat-repro verify --run-dir runs/smoke
```

This validates installation, output isolation, manifest serialization, and the
verification path. It does not reproduce the canonical numerical results.

## 3. Prepare the fixed data slice

```bash
uv run hpat-repro prepare-data --profile paper
```

The default output is `runs/prepared/paper_v1/`. The command verifies the
pinned archive hash and selects 1,024 samples without replacement using seed
`20260706`. Each of ten lexically sorted synsets receives 102 samples; the
first four receive one extra sample. The ledger contains relative paths,
labels, and per-file SHA-256 values.

Use `--dataset-root` or `--output-dir` for isolated existing inputs. Never
place dataset images, archives, or pretrained weights in a release commit.

## 4. Run the canonical experiment

```bash
HPAT_CAFFEINATE_USED=1 caffeinate -dimsu \
  uv run hpat-repro run \
  --profile paper \
  --device mps \
  --prepared-dir runs/prepared/paper_v1 \
  --output-dir runs/paper_v1
```

Warmup is separate from measured iterations, and MPS is synchronized before
timing. The manifest records the commit, input hashes, backend, device, OS,
Python and package versions, seeds, dtype, synchronization policy, and fallback
status.

The five experiment seeds are `20260706` through `20260710`. The profile
covers reasonable-high mapping, energy accounting, and four non-ideality
effects. Trace collection and module-output diagnostics use fp32; the energy
ledger uses documented 8-bit nominal unit-cost proxies.

## 5. Verify

```bash
uv run hpat-repro verify --run-dir runs/paper_v1
```

Verification checks:

- configuration and input hashes;
- the 1,024-row, ten-class sample ledger;
- all five seeds and the expected output inventory;
- explicit MPS selection with no fallback;
- LF-normalized deterministic manifests;
- the declared evidence tier and bounded claim language.

Do not edit outputs manually to satisfy verification.

## 6. Promote reference tables

```bash
uv run hpat-repro promote --run-dir runs/paper_v1
```

Promotion is the explicit operation that updates only the allowlisted canonical
tables and sample ledger in `tables/`. It does not create manuscript files or
publication figures. Ordinary run and verify commands never update repository
reference assets.

## 7. Freeze the experiment release

```bash
uv run hpat-repro freeze \
  --run-dir runs/paper_v1 \
  --output-dir artifacts/reference/v1.0.0
```

The generated reference contains canonical experiment tables, the locked
configuration, the canonical run manifest, schema and claim audits, anonymity
audit, commit binding, and `SHA256SUMS`. It also creates a deterministic
sanitized `release_assets/hpat-artifact-v1.0.0.tar.gz`.

Dataset images, weights, logits, top-k margin dumps, device traces, host logs,
PDF, TeX, and publication artwork remain outside both the repository and
Release.

## 8. Public package audit

```bash
make release-audit
```

The audit enforces the 20 MiB Git file limit, allowlist, required files,
relative paths, identity scanning, and explicit exclusion of paper/manuscript
directories plus PDF and TeX files.

Before tagging:

```bash
git status --short
git archive --format=tar HEAD | tar -tf -
```

The public history must contain one anonymous root commit. Inspect the archive
to ensure it contains no datasets, weights, traces, review packets, third-party
payloads, or publication material.

## Determinism and comparison runs

On the same locked MPS environment, the canonical scientific-output digest and
listed per-file hashes must match. The digest excludes the declared
fine-grained top-k margin diagnostic but covers categorical prediction changes
and the canonical tables.

Hardware, OS, backend, or package changes can alter floating-point results.
Such runs must use a separate output directory and cannot overwrite the
`v1.0.0` reference.
