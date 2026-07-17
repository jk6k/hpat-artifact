UV ?= uv
CAFFEINATE ?= caffeinate -dimsu
DEVICE ?= mps
SMOKE_RUN_DIR ?= runs/smoke
PREPARED_DIR ?= runs/prepared/paper_v1
RUN_DIR ?= runs/paper_v1
REFERENCE_DIR ?= artifacts/reference/v1.0.0
RELEASE_ROOT ?= .
RELEASE_AUDIT ?= artifacts/release_audit.json
RELEASE_ALLOWLIST ?= experiments/config/release_spec_v1.json

.PHONY: setup smoke reproduce verify freeze release-audit

setup:
	$(UV) sync --locked --extra ml --extra dev

smoke:
	$(UV) run hpat-repro run --profile smoke --device cpu --output-dir $(SMOKE_RUN_DIR)
	$(UV) run hpat-repro verify --run-dir $(SMOKE_RUN_DIR)

reproduce:
	$(UV) run hpat-repro prepare-data --profile paper --output-dir $(PREPARED_DIR)
	HPAT_CAFFEINATE_USED=1 $(CAFFEINATE) $(UV) run hpat-repro run --profile paper --device $(DEVICE) --prepared-dir $(PREPARED_DIR) --output-dir $(RUN_DIR)

verify:
	$(UV) run hpat-repro verify --run-dir $(RUN_DIR)

freeze: verify
	$(UV) run hpat-repro freeze --run-dir $(RUN_DIR) --output-dir $(REFERENCE_DIR)

release-audit:
	$(UV) run python experiments/scripts/audit_public_release.py --root $(RELEASE_ROOT) --output $(RELEASE_AUDIT) --max-file-mib 20 --allowlist $(RELEASE_ALLOWLIST)
