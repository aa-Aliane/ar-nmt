# ──────────────────────────────────────────────
#  Bootstrap confidence intervals
# ──────────────────────────────────────────────

# ── CI-specific config ─────────────────────────
N_BOOT ?= 300
# ────────────────────────────────────────────────

.PHONY: ci ci-base

## Bootstrap CI only — best fine-tuned model (uses saved hypotheses.txt / references.txt)
## Usage:
##   make ci                                    # auto-detect latest finetuned
##   make ci FINETUNED=models/m2m100_multiun    # specific model
##   make ci N_BOOT=500                         # more iterations
ci:
	@echo "📊 Bootstrap CI: $(FINETUNED)  [GPU=$(GPU), n_boot=$(N_BOOT)]"
	CUDA_VISIBLE_DEVICES=$(GPU) python compute_ci.py \
		--model $(FINETUNED) \
		--dataset $(DATASET) \
		--n_boot $(N_BOOT) \
		--n_test $(MAX_SAMPLES_EVAL) \
		--batch_size $(BATCH_SIZE) 2>&1 | tee ci.log

## Bootstrap CI only — base trimmed model
ci-base:
	@echo "📊 Bootstrap CI: $(BASE_MODEL)  [GPU=$(GPU), n_boot=$(N_BOOT)]"
	CUDA_VISIBLE_DEVICES=$(GPU) python compute_ci.py \
		--model $(BASE_MODEL) \
		--dataset $(DATASET) \
		--n_boot $(N_BOOT) \
		--n_test $(MAX_SAMPLES_EVAL) \
		--batch_size $(BATCH_SIZE) 2>&1 | tee ci_base.log
