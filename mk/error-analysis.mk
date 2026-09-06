# ──────────────────────────────────────────────
#  Error Analysis
# ──────────────────────────────────────────────
#
#  Typical workflow:
#
#    make error                            # run + analyze latest finetuned model
#    make error-base                       # run + analyze base model
#    make error-compare \                  # head-to-head (auto-picks last 2 segment files)
#         SEGMENTS_A=segments/ft.json \
#         SEGMENTS_B=segments/base.json
#
#  Overrides:
#    ERROR_MODEL   — which model to run inference with  (default: latest finetuned)
#    SEGMENTS_DIR  — where segment JSONs are saved      (default: segments/)
#    SEGMENTS_A    — explicit segment file for analysis (default: most recent in SEGMENTS_DIR)
#    SEGMENTS_B    — second segment file for comparison
#    TOP_N         — number of worst/best segments to show in report (default: 10)
#    GPU           — visible CUDA devices               (default: 0,1,2,3)
# ──────────────────────────────────────────────

# ── Error-analysis-specific config ─────────────
SEGMENTS_DIR ?= segments
ERROR_MODEL  ?= $(FINETUNED)
SEGMENTS_A   ?= $(shell ls -t $(SEGMENTS_DIR)/*.json 2>/dev/null | head -1)
SEGMENTS_B   ?=
TOP_N        ?= 10

.PHONY: error-run error-run-base error-analyze error-compare error error-base

## Run inference on the latest fine-tuned model and save per-segment results
## Usage: make error-run
##        make error-run ERROR_MODEL=models/m2m100_finetuned_20260426_multiun
error-run:
	@echo "🔬 Error analysis — run: $(ERROR_MODEL)  [GPU=$(GPU)]"
	@mkdir -p $(SEGMENTS_DIR)
	CUDA_VISIBLE_DEVICES=$(GPU) python error_analysis.py --run \
		--model   $(ERROR_MODEL) \
		--dataset $(PREPARED)/test \
		--n_samples $(MAX_SAMPLES_EVAL) \
		--output  $(SEGMENTS_DIR)/$(shell basename $(ERROR_MODEL))_$(shell date +%Y%m%d_%H%M%S).json \
		2>&1 | tee error_analysis.log

## Run inference on the base trimmed model and save per-segment results
## Usage: make error-run-base
error-run-base:
	@echo "🔬 Error analysis — run base: $(BASE_MODEL)  [GPU=$(GPU)]"
	@mkdir -p $(SEGMENTS_DIR)
	CUDA_VISIBLE_DEVICES=$(GPU) python error_analysis.py --run \
		--model   $(BASE_MODEL) \
		--dataset $(PREPARED)/test \
		--n_samples $(MAX_SAMPLES_EVAL) \
		--output  $(SEGMENTS_DIR)/$(shell basename $(BASE_MODEL))_$(shell date +%Y%m%d_%H%M%S).json \
		2>&1 | tee error_analysis_base.log

## Analyze the most recent segment file (or an explicit one)
## Usage: make error-analyze
##        make error-analyze SEGMENTS_A=segments/opus-mt_20260515.json TOP_N=20
error-analyze:
	@echo "📋 Error analysis — report: $(SEGMENTS_A)"
	python error_analysis.py --analyze \
		--input $(SEGMENTS_A) \
		--top_n $(TOP_N)

## Compare two segment files head-to-head
## Usage: make error-compare SEGMENTS_A=segments/ft.json SEGMENTS_B=segments/base.json
error-compare:
	@if [ -z "$(SEGMENTS_B)" ]; then \
		echo "❌  SEGMENTS_B is not set. Usage: make error-compare SEGMENTS_A=... SEGMENTS_B=..."; \
		exit 1; \
	fi
	@echo "📊 Error analysis — compare:"
	@echo "   A: $(SEGMENTS_A)"
	@echo "   B: $(SEGMENTS_B)"
	python error_analysis.py --analyze \
		--input   $(SEGMENTS_A) \
		--compare $(SEGMENTS_B) \
		--top_n   $(TOP_N)

## Run inference on latest finetuned model then immediately analyze it
## Usage: make error
##        make error ERROR_MODEL=models/m2m100_finetuned_20260426_multiun
error:
	@echo "🔬 Error analysis — run + analyze: $(ERROR_MODEL)  [GPU=$(GPU)]"
	@mkdir -p $(SEGMENTS_DIR)
	CUDA_VISIBLE_DEVICES=$(GPU) python error_analysis.py --run --analyze \
		--model   $(ERROR_MODEL) \
		--dataset $(PREPARED)/test \
		--n_samples $(MAX_SAMPLES_EVAL) \
		--output  $(SEGMENTS_DIR)/$(shell basename $(ERROR_MODEL))_$(shell date +%Y%m%d_%H%M%S).json \
		--top_n   $(TOP_N) \
		2>&1 | tee error_analysis.log

## Run inference on base model then immediately analyze it
## Usage: make error-base
error-base:
	@echo "🔬 Error analysis — run + analyze base: $(BASE_MODEL)  [GPU=$(GPU)]"
	@mkdir -p $(SEGMENTS_DIR)
	CUDA_VISIBLE_DEVICES=$(GPU) python error_analysis.py --run --analyze \
		--model   $(BASE_MODEL) \
		--dataset $(PREPARED)/test \
		--n_samples $(MAX_SAMPLES_EVAL) \
		--output  $(SEGMENTS_DIR)/$(shell basename $(BASE_MODEL))_$(shell date +%Y%m%d_%H%M%S).json \
		--top_n   $(TOP_N) \
		2>&1 | tee error_analysis_base.log
