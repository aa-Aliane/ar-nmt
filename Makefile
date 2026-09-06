# ──────────────────────────────────────────────
#  NMT Fine-tuning Makefile
#  (organized into mk/*.mk — see that folder for
#   config, pipeline, CI and error-analysis targets)
# ──────────────────────────────────────────────

include mk/config.mk
include mk/pipeline.mk
include mk/ci.mk
include mk/error-analysis.mk

.DEFAULT_GOAL := help

## List available targets
.PHONY: help
help:
	@grep -hE '^[a-zA-Z0-9_-]+:.*?$$' $(MAKEFILE_LIST) | \
		awk -F: '{print $$1}' | sort -u | grep -v '^help$$'
