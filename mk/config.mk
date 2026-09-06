# ──────────────────────────────────────────────
#  Shared configuration
# ──────────────────────────────────────────────

BASE_MODEL       ?= models/mbart-trimmed
DATASET          ?= multiun
PREPARED         ?= data/prepared/multiun
BATCH_SIZE       ?= 16
MAX_SAMPLES_EVAL ?= 1500
GPU              ?= 0,1,2,3

# Auto-detect latest fine-tuned model (most recent models/m2m100_finetuned_* dir)
FINETUNED        ?= $(shell ls -dt models/m2m100_finetuned_20260426_multiun* 2>/dev/null | head -1)
