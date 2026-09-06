# ──────────────────────────────────────────────
#  Core pipeline: trim → prepare → train → eval
# ──────────────────────────────────────────────

# ── Pipeline-specific config ───────────────────
ORIGIN_MODEL ?= facebook/m2m100_418M
EVAL_DATASET ?= openlanguagedata/flores_plus
MAX_SAMPLES  ?= 150_000
EPOCHS       ?= 5
GRAD_ACCUM   ?= 8
LR           ?= 2e-5
TRIM_SAMPLES ?= 1_000_000
# ────────────────────────────────────────────────

.PHONY: trim prepare train eval eval-base eval-ood compare full smoke clean check

trim:
	python trim_tokenizer.py \
		--model $(ORIGIN_MODEL) \
		--output $(BASE_MODEL) \
		--sample_size $(TRIM_SAMPLES) \
		--dataset $(DATASET) 2>&1 | tee trim.log

## Prepare dataset
prepare:
	python prepare_dataset.py \
		--dataset $(DATASET) \
		--max_samples $(MAX_SAMPLES) \
		--out_dir $(PREPARED) 2>&1 | tee preparation.log

## Fine-tune
train:
	TORCH_DISTRIBUTED_DEBUG=DETAIL \
	PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
	accelerate launch --config_file cluster_config.yaml \
		train_finetune.py \
		--base_model $(BASE_MODEL) \
		--prepared_data $(PREPARED)/train \
		--epochs $(EPOCHS) \
		--batch_size $(BATCH_SIZE) \
		--grad_accum_steps $(GRAD_ACCUM) \
		--lr $(LR) 2>&1 | tee fine_tuning.log

## Evaluate latest fine-tuned model (no CI)
eval:
	@echo "🔍 Evaluating: $(FINETUNED)  [GPU=$(GPU)]"
	CUDA_VISIBLE_DEVICES=$(GPU) python test.py \
		--model_path $(FINETUNED) \
		--dataset $(PREPARED)/test \
		--max_samples $(MAX_SAMPLES_EVAL) \
		--batch_size $(BATCH_SIZE) \
		--no_ci \
		--no_comet 2>&1 | tee test.log

## Evaluate base trimmed model (no CI)
eval-base:
	@echo "🔍 Evaluating base: $(BASE_MODEL)  [GPU=$(GPU)]"
	CUDA_VISIBLE_DEVICES=$(GPU) python test.py \
		--model_path $(BASE_MODEL) \
		--max_samples $(MAX_SAMPLES_EVAL) \
		--dataset $(PREPARED)/test \
		--batch_size $(BATCH_SIZE) \
		--no_ci \
		--no_comet 2>&1 | tee test_base.log

## Evaluate on out-of-domain FLORES-200 devtest
eval-ood:
	@echo "🔍 Evaluating OOD: $(FINETUNED) on $(EVAL_DATASET)  [GPU=$(GPU)]"
	CUDA_VISIBLE_DEVICES=$(GPU) python test.py \
		--model_path $(FINETUNED) \
		--dataset $(EVAL_DATASET) \
		--max_samples $(MAX_SAMPLES_EVAL) \
		--batch_size $(BATCH_SIZE) \
		--no_ci \
		--no_comet 2>&1 | tee test_ood.log

## Run both and compare
compare: eval-base eval

## Prepare → Train → Eval fine-tuned in one shot
full: prepare train eval

check:
	@echo "🔍 Check model health: $(FINETUNED)"
	python check-save.py \
    --model_path $(FINETUNED) \
    --ref_model_path $(BASE_MODEL) 2>&1 | tee check_save.log

## Quick smoke test
smoke:
	$(MAKE) prepare MAX_SAMPLES=100
	$(MAKE) train EPOCHS=1
	$(MAKE) eval

clean:
	rm -rf $(PREPARED)
	rm -f fine_tuning.log
