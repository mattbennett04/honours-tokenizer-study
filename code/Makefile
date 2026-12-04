PYTHON     := python3
VOCAB_SIZE := 8000
NL_RATIO   := 60
# Only the medium files are used downstream; generating all four levels takes hours longer,
# almost all of it in noise_code.py. Override with: make noise NOISE_LEVELS="clean low medium high"
NOISE_LEVELS ?= medium

# Run the full pipeline
all: scrape clean mix noise tokenizers

# List the main targets (the default command of the pipeline Docker image)
help:
	@echo "Data:          scrape clean mix noise check-corpus verify-data"
	@echo "Tokenizers:    tokenizers retrain-wordpiece corpus-reduction"
	@echo "Language model (GPU): train-lm train-lm-all evaluate-lm evaluate-lm-strided cross-domain-lm per-document-lm lm-efficiency"
	@echo "Evaluation:    tokenizer-eval tokenizer-noise-robustness transducer-noise-robustness code-tokenization-eval robustness-delta robustness-delta-lm lm-significance"
	@echo "Automata:      test-transducer transducer-eval transducer-scaling transducer-lm-tokens"
	@echo "Analysis:      data_eda tokenizer_eda plots"
	@echo "Environment:   check-gpu"
	@echo "GUI (Docker):  gui gui-down"

# Check that torch can see a GPU before spending pod time; train_lm.py falls back to the CPU silently
check-gpu:
	$(PYTHON) -c "import torch; ok = torch.cuda.is_available(); print('torch', torch.__version__, '| CUDA available:', ok, '|', torch.cuda.get_device_name(0) if ok else 'no GPU')"

#################### Scrapers ####################

# HuggingFace dataset scrapers - these built the corpus used for all results.
# The older live crawlers (scrapers/scrape_text.py, scrape_code.py) are kept but not used.
scrape-nl:
	$(PYTHON) scrapers/scrape_wikipedia_dataset.py

scrape-code:
	$(PYTHON) scrapers/scrape_code_dataset.py

scrape: scrape-nl scrape-code

#################### Cleaning ####################

clean-nl:
	$(PYTHON) cleaning/clean_text.py

clean-code:
	$(PYTHON) cleaning/clean_code.py

clean: clean-nl clean-code

#################### Augmentation ####################

mix:
	$(PYTHON) augmentation/mix_corpus.py --nl-ratio $(NL_RATIO)

noise-nl:
	$(PYTHON) augmentation/noise_nl.py --levels $(NOISE_LEVELS)

noise-code:
	$(PYTHON) augmentation/noise_code.py --levels $(NOISE_LEVELS)

noise: noise-nl noise-code

#################### Tokenizers ####################

tokenizers:
	$(PYTHON) -m tokenization.train_tokenizers --vocab-size $(VOCAB_SIZE)

# Retrain only the wordpiece tokenizers, with the same --max-chars caps as the original runs
# (the limit_alphabet fix changes wordpiece, so its 5 LMs must be retrained afterwards)
retrain-wordpiece:
	$(PYTHON) -m tokenization.train_tokenizers --vocab-size $(VOCAB_SIZE) --force --tokenizer wordpiece \
		--domain nl code --max-chars 250000000
	$(PYTHON) -m tokenization.train_tokenizers --vocab-size $(VOCAB_SIZE) --force --tokenizer wordpiece \
		--domain noisy_nl noisy_code mixed --max-chars 120000000

#################### Transducer ####################

# Correctness checks on small inputs - run before transducer-eval
test-transducer:
	$(PYTHON) scripts/test_transducer.py

# Transducer vs byte-level BPE: token DFA size and build time, agreement and encoding speed
TRANSDUCER_ARGS ?=
transducer-eval:
	$(PYTHON) -m automata.transducer_eval $(TRANSDUCER_ARGS)

# How transducer size, build time, memory and encoding time grow with merges, chunk length and input size
#   the merge-by-merge DFA part runs the whole merge list (it stops at 30 minutes or 8 GB per domain)
#   and records both the states it made and the ones still reachable from the start
transducer-scaling:
	$(PYTHON) -m automata.transducer_scaling $(TRANSDUCER_ARGS)


#################### Language Model ####################

# Train one (domain, tokenizer) pair:
#   make train-lm DOMAIN=nl TOKENIZER=bpe
DOMAIN     ?= nl
TOKENIZER  ?= bpe
train-lm:
	$(PYTHON) -m language_model.train_lm --domain $(DOMAIN) --tokenizer $(TOKENIZER)

# Train every domain × tokenizer combination sequentially
train-lm-all:
	for domain in nl code noisy_nl noisy_code mixed; do \
		for tok in bpe byte_level_bpe wordpiece unigram word_level; do \
			$(PYTHON) -m language_model.train_lm --domain $$domain --tokenizer $$tok; \
		done; \
	done

# Evaluate all trained checkpoints and print comparison table
# (same cap/batch size as training)
evaluate-lm:
	$(PYTHON) -m language_model.evaluate_lm --max-chars 10000000 --batch-size 128 \
		--tokenizer byte_level_bpe wordpiece unigram word_level

# Per-document LM scores for the paired tests (same cap and batch size as evaluate-lm). Writes
# language_model/per_document/<domain>/<tokenizer>.json for the grid and the two ablation tokenizers;
# results.json is left alone.
per-document-lm:
	$(PYTHON) -m language_model.evaluate_lm --per-document --max-chars 10000000 --batch-size 128 \
		--tokenizer byte_level_bpe wordpiece unigram word_level
	$(PYTHON) -m language_model.evaluate_lm --per-document --max-chars 10000000 --batch-size 128 \
		--domain nl code --tokenizer bpe_bert wordpiece_bytelevel

# Paired bootstrap and Wilcoxon tests over documents from the per-document scores (CPU only)
lm-significance:
	$(PYTHON) -m language_model.lm_significance

# Same evaluation, but each test token is scored once with up to 256 tokens of context (windows every
# 128 tokens) instead of at every position of every overlapping window. Writes language_model/strided/
STRIDE ?= 128
evaluate-lm-strided:
	$(PYTHON) -m language_model.evaluate_lm --max-chars 10000000 --batch-size 128 --stride $(STRIDE) \
		--tokenizer byte_level_bpe wordpiece unigram word_level --output-dir language_model/strided
	$(PYTHON) -m language_model.compare_eval_windows

# NL models scored on code and code models on NL (same cap as evaluate-lm), for RQ3
cross-domain-lm:
	$(PYTHON) -m language_model.cross_domain_lm --max-chars 10000000 --batch-size 128

# Strided versions of the two above, compared with the strided in-domain results (run evaluate-lm-strided first).
# The second scores the clean-trained models on the noisy test files, the usual way to measure noise robustness
cross-domain-lm-strided:
	$(PYTHON) -m language_model.cross_domain_lm --max-chars 10000000 --batch-size 128 --stride $(STRIDE) \
		--in-domain-results language_model/strided/results.json
noise-clean-models:
	$(PYTHON) -m language_model.cross_domain_lm --max-chars 10000000 --batch-size 128 --stride $(STRIDE) \
		--pairs nl:noisy_nl code:noisy_code --in-domain-results language_model/strided/results.json \
		--output-name noise_clean_models

# The byte-level BPE models scored on text tokenized by the transducer built from the same merges
transducer-lm-eval:
	$(PYTHON) -m language_model.transducer_lm_eval --max-chars 10000000 --batch-size 128 --stride $(STRIDE)

# CPU check that the transducer gives the same token ids as BPE on the text the models are scored on
transducer-lm-tokens:
	$(PYTHON) -m language_model.transducer_lm_eval --tokens-only --max-chars 10000000

# Lossless punctuation-splitting BPE (bpe_punct): train its NL and code models with the grid's settings, then
# score them like the other ablation models (results in language_model/ablation_punct/, per-document scores
# for lm-significance). The tokenizers themselves come from ablation_pretokenisation.py
ablation-punct-lm:
	for d in nl code; do \
		$(PYTHON) -m language_model.train_lm --domain $$d --tokenizer bpe_punct --n-layer 6 --n-head 6 --n-embd 384 \
			--early-stop --max-epochs 20 --max-chars 10000000 --batch-size 128; \
	done
	$(PYTHON) -m language_model.evaluate_lm --max-chars 10000000 --batch-size 128 --domain nl code \
		--tokenizer bpe_punct --output-dir language_model/ablation_punct
	$(PYTHON) -m language_model.evaluate_lm --per-document --max-chars 10000000 --batch-size 128 \
		--domain nl code --tokenizer bpe_punct

# LM inference/training throughput + GPU memory per checkpoint (run on an idle GPU)
lm-efficiency:
	$(PYTHON) -m language_model.lm_efficiency

# Clean -> noisy degradation of the LM metrics in language_model/results.json
robustness-delta-lm:
	$(PYTHON) -m evaluation.robustness_delta --source lm

# All LM and evaluation figures -> plots/lm/ and plots/tokenizer_eval/
plots:
	$(PYTHON) -m language_model.plot_results

#################### Tokenizer evaluation ####################

tokenizer-eval:
	$(PYTHON) -m evaluation.tokenizer_eval

tokenizer-noise-robustness:
	$(PYTHON) -m evaluation.tokenizer_noise_robustness

# The transducer's segmentation change under noise next to the byte-level BPE it is built from (RQ4),
# kept in its own file so the four-tokenizer results are not overwritten
transducer-noise-robustness:
	$(PYTHON) -m evaluation.tokenizer_noise_robustness --tokenizer byte_level_bpe transducer \
		--output-name transducer_noise_robustness

code-tokenization-eval:
	$(PYTHON) -m evaluation.code_tokenization_eval

#################### Analysis ####################

data_eda:
	$(PYTHON) -m analysis.data_eda

tokenizer_eda:
	$(PYTHON) -m analysis.tokenizer_eda

robustness-delta:
	$(PYTHON) -m evaluation.robustness_delta

corpus-reduction:
	$(PYTHON) -m tokenization.corpus_reduction_experiment

#################### Training data snapshot ####################
# The corpus is too big for git, so it is frozen with checksums (small, committed) and a
# tar archive copied off the machine separately - see DATA.md.

BASE_DATA = corpus/nl_train.txt corpus/nl_val.txt corpus/nl_test.txt \
            corpus/code_train.txt corpus/code_val.txt corpus/code_test.txt \
            data/clean/code/code_clean.jsonl

# The corpus files the pipeline actually reads: the base splits, the medium-noise splits and the
# 60/40 mix. The other noise levels are generated but unused, so they are left out of the manifest.
USED_DATA = $(BASE_DATA) \
            corpus/nl_train_medium.txt corpus/nl_val_medium.txt corpus/nl_test_medium.txt \
            corpus/code_train_medium.txt corpus/code_val_medium.txt corpus/code_test_medium.txt \
            corpus/mixed_60_40_train.txt corpus/mixed_60_40_val.txt corpus/mixed_60_40_test.txt

# Checksums of every corpus file plus the cleaned code JSONL -> data_manifest.sha256 (commit this)
data-manifest:
	sha256sum $(USED_DATA) > data_manifest.sha256

# Check corpus/ is the copy the committed results were computed on (works before a manifest exists)
check-corpus:
	$(PYTHON) scripts/check_corpus_fingerprint.py

# Check the local data against data_manifest.sha256
verify-data:
	sha256sum -c data_manifest.sha256

# The files everything else is derived from -> training_data.tar.gz
data-archive:
	tar czf training_data.tar.gz $(BASE_DATA)

#################### GUI ####################

# build and start the gui containers in the background
gui:
	docker compose up --build -d
	@echo "GUI running at http://localhost:8080/?load=report"

# stop the gui containers, trained models stay on disk
gui-down:
	docker compose down

#################### Clean up generated files ####################

clean-corpus:
	rm -rf corpus/

clean-models:
	rm -rf trained_tokenizers/

clean-all: clean-corpus clean-models

.PHONY: all help check-gpu scrape scrape-nl scrape-code clean clean-nl clean-code \
        mix noise noise-nl noise-code tokenizers retrain-wordpiece test-transducer transducer-eval transducer-scaling \
        train-lm train-lm-all evaluate-lm per-document-lm lm-significance plots lm-efficiency robustness-delta-lm \
        evaluate-lm-strided cross-domain-lm cross-domain-lm-strided noise-clean-models transducer-lm-eval transducer-lm-tokens \
        ablation-punct-lm transducer-noise-robustness \
        tokenizer-eval tokenizer-noise-robustness code-tokenization-eval \
        data_eda tokenizer_eda robustness-delta corpus-reduction \
        check-corpus data-manifest verify-data data-archive \
        clean-corpus clean-models clean-all gui gui-down
