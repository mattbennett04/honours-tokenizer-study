#!/bin/bash
# Runs all 20 domain x tokenizer LM training combinations sequentially.
# Skips any combo whose checkpoint already exists (best.pt), so this is safe to rerun.
set -uo pipefail

cd "$(dirname "$0")"

# Override either list from the environment to run part of the grid, e.g. retraining wordpiece only:
#   TOKENIZERS=wordpiece ./run_all_lm_training.sh
DOMAINS="${DOMAINS:-nl code noisy_nl noisy_code mixed}"
TOKENIZERS="${TOKENIZERS:-byte_level_bpe wordpiece unigram word_level}"

N_LAYER=6
N_HEAD=6
N_EMBD=384
MAX_CHARS=10000000
MAX_EPOCHS=20
BATCH_SIZE=128

total=0
for d in $DOMAINS; do for t in $TOKENIZERS; do total=$((total+1)); done; done

i=0
for d in $DOMAINS; do
  for t in $TOKENIZERS; do
    i=$((i+1))
    ckpt="language_model/checkpoints/$d/$t/best.pt"
    if [ -f "$ckpt" ]; then
      echo "=== [$i/$total] SKIP $d/$t - checkpoint already exists ==="
      continue
    fi
    echo "=== [$i/$total] STARTING $d/$t $(date +%H:%M:%S) ==="
    python3 -m language_model.train_lm \
      --domain "$d" --tokenizer "$t" \
      --n-layer $N_LAYER --n-head $N_HEAD --n-embd $N_EMBD \
      --early-stop --max-epochs $MAX_EPOCHS --max-chars $MAX_CHARS --batch-size $BATCH_SIZE
    status=$?
    if [ $status -eq 0 ]; then
      echo "=== [$i/$total] FINISHED $d/$t $(date +%H:%M:%S) ==="
    else
      echo "=== [$i/$total] FAILED $d/$t (exit $status) $(date +%H:%M:%S) ==="
    fi
  done
done
echo "=== ALL $total COMBOS PROCESSED $(date +%H:%M:%S) ==="
