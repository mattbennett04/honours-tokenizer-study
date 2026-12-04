# Tokenizer rebuild & wordpiece id recovery

Use these if `trained_tokenizers/` is ever lost. It is gitignored, and the LM checkpoints only
work with the exact tokenizers they were trained with. All three scripts need the GPU,
the checkpoints, and a rebuilt `corpus/`. They never modify the checkpoints.

## 1. Rebuild corpus + tokenizers (CPU)

```bash
python3 scrapers/scrape_wikipedia_dataset.py
python3 scrapers/scrape_code_dataset.py
make clean && make mix && make noise
# nl + code were originally trained at 250M chars, the rest at 120M (OOM history):
python3 -m tokenization.train_tokenizers --vocab-size 8000 --max-chars 250000000   # with only nl/code train files visible
python3 -m tokenization.train_tokenizers --vocab-size 8000 --max-chars 120000000   # with only noisy_nl/noisy_code/mixed visible
```
`tokenization/train_tokenizers.py` has no domain filter, so point `--corpus-dir` at a folder that holds
symlinks to just the right train files. Plain `bpe` isn't used by any checkpoint.

## 2. Verify against the checkpoints

```bash
python3 scripts/wordpiece_recovery/verify_tokenizers.py
```
`byte_level_bpe`, `unigram` and `word_level` should all be `OK`, because they retrain
deterministically. `wordpiece` will show `LOSS MISMATCH` with a matching vocab size: HF's
WordPiece trainer orders the `##x` continuation tokens non-deterministically, so their ids are
permuted.

## 3. Recover wordpiece ids

```bash
python3 scripts/wordpiece_recovery/recover_wordpiece_ids.py nl noisy_nl
python3 scripts/wordpiece_recovery/recover_wordpiece_ids.py mixed && \
  python3 scripts/wordpiece_recovery/recover_wordpiece_ids.py mixed --fit-tokens 0
python3 scripts/wordpiece_recovery/recover_wordpiece_ids.py code --emb-init && \
  python3 scripts/wordpiece_recovery/recover_wordpiece_ids.py code --fit-tokens 0
python3 scripts/wordpiece_recovery/recover_wordpiece_ids.py noisy_code --emb-init --fit-tokens 0
python3 scripts/wordpiece_recovery/digit_swap_search.py noisy_code \
  trained_tokenizers/noisy_code/wordpiece.json trained_tokenizers/noisy_code/wordpiece.json
```
`recover_wordpiece_ids.py` only saves a result whose val loss is within 0.5% of the checkpoint's
saved `val_loss`, and it backs up the file it overwrites (`--backup-dir`). The fit is a local
search, so if a domain stays stuck, try `--emb-init` and/or `--fit-tokens 0`, then the digit
swap search.

## 4. Confirm on the test set

```bash
make evaluate-lm
```
Compare with `language_model/results.json` in git. On 2026-09-14 every cross-entropy matched the
original run to 4-5 decimal places.
