# honours-tokenizer-study

Honours project comparing four tokenizer algorithms (Byte-Level BPE, WordPiece, Unigram and Word-Level) on natural language, code, noisy text and a mixed NL/code domain. Each tokenizer is judged by intrinsic metrics, by small GPT-style language models trained from scratch, and by an NL-vs-code classifier.

## Contents

| Path | What it is |
|---|---|
| [`report.pdf`](report.pdf) | The final report |
| [`code/`](code/) | The full pipeline: scraping, cleaning, tokenizer training, evaluation, language models, GUI. See [`code/README.md`](code/README.md) for setup and commands. |
| [`report/`](report/) | LaTeX source for the report, with the bibliography and generated tables |
| [`slides/`](slides/) | Final presentation |

## Not included

- **Corpora and cleaned data** (about 6.5 GB). The scrapers and cleaning scripts in `code/` rebuild them.
- **Language model checkpoints** (24 files, 55 MB each, 1.3 GB in total). The training results and metrics in `code/language_model/` are included, and `code/run_all_lm_training.sh` retrains the models.
- **University LaTeX class files** (`suncsbrief.cls`, `suncsaid.sty`). You need these to compile `report/report.tex`.
