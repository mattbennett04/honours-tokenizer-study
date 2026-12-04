# Tokenizer Comparison Pipeline

Compares four tokenizers (Byte-Level BPE, WordPiece, Unigram and Word-Level) across five domains: natural language, code, noisy natural language, noisy code and a 60/40 NL/code mix. A tokenizer is trained for each domain, and then each tokenizer is judged three ways:

- **Intrinsic tokenizer metrics**: compression, fertility, vocabulary use, entropy, round-trip fidelity, noise robustness, and alignment with code syntax.
- **A small GPT-style language model** (13.8M parameters) trained from scratch for each domain and tokenizer pair, giving 20 runs.
- **An NL-vs-code classifier** (TF-IDF with logistic regression in numpy) that uses the tokenizers as feature extractors.

Run every command from this directory.

---

## Setup

```bash
pip install -r requirements.txt
```

Install `torch` separately, matched to the machine's CUDA version (see the note at the bottom of `requirements.txt`). `language_model/train_lm.py` silently falls back to the CPU when CUDA is unavailable, so check before training:

```bash
python3 -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

The local `tokenizers/` package wraps HuggingFace's `tokenizers` library and takes its place on the import path. Scripts only import correctly when you run them from this directory as modules, for example `python3 -m evaluation.tokenizer_eval`. The Makefile targets below already do this.

---

## Repository layout

| Folder | Contents |
|---|---|
| `scrapers/`, `cleaning/`, `augmentation/` | Collecting, cleaning, noising and mixing the corpora |
| `tokenization/` | Training the tokenizers, the pre-tokenization ablation and the corpus reduction experiment |
| `tokenizers/` | The tokenizer wrappers, plus the transducer code in `tokenizers/transducer/` |
| `language_model/` | The GPT model, training, evaluation, significance tests and plots, with the checkpoints and result files |
| `evaluation/` | Tokenizer evaluations (intrinsic, noise, code syntax), the clean-vs-noisy comparison and the NL-vs-code classifier |
| `analysis/` | Exploratory data analysis of the corpora and the trained tokenizers |
| `automata/` | Building, evaluating and scaling the automata-based tokenizer |
| `reporting/` | The report's LaTeX tables and the shared figure style |
| `scripts/` | Data checks, the transducer tests and the WordPiece recovery scripts |
| `gui/`, `docker/` | The graphical interface and its containers |
| `docs/` | Notes on getting the exact training data (`DATA.md`) |

`experiment_config.py` at the top level holds the domains, tokenizers and corpus file names that every script imports.

---

## Pipeline

### Running the pipeline in Docker

The pipeline also has its own image (`docker/pipeline.Dockerfile`), so it runs with the same Python version, the pinned packages in `requirements.txt` and torch on any machine. The container runs a Makefile target, and the repository is mounted at `/app`, so the corpus, tokenizers, checkpoints and results are read and written in this directory exactly as in a local run.

```bash
docker compose run --rm pipeline help              # list the targets
docker compose run --rm pipeline tokenizer-eval    # any Makefile target, on the CPU
docker compose run --rm pipeline-gpu check-gpu     # CUDA build of torch; needs an NVIDIA GPU and the NVIDIA Container Toolkit
docker compose run --rm pipeline-gpu evaluate-lm
```

The first `run` builds the image. `pipeline` uses the CPU build of torch, which is enough for the data, tokenizer, classifier, automata and analysis targets. `pipeline-gpu` installs the CUDA 12.8 build for training and evaluating the language models; run `check-gpu` first, because `language_model/train_lm.py` falls back to the CPU without an error. Both services run as your user, so the files they write aren't owned by root, and neither starts with `docker compose up`.

### 1. Data

```bash
python3 scrapers/scrape_wikipedia_dataset.py   # ~1 GB of Wikipedia text
python3 scrapers/scrape_code_dataset.py        # ~1 GB of source code
make clean                                     # cleaning/  -> data/clean/
make mix                                       # 60/40 NL/code mix -> corpus/
make noise                                     # medium character noise -> corpus/
```

The results in this repository were produced from one specific copy of this data. To get exactly that copy (it's too big for git), see [docs/DATA.md](docs/DATA.md).

Corpus files are named `{nl,code}_{train,val,test}[_clean|_low|_medium|_high].txt` and `mixed_60_40_{train,val,test}.txt`, and documents are separated by `<|endofdoc|>`. The noisy domains use the `_medium` files, which is why `make noise` only generates that level - the other three take hours longer and nothing reads them. Use `make noise NOISE_LEVELS="clean low medium high"` for all four.

### 2. Tokenizers

```bash
python3 -m tokenization.train_tokenizers --vocab-size 8000
```

This writes to `trained_tokenizers/<domain>/`. The final tokenizers were trained with `--max-chars 250000000` for `nl` and `code`, and with `--max-chars 120000000` for `noisy_nl`, `noisy_code` and `mixed`. See `scripts/wordpiece_recovery/README.md` before rebuilding them, because the LM checkpoints depend on the exact token ids.

### 3. Language models

Train one domain and tokenizer pair:

```bash
make train-lm DOMAIN=nl TOKENIZER=unigram
```

Train the full 5 x 4 grid with the final settings (6 layers, 6 heads, 384-dim embeddings, early stopping, first 10M characters). Pairs that already have a checkpoint are skipped:

```bash
./run_all_lm_training.sh
```

Checkpoints are saved to `language_model/checkpoints/<domain>/<tokenizer>/best.pt`.

- Domains: `nl`, `code`, `noisy_nl`, `noisy_code`, `mixed`
- Tokenizers: `byte_level_bpe`, `wordpiece`, `unigram`, `word_level`

### 4. Evaluation

| Command | Output (in `language_model/`) | Needs GPU |
|---|---|---|
| `make evaluate-lm` | `results.json`, `results_table.txt`: cross-entropy, perplexity, bits/char, top-1/top-5 accuracy | yes |
| `make robustness-delta-lm` | `robustness_delta_lm.json`: clean vs noisy LM degradation | no |
| `make per-document-lm` | `per_document/<domain>/<tokenizer>.json`: summed loss of every test document, for the paired tests | yes |
| `make lm-significance` | `lm_significance.json`, `lm_significance_table.txt`: paired bootstrap intervals and Wilcoxon tests for the BPC differences and the clean-vs-noisy degradation | no |
| `make lm-efficiency` | `lm_efficiency.json`, `lm_efficiency_table.txt`: throughput and GPU memory | yes (idle GPU) |
| `make tokenizer-eval` | `tokenizer_eval.json`, `tokenizer_eval_table.txt` | no |
| `make tokenizer-noise-robustness` | `tokenizer_noise_robustness.json`, `tokenizer_noise_robustness_table.txt` | no |
| `make code-tokenization-eval` | `code_tokenization_eval.json`, `code_tokenization_eval_table.txt` | no |
| `make evaluate-lm-strided` | `strided/results.json`, `strided/eval_windows_comparison*`: each test token scored once with up to 256 tokens of context, and whether the ranking changes | yes |
| `make cross-domain-lm-strided` | `cross_domain.json`, `cross_domain_table.txt`: NL models scored on code and code models on NL (run `evaluate-lm-strided` first) | yes |
| `make noise-clean-models` | `noise_clean_models.json`, `noise_clean_models_table.txt`: the clean-trained models scored on the noisy test files (run `evaluate-lm-strided` first) | yes |

Compare language models on **bits/char**, not perplexity. Each tokenizer splits text into a different number of tokens, so per-token perplexity isn't comparable across tokenizers.

### 5. Classifier and analysis

```bash
python3 -m evaluation.train_classifier      # -> trained_tokenizers/metrics.json
make robustness-delta            # clean vs noisy classifier degradation
make data_eda                    # -> plots/
make tokenizer_eda               # -> plots/tokenizer_eda/
make corpus-reduction            # -> experiments/corpus_reduction_results.json
```

### 6. Pre-tokenization ablation

```bash
python3 -m tokenization.ablation_pretokenisation   # trains bpe_bert, wordpiece_bytelevel and bpe_punct for nl and code, then their intrinsic metrics
make ablation-punct-lm                             # trains and scores the two bpe_punct language models (GPU)
```

The `bpe_bert` and `wordpiece_bytelevel` models were trained with the same settings as the grid; `make per-document-lm` scores them for `make lm-significance`.

### 7. Automata-based tokenizer

```bash
make test-transducer                 # correctness checks on small inputs
make transducer-eval                 # agreement with byte-level BPE, size and encoding speed
make transducer-scaling              # size, memory and encoding time against merges, chunk length and input size
make transducer-lm-eval              # the byte-level BPE models scored on transducer tokens (GPU)
make transducer-lm-tokens            # CPU check that the transducer gives BPE's token ids on that text
make transducer-noise-robustness     # the transducer's segmentation change under noise
```

### 8. Tables and figures

```bash
make plots                           # language model and evaluation figures -> plots/
python3 -m reporting.report_tables   # LaTeX tables -> ../report/tables/
```

For a quick test run, most scripts accept `--max-chars` or `--max-docs`, plus `--corpus-dir`, `--tokenizer-dir` and `--output-dir`, so you can point them at a small throwaway corpus.

---

## GUI

### With Docker (recommended)

```bash
docker compose up --build
```

Open http://localhost:8080 (or http://localhost:8080/?load=report to start with the report's 20 models on the canvas). This runs two containers:

- `backend` - the FastAPI server (`docker/backend.Dockerfile`), with the pipeline code, its Python dependencies and a CPU build of torch.
- `frontend` - the React app built with Vite and served by nginx (`docker/frontend.Dockerfile`, `docker/nginx.conf`), which also forwards `/api` and `/ws` to the back end.

The trained tokenizers, checkpoints and corpus are not copied into the images. `docker-compose.yml` mounts them from this directory, read-only, so the containers use exactly the files the report is based on; anything trained or uploaded from the GUI is written to `gui_trained_tokenizers/`, `language_model/gui_checkpoints/` and `gui/backend/uploads/`. The back end runs as your user (`UID`/`GID`, default 1000), so those files aren't owned by root. Stop everything with `docker compose down`.

### Without Docker


A node-based visual pipeline editor. Run the backend and the frontend in separate terminals:

```bash
pip install -r gui/backend/requirements.txt
cd gui/backend
uvicorn main:app --host 0.0.0.0 --port 8000 --reload
```

```bash
cd gui/frontend
npm install        # first time only
npm run dev
```

Open http://localhost:5173.

- The **Report (pre-trained)** section at the top of the left panel lists the report's trained tokenizers and models for the chosen domain. Drag them onto the canvas to use them without training anything: tokenizer nodes show their measured statistics and have a *Try it* box, and model nodes show their test results and loss curve.
- **Load Report Models** puts the 20 language models from `language_model/checkpoints/` on the canvas, with their test-set bits per character from `language_model/results.json`. **Load GUI Models** loads the ones trained from the GUI instead.
- **Results** shows the test results of the 20 models as a table (bits per character by default).
- **Compare Tokenizers** shows how each trained tokenizer splits text you type in.
- Drag data, tokenizer and model nodes from the left panel and wire them together to train from the GUI. A running job can be stopped from the side panel.

Everything trained from the GUI goes to `gui_trained_tokenizers/` and `language_model/gui_checkpoints/`, which are kept separate from the main pipeline outputs.
