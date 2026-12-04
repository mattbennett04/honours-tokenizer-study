# Demo

Jupyter notebooks that walk through the whole project, from the raw data to the results, running the project's own code on the real corpus, tokenizers and checkpoints.

| Notebook | Contents | Run time (CPU) |
|---|---|---|
| [00_overview](00_overview.ipynb) | The project, the research questions, the pipeline, an environment check and the headline result | seconds |
| [01_data](01_data.ipynb) | Collecting, cleaning, splitting, noising and mixing the corpora, and a small EDA | < 1 min |
| [02_tokenizers](02_tokenizers.ipynb) | The four tokenizer pipelines, training them live, how they split NL and code, round trips, intrinsic metrics | about 1 min |
| [03_language_models](03_language_models.ipynb) | The GPT model, bits per character by hand, scoring and generating with the 20 checkpoints, a live training run | about 1 min |
| [04_results](04_results.ipynb) | RQ1-RQ3: every result in the report, read from the result files, with the pre-tokenization ablation and significance tests | seconds |
| [05_transducer](05_transducer.ipynb) | RQ4: building the tokenizing transducer from the BPE merges and checking it against BPE | seconds |
| [06_gui](06_gui.ipynb) | The GUI, its back end, and how the project is deployed | seconds |

The notebooks are saved with their outputs, so they can be read without running them.

## Running them

```bash
pip install -r requirements.txt jupyter
jupyter lab demo/
```

Install `torch` as described in the main README. No GPU is needed.

They need the corpus in `corpus/` (see `docs/DATA.md`), the trained tokenizers in `trained_tokenizers/` and the checkpoints in `language_model/checkpoints/`. `00_overview` checks that all three are present.

Each notebook moves to the repository root first (`demo_setup.setup()`), the same way the scripts are run. They read only the start of each corpus file, and anything they train is written to a temporary folder and deleted at the end, so running them leaves the repository unchanged. The numbers in `04_results` are read from the result files in `language_model/` that the full runs produced.
