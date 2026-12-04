# Writes the report's results tables as LaTeX, straight from the result files, so the numbers in the
# report always match the committed results. Re-run after any evaluation changes:
#
#     python3 report_tables.py            # -> ../report/tables/*.tex
#
# Only numbers go in these tables; the report text that interprets them is written separately.

import argparse
import json
from pathlib import Path

from experiment_config import DOMAINS, DOMAIN_LABELS, GRID_TOKENIZERS, NOISE_PAIRS, TOKENIZER_LABELS

# src folder and the folder with the lm results
SRC = Path(__file__).resolve().parent.parent
LM = SRC / "language_model"
SEPARATOR = "<|endofdoc|>"

# the classifier stores results under display names rather than the grid keys
CLASSIFIER_NAMES = {"byte_level_bpe": "Byte-Level BPE", "wordpiece": "WordPiece", "unigram": "Unigram", "word_level": "Word-Level"}

# Proper names for the code languages in the table
LANGUAGE_LABELS = {"c": "C", "c-sharp": "C\\#", "cpp": "C++", "java": "Java", "javascript": "JavaScript",
                   "php": "PHP", "python": "Python"}

# a space is a blue raised dot, the visible space sign looked almost the same as an underscore so "␣s" and
# "_s" in calculate_sum could not be told apart
SPACE_MARK = "{\\color{blue!60!black}\\textperiodcentered}"
PIECE_SEP = " {\\color{gray}|} "

# one nl and one code example for the segmentation tables
EXAMPLES = [
    ("nl", "The tokenizer was unbelievably helpful."),
    ("code", "def calculate_sum(values):\n    return sum(values)"),
]


def load(path):

    return json.loads(Path(path).read_text(encoding="utf-8"))


def num(n):

    # thousands separators come from siunitx in the reports preamble (a thin space as in 8 000)
    return f"\\num{{{n}}}"


def tok(name):

    return TOKENIZER_LABELS[name]


def f(value, digits=3):

    # dash for a missing value
    return "--" if value is None else f"{value:.{digits}f}"


def pct(value, digits=1):

    # Turn a rate into a percent
    return "--" if value is None else f"{value * 100:.{digits}f}"


def table(caption, label, columns, header, rows, size="\\small", above=None):
    """ A booktabs table, rows are lists of already formatted cells or the string midrule """

    # above is LaTeX placed between the caption and the table eg the example input as a verbatim block
    body = []
    # join the cells with ampersands or add a midrule line
    for row in rows:
        body.append("\\midrule" if row == "midrule" else " & ".join(row) + " \\\\")

    return "\n".join([
        "\\begin{table}[H]",
        "\\centering",
        size,
        f"\\caption{{{caption}}}",
        f"\\label{{{label}}}",
        *([above] if above else []),
        f"\\begin{{tabular}}{{{columns}}}",
        "\\toprule",
        " & ".join(header) + " \\\\",
        "\\midrule",
        *body,
        "\\bottomrule",
        "\\end{tabular}",
        "\\end{table}",
        "",
    ])


#################### main body tables ####################

def lm_bpc(results):

    # one row per tokenizer with a column for each domain
    rows = [[tok(t)] + [f(results[d][t]["bits_per_char"]) for d in DOMAINS] for t in GRID_TOKENIZERS]
    rows.append("midrule")
    rows += [[tok(t) + " (excl.\\ [UNK])"] + [f(results[d][t]["bits_per_char_excl_unk"]) for d in DOMAINS]
             for t in GRID_TOKENIZERS]

    return table("Test-set bits per character by domain. The lower block scores only the positions whose "
                 "target is not [UNK], over the characters those tokens cover.",
                 "tab:lm-bpc", "l" + "r" * len(DOMAINS), ["Tokenizer"] + [DOMAIN_LABELS[d] for d in DOMAINS], rows)


def unk_rates(results):

    # unk token rate then unk char rate in each cell
    rows = [[tok(t)] + [pct(results[d][t]["unk_token_rate"], 2) + " / " + pct(results[d][t]["unk_char_rate"], 2)
                        for d in DOMAINS] for t in GRID_TOKENIZERS]

    return table("[UNK] tokens as a percentage of test tokens / of test characters.",
                 "tab:unk-rates", "l" + "r" * len(DOMAINS), ["Tokenizer"] + [DOMAIN_LABELS[d] for d in DOMAINS], rows)


def classifier_accuracy(metrics):

    # Accuracy is stored under the classifier display names
    domains = metrics["classifier"]["nl_vs_code"]["domains"]
    rows = [[tok(t)] + [f(domains[d][CLASSIFIER_NAMES[t]]["accuracy"]) for d in DOMAINS] for t in GRID_TOKENIZERS]
    n = metrics["classifier"]["nl_vs_code"]["max_docs_per_class"]

    return table(f"NL-vs-code classifier test accuracy ({num(n)} documents per class per split). Columns are the "
                 "domain each tokenizer was trained on.",
                 "tab:classifier-accuracy", "l" + "r" * len(DOMAINS), ["Tokenizer"] + [DOMAIN_LABELS[d] for d in DOMAINS], rows)


def corpus_reduction(runs):

    # the top n cutoffs are the same for every comparison
    cutoffs = list(runs[0]["comparisons"]["25% vs 100%"].keys())
    header = ["Corpus", "Sample"] + [f"Top {num(int(c))}" for c in cutoffs]
    rows = []
    for run in runs:

        for label, stats in run["comparisons"].items():

            # just keep the sample percent from the label
            sample = label.split(" vs")[0].replace("%", "\\%")
            rows.append([run["corpus"].upper(), sample] + [f(stats[c]["overlap_%"], 1) for c in cutoffs])

    return table(f"Vocabulary overlap (\\%) between byte-level BPE trained on a sample and on the full training "
                 f"text ({num(runs[0]['max_chars'])} characters), at vocab {num(runs[0]['vocab_size'])}, for the "
                 "first $n$ merges.",
                 "tab:corpus-reduction", "ll" + "r" * len(cutoffs), header, rows)


#################### appendix tables ####################

def lm_full(results, domain):

    header = ["Tokenizer", "CE", "PPL", "BPC", "BPC$^{*}$", "BPB", "Top-1", "Top-5", "Tok/char", "[UNK]"]
    rows = []
    for t in GRID_TOKENIZERS:

        r = results[domain][t]
        # All the lm metrics for this domain in one row
        rows.append([tok(t), f(r["cross_entropy"]), f"{r['perplexity']:.1f}", f(r["bits_per_char"]),
                     f(r["bits_per_char_excl_unk"]), f(r["bits_per_byte"]), pct(r["top1_accuracy"]),
                     pct(r["top5_accuracy"]), f(r["tokens_per_char"]), pct(r["unk_token_rate"], 2)])

    return table(f"Language model test results, {DOMAIN_LABELS[domain]}. CE: cross-entropy (nats/token); PPL: "
                 "perplexity; BPC: bits per character; BPC$^{*}$: BPC excluding [UNK] targets; BPB: bits per byte; "
                 "Top-1/Top-5: next-token accuracy (\\%); [UNK]: \\% of test tokens.",
                 f"tab:lm-full-{domain}", "lrrrrrrrrr", header, rows, size="\\footnotesize")


def tokenizer_intrinsic(evals, domain):

    header = ["Tokenizer", "Chars/tok", "Fertility", "Used", "Entropy", "R\\'enyi", "[UNK]", "RT", "CER", "MB/s"]
    rows = []
    for t in GRID_TOKENIZERS:

        r = evals[domain][t]
        rows.append([tok(t), f(r["compression_rate"]), f(r["fertility_tokens_per_word"]), pct(r["vocab_utilisation"]),
                     f(r["unigram_entropy_bits"], 2), f(r["renyi_efficiency_alpha2"]), pct(r["oov_rate"], 2),
                     pct(r["detok_exact_match_rate"]), f(r["detok_mean_char_error_rate"]), f(r["encode_mb_per_s"], 2)])

    return table(f"Intrinsic tokenizer metrics, {DOMAIN_LABELS[domain]} test text (first 2M characters). Fertility: "
                 "tokens per whitespace word; Used: \\% of the vocabulary that appears; Entropy: unigram token "
                 "entropy (bits); R\\'enyi: R\\'enyi efficiency ($\\alpha=2$); RT: \\% of 200-character windows "
                 "that round-trip exactly; CER: mean character error rate after decoding; MB/s: encoding speed.",
                 f"tab:tok-intrinsic-{domain}", "lrrrrrrrrr", header, rows, size="\\footnotesize")


def efficiency(eff):

    header = ["Domain", "Tokenizer", "Inf.\\ chars/s", "Inf.\\ MB", "Train tok/s", "Train MB", "Epochs", "Time"]
    rows = []
    for d in DOMAINS:

        for t in GRID_TOKENIZERS:

            r = eff["results"][d][t]
            # only write the domain name on its first row
            rows.append([DOMAIN_LABELS[d] if t == GRID_TOKENIZERS[0] else "", tok(t),
                         f"{num(r['inference_chars_per_s'])}", f(r["inference_peak_gpu_mb"], 0),
                         f"{num(r['train_tokens_per_s'])}", f(r["train_peak_gpu_mb"], 0),
                         str(r.get("train_epochs", "--")), r.get("train_wall_clock", "--")])

        # line between domains but not after the last one
        if d != DOMAINS[-1]:
            rows.append("midrule")

    return table(f"Language model efficiency on {eff['gpu']} (batch {eff['batch_size']}, context "
                 f"{eff['context_len']}). Inf.: inference; MB: peak GPU memory; Time: wall-clock for the whole "
                 "training run (h:mm:ss).",
                 "tab:efficiency", "llrrrrrr", header, rows, size="\\footnotesize")


def code_tokenization(code, domain):

    header = ["Tokenizer", "AST aligned", "Identifiers", "Keywords", "Literals", "Ident.\\ split", "Tok/ident."]
    rows = []
    for t in GRID_TOKENIZERS:

        # overall alignment and the alignment split by leaf type
        o = code[domain][t]["overall"]
        by = o["ast_alignment_by_category"]
        rows.append([tok(t), pct(o["ast_boundary_alignment"]), pct(by["identifier"]), pct(by["keyword"]),
                     pct(by["literal"]), pct(o["identifier_fragmentation_rate"]), f(o["mean_tokens_per_identifier"], 2)])

    return table(f"Code tokenization, {DOMAIN_LABELS[domain]}: \\% of syntax-tree leaves whose span starts and ends "
                 "on a token boundary (overall and by category), \\% of identifiers split into more than one token, "
                 "and mean tokens per identifier.",
                 f"tab:code-tok-{domain}", "lrrrrrr", header, rows, size="\\footnotesize")


def code_by_language(code, domain="code"):

    # Take the language list from the first tokenizer
    languages = list(code[domain][GRID_TOKENIZERS[0]]["by_language"].keys())
    header = ["Tokenizer"] + [LANGUAGE_LABELS.get(lang, lang) for lang in languages]
    rows = [[tok(t)] + [pct(code[domain][t]["by_language"][lang].get("ast_boundary_alignment")) for lang in languages]
            for t in GRID_TOKENIZERS]

    return table("Syntax-tree boundary alignment (\\%) by programming language, Code domain.",
                 "tab:code-by-language", "l" + "r" * len(languages), header, rows, size="\\footnotesize")


def strided_bpc(comp):
    """ The strided evaluation next to the default one from compare_eval_windows.py """

    # each target scored once with up to 256 tokens of context against every position of every overlapping window
    header = ["Domain", "Tokenizer", "Overlapping", "Strided", "Change (\\%)"]
    rows = []
    for d in DOMAINS:

        # skip domains that werent in the comparison
        c = comp["domains"].get(d)
        if not c:
            continue

        for t in GRID_TOKENIZERS:

            r = c["tokenizers"][t]
            rows.append([DOMAIN_LABELS[d] if t == GRID_TOKENIZERS[0] else "", tok(t), f(r["overlapping_bpc"]),
                         f(r["strided_bpc"]), f"{r['change_pct']:+.2f}"])

        if d != DOMAINS[-1]:
            rows.append("midrule")

    # say in the caption if the rankings matched
    same = "the same" if comp["all_rankings_same"] else "not the same"

    return table("BPC with overlapping windows (every position of every window scored, as in the main results) and "
                 "with strided windows (windows every 128 tokens, each target scored once with 128--256 tokens of "
                 f"context). The ranking of the tokenizers is {same} in every domain, with and without [UNK] targets.",
                 "tab:strided-bpc", "llrrr", header, rows, size="\\footnotesize")


def shift_table(data, caption, label, pairs_order):
    """ Cross domain results, a model trained on one domain scored on another domains test file """

    header = ["Train $\\to$ test", "Tokenizer", "BPC", "Own test", "Change (\\%)", "[UNK] chars (\\%)"]
    rows = []
    results = data["results"]
    for i, pair in enumerate(pairs_order):

        for t in GRID_TOKENIZERS:

            r = results[pair][t]
            # pair keys look like train domain then arrow then test domain
            a, b = pair.split(" -> ")
            name = f"{DOMAIN_LABELS[a]} $\\to$ {DOMAIN_LABELS[b]}" if t == GRID_TOKENIZERS[0] else ""
            # percent change from its own domain bpc
            change = 100 * (r["bits_per_char"] / r["own_domain_bpc"] - 1)
            rows.append([name, tok(t), f(r["bits_per_char"]), f(r["own_domain_bpc"]), f"{change:+.1f}",
                         f"{100 * r['unk_char_rate']:.1f}"])

        if i < len(pairs_order) - 1:
            rows.append("midrule")

    return table(caption, label, "llrrrr", header, rows, size="\\footnotesize")


def transducer_lm(data):
    """ The transducer against BPE on the text the language models are scored on """

    header = ["Domain", "Characters", "Chunks", "BPE tokens", "Chunks that differ"]
    rows = []
    for d in DOMAINS:

        r = data["results"].get(d)
        if not r:
            continue

        rows.append([DOMAIN_LABELS[d], f"{num(r['chars'])}", f"{num(r['chunks'])}", f"{num(r['bpe_tokens'])}",
                     str(r["chunks_different"])])

    return table("Token IDs of the transducer against byte-level BPE on the first 10 million characters of each test "
                 "file, the text the language models are scored on. Both split the text with the same GPT-4 regular "
                 "expression, so identical chunks mean identical input to the model and the same BPC.",
                 "tab:transducer-lm", "lrrrr", header, rows, size="\\footnotesize")


def lm_robustness(delta):

    # Metrics shown as the percent change on noisy text
    metrics = [("bits_per_char", "BPC"), ("bits_per_char_excl_unk", "BPC$^{*}$"),
               ("top1_accuracy", "Top-1"), ("perplexity", "PPL")]
    header = ["Pair", "Tokenizer"] + [label for _, label in metrics]
    rows = []
    for _, _, label in NOISE_PAIRS:

        for t in GRID_TOKENIZERS:

            r = delta["pairs"][label][t]
            rows.append([label.split(":")[0] if t == GRID_TOKENIZERS[0] else "", tok(t)] +
                        [f"{r[f'{m}_degradation_%']:+.2f}" for m, _ in metrics])

        if label != NOISE_PAIRS[-1][2]:
            rows.append("midrule")

    return table("Change (\\%) in language model test metrics from clean to medium-noise text, comparing each clean "
                 "model with the model trained on the noisy text of the same domain; positive means worse on noisy "
                 "text. BPC$^{*}$ excludes [UNK] targets.",
                 "tab:lm-robustness", "llrrrr", header, rows, size="\\footnotesize")


def tokenizer_noise(noise):

    header = ["Pair", "Tokenizer", "Docs", "Resegmented (\\%)", "Token edit rate", "Token count change"]
    rows = []
    for _, _, label in NOISE_PAIRS:

        for t in GRID_TOKENIZERS:

            r = noise[label][t]
            rows.append([label.split(":")[0] if t == GRID_TOKENIZERS[0] else "", tok(t), str(r["n_docs_compared"]),
                         f(r["pct_docs_resegmented"], 1), f(r["mean_token_edit_rate_on_changed_docs"], 4),
                         f(r["mean_abs_token_count_delta"], 2)])

        if label != NOISE_PAIRS[-1][2]:
            rows.append("midrule")

    return table("Tokenizer segmentation under medium noise: \\% of documents whose token sequence changed, mean "
                 "normalised token edit distance on changed documents, and mean absolute change in token count.",
                 "tab:tok-noise", "llrrrr", header, rows, size="\\footnotesize")


def classifier_full(metrics):

    c = metrics["classifier"]["nl_vs_code"]
    header = ["Domain", "Tokenizer", "Accuracy", "Precision", "Recall", "F1", "Brier", "ECE"]
    rows = []
    for d in DOMAINS:

        for t in GRID_TOKENIZERS:

            # look up the classifier results under its display name
            r = c["domains"][d][CLASSIFIER_NAMES[t]]
            rows.append([DOMAIN_LABELS[d] if t == GRID_TOKENIZERS[0] else "", tok(t), f(r["accuracy"]),
                         f(r["precision"]), f(r["recall"]), f(r["f1"]), f(r["brier_score"]), f(r["ece"])])

        if d != DOMAINS[-1]:
            rows.append("midrule")

    return table(f"NL-vs-code classifier, full results (TF-IDF with the top {num(c['max_features'])} features, logistic "
                 f"regression, {c['epochs']} epochs). Brier: Brier score; ECE: expected calibration error.",
                 "tab:classifier-full", "llrrrrrr", header, rows, size="\\footnotesize")


def training_runs():

    header = ["Domain", "Tokenizer", "Epochs", "Best val.\\ loss", "Best val.\\ PPL", "Parameters"]
    rows = []
    for d in DOMAINS:

        for t in GRID_TOKENIZERS:

            # read each training run from its checkpoint folder
            m = load(LM / "checkpoints" / d / t / "train_metrics.json")
            rows.append([DOMAIN_LABELS[d] if t == GRID_TOKENIZERS[0] else "", tok(t), str(len(m["history"])),
                         f(m["best_val_loss"]), f"{m['best_val_ppl']:.1f}", f"{num(m['n_params'])}"])

        if d != DOMAINS[-1]:
            rows.append("midrule")

    return table("Language model training runs: epochs before early stopping and the best validation loss.",
                 "tab:training-runs", "llrrrr", header, rows, size="\\footnotesize")


def model_config():

    # Settings are the same for every run so just read the nl one
    cfg = load(LM / "checkpoints" / "nl" / "byte_level_bpe" / "train_metrics.json")["config"]
    rows = [
        ["Architecture", "GPT-style decoder, pre-LayerNorm, tied input/output embeddings"],
        ["Layers / heads / embedding size", f"{cfg['n_layer']} / {cfg['n_head']} / {cfg['n_embd']}"],
        ["Context length", f"{cfg['context_len']} tokens"],
        ["Vocabulary size", f"{num(cfg['vocab_size'])} (all tokenizers)"],
        ["Dropout", f"{cfg['dropout']}"],
        ["Optimiser", "AdamW, learning rate $3\\times10^{-4}$, weight decay 0.1, gradient clipping 1.0"],
        ["Learning-rate schedule", "Cosine annealing over the maximum number of epochs"],
        ["Batch size", "128"],
        ["Training text", "First 10 million characters of each domain's training file"],
        ["Validation", "Last 10\\% of the token sequence, separated by a context-length gap"],
        ["Early stopping", "Stop after 3 epochs with $<0.5\\%$ relative validation improvement (max.\\ 20)"],
        ["Evaluation text", "First 10 million characters of each domain's test file"],
    ]

    return table("Language model and training configuration, identical for all 20 runs.",
                 "tab:model-config", "lp{0.6\\textwidth}", ["Setting", "Value"], rows)


def dataset_details(corpus_dir):

    header = ["Corpus", "Split", "File", "Documents", "Characters"]
    rows = []
    for name, prefix in [("NL", "nl"), ("Code", "code"), ("Mixed 60/40", "mixed_60_40")]:

        for split in ("train", "val", "test"):

            filename = f"{prefix}_{split}.txt"

            # count documents and characters, streamed so large files arent loaded at once
            docs = chars = 0
            buffer = ""
            with (corpus_dir / filename).open(encoding="utf-8") as fh:

                # read 8 MB at a time
                for chunk in iter(lambda: fh.read(8 << 20), ""):

                    buffer += chunk
                    parts = buffer.split(SEPARATOR)
                    # last part might be cut off so keep it for the next chunk
                    buffer = parts.pop()
                    for part in parts:

                        if part.strip():
                            docs += 1
                            chars += len(part.strip())

            # Count whatever is left after the last separator
            if buffer.strip():
                docs += 1
                chars += len(buffer.strip())

            escaped = filename.replace("_", "\\_")
            rows.append([name if split == "train" else "", split, f"\\texttt{{{escaped}}}", f"{num(docs)}", f"{num(chars)}"])

        rows.append("midrule")

    # no midrule after the last corpus
    rows.pop()

    return table("Corpus splits (the noisy domains use the medium-noise version of the NL and code splits, with the "
                 "same documents).", "tab:dataset-splits", "lllrr", header, rows, size="\\footnotesize")


def tokenization_examples(tokenizer_dir):
    """ The real segmentation each trained tokenizer produces using the tokenizer trained on the examples domain """

    from evaluation.tokenizer_eval import load_tokenizer_handle

    # escape a token so LaTeX prints it literally, spaces and newlines are made visible
    special = {"\\": "\\textbackslash{}", "&": "\\&", "%": "\\%", "$": "\\$", "#": "\\#", "_": "\\_",
               "{": "\\{", "}": "\\}", "~": "\\textasciitilde{}", "^": "\\textasciicircum{}",
               " ": SPACE_MARK, "\n": "\\textbackslash{}n", "\u2581": SPACE_MARK}

    parts = []
    for domain, text in EXAMPLES:

        rows = []
        for t in GRID_TOKENIZERS:

            handle = load_tokenizer_handle(t, domain, tokenizer_dir)
            pieces = []
            for token_id in handle.encode(text):
# get the raw bytes of each token or unk if it has none

                raw = handle.token_bytes(token_id)
                pieces.append("[UNK]" if raw is None else raw.decode("utf-8", errors="replace"))

            # Escape each piece so it prints right in LaTeX
            escaped = ["".join(special.get(ch, ch) for ch in p) for p in pieces]
            rows.append([tok(t), str(len(pieces)), "\\texttt{" + PIECE_SEP.join(escaped) + "}"])

        # the input is shown as it is in a small verbatim block above the table, not in the caption
        shown = "\\begin{verbatim}\n" + text + "\n\\end{verbatim}"
        name = DOMAIN_LABELS[domain] if domain == "nl" else DOMAIN_LABELS[domain].lower()
        parts.append(table(f"Segmentation of the {name} example below by the tokenizers trained on "
                           f"the {name} domain. Pieces are separated by "
                           f"\\texttt{{{PIECE_SEP.strip()}}}; {SPACE_MARK} marks a space and \\texttt{{\\textbackslash{{}}n}} "
                           "a line break.",
                           f"tab:tokenization-{domain}", "lrp{0.62\\textwidth}", ["Tokenizer", "Tokens", "Pieces"],
                           rows, size="\\footnotesize", above=shown))

    return "\n".join(parts)


def lm_significance(sig):
    """ Paired tests over test documents """

    # BPC difference A - B with its 95% bootstrap interval and the Wilcoxon p-value, for the subword
    # tokenizers in every domain and for the ablation pairs; then the difference in clean-to-noisy
    # degradation (percentage points)
    header = ["Domain", "A", "B", "$\\Delta$", "95\\% CI", "Wilcoxon $p$"]
    rows = []

    # small helpers to format p values and differences
    fmt_p = lambda p: "$<$0.001" if p < 0.001 else f"{p:.3f}"
    bpc = lambda v: f"{v:+.3f}"
    pp = lambda v: f"{v:+.2f}"

    # shorter names for the two ablation tokenizers so the table fits the text width
    short = {"wordpiece_bytelevel": "WordPiece (byte-level)", "bpe_bert": "BPE (BERT)", "bpe_punct": "BPE (punct.)"}
    name = lambda t: short.get(t, tok(t))

    # grid differences first then the ablation ones if there are any
    blocks = [sig["bpc_differences"]]
    if sig["ablation_differences"]:
        blocks.append(sig["ablation_differences"])

    for i, block in enumerate(blocks):

        if i > 0:
            rows.append("midrule")

        for r in block:
            rows.append([DOMAIN_LABELS.get(r.get("domain", ""), r.get("domain", "")), name(r["a"]), name(r["b"]),
                         bpc(r["difference"]), f"[{bpc(r['ci95'][0])}, {bpc(r['ci95'][1])}]", fmt_p(r["p_wilcoxon"])])

    # Noise degradation differences go at the bottom
    for nz in sig["noise"]:

        rows.append("midrule")
        for r in nz["pairs"]:
            rows.append([f"{DOMAIN_LABELS[nz['clean']]} noise", tok(r["a"]), tok(r["b"]), pp(r["difference"]),
                         f"[{pp(r['ci95'][0])}, {pp(r['ci95'][1])}]", fmt_p(r["p_wilcoxon"])])

    return table("Paired tests over the test documents. Upper blocks: difference in bits per character (A $-$ B) with its "
                 "95\\% paired bootstrap interval and the Wilcoxon signed-rank $p$-value on the per-document values, for the "
                 "grid and the ablation. Lower blocks: difference in clean-to-noisy BPC degradation, in percentage points. "
                 f"The intervals cover test-set variance only (one training run per model).",
                 "tab:lm-significance", "lllrrr", header, rows, size="\\footnotesize")


def main():

    parser = argparse.ArgumentParser(description="Write the report's results tables as LaTeX.")
    parser.add_argument("--output-dir", type=Path, default=SRC.parent / "report" / "tables")
    parser.add_argument("--corpus-dir", type=Path, default=SRC / "corpus")
    parser.add_argument("--skip-dataset", action="store_true", help="Skip the corpus counts (they read ~5 GB).")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    # load all the result files the tables need
    results = load(LM / "results.json")
    evals = load(LM / "tokenizer_eval.json")
    metrics = load(SRC / "trained_tokenizers" / "metrics.json")
    code = load(LM / "code_tokenization_eval.json")

    # Tables that always get written
    tables = {
        "lm_bpc": lm_bpc(results),
        "unk_rates": unk_rates(results),
        "classifier_accuracy": classifier_accuracy(metrics),
        "corpus_reduction": corpus_reduction(load(SRC / "experiments" / "corpus_reduction_results.json")),
        "efficiency": efficiency(load(LM / "lm_efficiency.json")),
        "lm_robustness": lm_robustness(load(LM / "robustness_delta_lm.json")),
        "tokenizer_noise": tokenizer_noise(load(LM / "tokenizer_noise_robustness.json")),
        "classifier_full": classifier_full(metrics),
        "training_runs": training_runs(),
        "model_config": model_config(),
        "code_by_language": code_by_language(code),
    }

    # the evaluations added in the October revision, written only when their result files exist
    if (LM / "strided" / "eval_windows_comparison.json").exists():
        tables["strided_bpc"] = strided_bpc(load(LM / "strided" / "eval_windows_comparison.json"))

    if (LM / "cross_domain.json").exists():
        tables["cross_domain"] = shift_table(
            load(LM / "cross_domain.json"),
            "Each model scored on the test text of the other domain, with its own tokenizer. Own test: the same "
            "model on its own domain's test text. Strided windows, as in Table~\\ref{tab:strided-bpc}.",
            "tab:cross-domain", ["nl -> code", "code -> nl"])

    if (LM / "noise_clean_models.json").exists():
        tables["noise_clean"] = shift_table(
            load(LM / "noise_clean_models.json"),
            "The models trained on clean text scored on the clean and on the noisy test text of their domain, so the "
            "change is the cost of the noise alone. Strided windows, as in Table~\\ref{tab:strided-bpc}.",
            "tab:noise-clean", ["nl -> noisy_nl", "code -> noisy_code"])

    if (LM / "transducer_lm_tokens.json").exists():
        tables["transducer_lm"] = transducer_lm(load(LM / "transducer_lm_tokens.json"))

    if (LM / "lm_significance.json").exists():
        tables["lm_significance"] = lm_significance(load(LM / "lm_significance.json"))

    # one table per domain joined into one file
    tables["lm_full"] = "\n".join(lm_full(results, d) for d in DOMAINS)
    tables["tokenizer_intrinsic"] = "\n".join(tokenizer_intrinsic(evals, d) for d in DOMAINS)
    tables["code_tokenization"] = "\n".join(code_tokenization(code, d) for d in code)
    tables["tokenization_examples"] = tokenization_examples(SRC / "trained_tokenizers")
    if not args.skip_dataset:
        tables["dataset_splits"] = dataset_details(args.corpus_dir)

    # write each table to its own tex file
    for name, tex in tables.items():

        (args.output_dir / f"{name}.tex").write_text(tex, encoding="utf-8")
        print(f"  wrote {args.output_dir / (name + '.tex')}")


if __name__ == "__main__":
    main()
