# EDA on trained tokenizers  - reports vocab size, compression, token lengths, throughput, and memory.

import argparse
import json
import sys
import time
import tracemalloc
from collections import Counter
from pathlib import Path

try:
    import matplotlib.pyplot as plt
    # report font and sizes shared with the other plotting scripts
    from reporting import report_style
    report_style.apply()
    HAS_MPL = True
except ImportError:
    HAS_MPL = False

# Maps domain names to the test corpus files used for EDA
from experiment_config import TEST_FILES as CORPUS_TEST_FILES

# tokenizer display names -> the colour keys used in every report figure
_COLOR_KEYS = {"Byte-level BPE": "byte_level_bpe", "WordPiece": "wordpiece", "Unigram": "unigram",
               "Word-level": "word_level"}


class WrappedTokenizer:
    """ Small adapter so every tokenizer can be called in the same way """

    def __init__(self, name, kind, tokenizer):

        self.name = name
        self._kind = kind  # one of: "minbpe", "hf", "spm"
        self._tokenizer = tokenizer

    def vocab_size(self):
        """ Return the size of the trained vocabulary """

        # minbpe keeps its vocab as a dict
        if self._kind == "minbpe":
            return len(self._tokenizer.vocab)

        return self._tokenizer.get_vocab_size()

    def encode_pieces(self, text):
        """ Encode text into the actual token strings used by the reports """

        # Minbpe gives ids so turn each id back into text
        if self._kind == "minbpe":

            ids = self._tokenizer.encode(text)
            return [self._tokenizer.vocab[token_id].decode("utf-8", errors="replace") for token_id in ids]

        if self._kind == "hf":  # wordpiece and word level
            return self._tokenizer.encode(text).tokens

        # otherwise its the sentencepiece unigram
        return self._tokenizer.encode_as_pieces(text)

    def unk_piece(self):

        # BPE and Byte-Level BPE operate at byte level and never produce UNK
        if self._kind == "hf":
            return "[UNK]"
        if self._kind == "spm":
            return "<unk>"

        return None


def load_tokenizers(tokenizer_dir, domain):
    """ Load every tokenizer model that exists for a domain """

    # Missing models are not treated as fatal errors
    # This makes it easier to run the EDA while experiments are still in progress
    domain_dir = tokenizer_dir / domain
    if not domain_dir.exists():

        print(f"  WARNING: tokenizer directory not found: {domain_dir}", file=sys.stderr)
        return []

    # Make local tokenizer modules importable when the script is run directly
    project_root = str(tokenizer_dir.parent)
    if project_root not in sys.path:
        sys.path.insert(0, project_root)

    # Name shown in reports, backend type, expected file
    specs = [
        ("BPE", "minbpe", domain_dir / "bpe.model"),
        ("Byte-level BPE", "minbpe", domain_dir / "byte_level_bpe.model"),
        ("WordPiece", "hf", domain_dir / "wordpiece.json"),
        ("Unigram", "spm", domain_dir / "unigram.model"),
        ("Word-level", "hf", domain_dir / "word_level.json"),
    ]

    tokenizers = []
    # Try to load each model that exists
    for name, kind, path in specs:

        if not path.exists():  # skip models that havent been trained
            continue

        try:
            if name == "BPE":

                from tokenizers.bpe import BasicTokenizer
                tok = BasicTokenizer()
                tok.load(str(path))

            elif name == "Byte-level BPE":

                from tokenizers.byte_level_bpe import RegexTokenizer
                tok = RegexTokenizer()
                tok.load(str(path))

            elif kind == "hf":

                # Hugging Face tokenizers, used here for WordPiece and Word-Level
                from tokenizers import Tokenizer as HFTokenizer
                tok = HFTokenizer.from_file(str(path))

            else:

                from tokenizers.unigram import UnigramTokenizer
                tok = UnigramTokenizer.from_file(str(path))

            # wrap it so all the tokenizers work the same
            tokenizers.append(WrappedTokenizer(name, kind, tok))
            print(f"  Loaded {name:<14} from {path.name}")

        except Exception as exc:
            print(f"  SKIP {name}: {exc}", file=sys.stderr)

    return tokenizers


def compute_metrics(tokenizer, docs):
    """ Tokenize the corpus and collect the metrics used in the report """

    # Lists and counters filled in while encoding
    token_counts = []
    char_counts = []
    byte_counts = []
    token_freq = Counter()
    token_len_freq = Counter()

    # track time and memory while encoding
    tracemalloc.start()
    start_time = time.perf_counter()

    # encode each document and count its tokens chars and bytes
    for doc in docs:

        pieces = tokenizer.encode_pieces(doc)

        token_counts.append(len(pieces))
        char_counts.append(len(doc))
        # UTF-8 byte count differs from char count for non-ASCII text
        byte_counts.append(len(doc.encode("utf-8")))
        token_freq.update(pieces)

        # Count how long each token is
        for piece in pieces:
            token_len_freq[len(piece)] += 1

    elapsed = time.perf_counter() - start_time
    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    # totals over all the documents
    total_tokens = sum(token_counts)
    total_chars = sum(char_counts)
    total_bytes = sum(byte_counts)
    unique_tokens = len(token_freq)

    # Tokens seen only once in the test set  - a sign that the vocabulary is too large or too specialised
    rare_tokens = sum(1 for count in token_freq.values() if count == 1)

    # how many UNK tokens came out
    unk = tokenizer.unk_piece()
    unk_count = token_freq.get(unk, 0) if unk is not None else 0
    # UNK rate is zero for byte-level tokenizers since they never produce unknown tokens
    unk_rate = unk_count / total_tokens if total_tokens else 0.0
    # Vocab coverage: fraction of the trained vocabulary actually seen in this test set
    vocab_coverage = unique_tokens / tokenizer.vocab_size() if tokenizer.vocab_size() else 0.0

    return {
        "vocab_size": tokenizer.vocab_size(),
        "avg_tokens": total_tokens / len(docs) if docs else 0,
        "avg_chars": total_chars / len(docs) if docs else 0,
        # chars per token  - higher means the tokenizer merges more aggressively
        "compression": total_chars / total_tokens if total_tokens else 0,
        "bytes_per_token": total_bytes / total_tokens if total_tokens else 0,
        "total_tokens": total_tokens,
        "total_chars": total_chars,
        "total_bytes": total_bytes,
        "total_docs": len(docs),
        "throughput": total_tokens / elapsed if elapsed > 0 else 0,
        "peak_mem_kb": peak_bytes / 1024,
        "rare_fraction": rare_tokens / unique_tokens if unique_tokens else 0,
        "unk_rate": unk_rate,
        "vocab_coverage": vocab_coverage,
        "token_freq": token_freq,
        "token_len_freq": token_len_freq,
    }


def save_plots(results, domain, plots_dir):
    """ Save the plots used for the tokenizer EDA section """

    plots_dir.mkdir(parents=True, exist_ok=True)

    names = list(results.keys())
    colors = ["steelblue", "coral", "seagreen", "mediumpurple", "goldenrod"]

    # Save a png and a pdf of each figure
    def save(fig, filename):

        out = plots_dir / filename
        fig.savefig(out, dpi=150)
        # vector copy for the report (the module framework asks for vector figures)
        fig.savefig(out.with_suffix(".pdf"))
        plt.close(fig)
        print(f"  Saved: {out}")

    # Token length distribution
    # This is a line plot rather than a raw histogram so the tokenizers can be compared on the same axes
    fig, ax = plt.subplots(figsize=(12, 5))
    for i, (name, metrics) in enumerate(results.items()):

        freq = metrics["token_len_freq"]
        if not freq:
            continue

        # cap the lengths at 30 so the plot stays readable
        max_len = min(max(freq), 30)
        lengths = list(range(1, max_len + 1))
        total = sum(freq.values())
        # percent of tokens at each length
        percentages = [freq.get(length, 0) / total * 100 for length in lengths]

        ax.plot(lengths, percentages, label=name, color=colors[i % len(colors)], marker="o", markersize=3)

    ax.set_xlabel("Token length (characters)")
    ax.set_ylabel("% of tokens")
    ax.set_title(f"4.1  - Token Length Distribution ({domain.upper()})")
    ax.legend()
    fig.tight_layout()
    save(fig, f"token_length_dist_{domain}.png")

    # one bar chart per metric - Vocabulary size, Compression ratio (characters per token), UNK rate
    # (fraction of all tokens that decoded as the unknown token), Vocabulary coverage (how much of the
    # trained vocab appears in the test set) and Tokenization throughput
    bar_plots = [
        ("vocab_size", 1, "Vocabulary size", f"Vocabulary Size by Tokenizer ({domain.upper()})", "vocab_size"),
        ("compression", 1, "Chars per token", f"Compression Ratio (chars/token) ({domain.upper()})", "compression_ratio"),
        ("unk_rate", 100, "UNK rate (%)", f"UNK Token Rate ({domain.upper()})", "unk_rate"),
        ("vocab_coverage", 100, "Vocab coverage (%)", f"Vocabulary Coverage on Test Set ({domain.upper()})", "vocab_coverage"),
        ("throughput", 1, "Tokens / second", f"Tokenization Throughput ({domain.upper()})", "throughput"),
    ]
    # Make each bar chart
    for key, scale, ylabel, title, filename in bar_plots:

        fig, ax = plt.subplots(figsize=(9, 4))
        # rates get scaled up to percent
        values = [results[name][key] * scale if scale != 1 else results[name][key] for name in names]
        ax.bar(names, values, color=colors[: len(names)])
        ax.set_ylabel(ylabel)

        # coverage cant go over 100 so draw a line there
        if key == "vocab_coverage":

            ax.set_ylim(0, 110)
            ax.axhline(100, color="grey", linewidth=0.8, linestyle="--")

        ax.set_title(title)

        # Byte-level tokenizers always have 0% UNK so label them explicitly
        if key == "unk_rate":

            for i, (name, rate) in enumerate(zip(names, values)):

                label = f"{rate:.3f}%" if rate > 0 else "0% (byte-level)"
                ax.text(i, max(values) * 0.02, label, ha="center", va="bottom", fontsize=8)

        fig.tight_layout()
        save(fig, f"{filename}_{domain}.png")

    # Top tokens
    # These are useful for spotting whether a tokenizer is dominated
    # by whitespace, punctuation, special markers, or common words
    if not results:
        return

    # one subplot per tokenizer
    fig, axes = plt.subplots(1, len(results), figsize=(5 * len(results), 5), squeeze=False)
    for i, (name, metrics) in enumerate(results.items()):

        top_tokens = metrics["token_freq"].most_common(20)
        if not top_tokens:
            continue

        # Split into labels and counts and shorten the labels
        labels, counts = zip(*top_tokens)
        labels = [repr(label)[:12] for label in labels]

        ax = axes[0][i]
        ax.barh(range(len(labels)), counts, color=colors[i % len(colors)])
        ax.set_yticks(range(len(labels)))
        ax.set_yticklabels(labels, fontsize=7)
        ax.invert_yaxis()
        ax.set_xlabel("Count")
        ax.set_title(name)

    fig.suptitle(f"Top-20 Tokens by Frequency ({domain.upper()})")
    fig.tight_layout()
    save(fig, f"top_tokens_{domain}.png")


def save_report_figures(all_results, plots_dir):
    """ The two appendix figures for the report each with NL and code side by side """

    # They replace 14 single-domain plots: the compression, [UNK], coverage, vocabulary-size and throughput
    # plots repeated numbers already in the intrinsic evaluation, so only the token-length distribution and
    # the most frequent tokens are kept
    domains = [d for d in ("nl", "code") if d in all_results]
    if not domains:
        return

    # labels and tokenizer colours for the plots
    labels = {"nl": "NL", "code": "Code"}
    color = lambda name: report_style.TOKENIZER_COLORS.get(_COLOR_KEYS.get(name, ""), "#777777")

    # First figure is token length for each domain
    fig, axes = plt.subplots(1, len(domains), figsize=(report_style.TEXTWIDTH, 2.2), sharey=True, squeeze=False)
    for ax, dom in zip(axes[0], domains):

        for name, metrics in all_results[dom].items():

            freq = metrics["token_len_freq"]
            total = sum(freq.values())
            if not total:
                continue

            # only show lengths 1 to 20
            xs = list(range(1, 21))
            ax.plot(xs, [100 * freq.get(x, 0) / total for x in xs], color=color(name), label=name, marker="o")

        ax.set_title(labels[dom])
        ax.set_xlabel("Token length (characters)")
        ax.set_xticks([1, 5, 10, 15, 20])

    # One shared legend under the plots
    axes[0][0].set_ylabel("% of tokens")
    handles, names = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, names, loc="upper center", bbox_to_anchor=(0.5, 0.02), ncol=len(names), frameon=False)
    fig.tight_layout()
    report_style.save(fig, plots_dir / "token_length_report")

    # second figure is top tokens with a row per domain and a column per tokenizer
    names = list(all_results[domains[0]].keys())
    fig, axes = plt.subplots(len(domains), len(names), figsize=(report_style.TEXTWIDTH, 2.3 * len(domains)), squeeze=False)
    for r, dom in enumerate(domains):

        for c, name in enumerate(names):

            ax = axes[r][c]
            metrics = all_results[dom].get(name)
            if not metrics:  # this tokenizer wasnt loaded for this domain

                ax.set_axis_off()
                continue

            # use percent of all tokens not raw counts
            total = sum(metrics["token_freq"].values())
            top = metrics["token_freq"].most_common(10)
            # show whitespace explicitly otherwise a space or newline token is an empty label
            # SentencePieces ▁ space marker shown as ␣ like the others, and a lone byte of a split UTF-8
            # character (decoded as the replacement character) shown as <byte>
            shown = [t.replace("▁", "␣").replace(" ", "␣").replace("\n", "↵").replace("\t", "⇥")
                      .replace("�", "<byte>")[:10] or "∅" for t, _ in top]
            ax.barh(range(len(top)), [100 * n / total for _, n in top], color=color(name))
            ax.set_yticks(range(len(top)))
            # token text in the typewriter font like \texttt in the report - the roman font has no
            # correct glyphs for symbols such as < > { } | in this encoding
            ax.set_yticklabels(shown, fontsize=7, family=["cmtt10", "DejaVu Sans Mono"])
            ax.invert_yaxis()
            ax.grid(True, axis="x")
            ax.grid(False, axis="y")
            ax.tick_params(axis="x", labelsize=7)

            # Only label the outside edges of the grid
            if r == 0:
                ax.set_title(name)
            if c == 0:
                ax.set_ylabel(labels[dom])
            if r == len(domains) - 1:
                ax.set_xlabel("% of tokens", fontsize=8)

    fig.tight_layout()
    report_style.save(fig, plots_dir / "top_tokens_report")


def run_domain(domain, tokenizer_dir, corpus_dir, max_docs, plots_dir):
    """ Run the full EDA flow for one domain """

    print(f"\n{'=' * 60}")
    print(f"  Domain: {domain.upper()}")
    print(f"{'=' * 60}")

    # load the models for this domain
    print(f"\n[Loading tokenizers from {tokenizer_dir / domain}]")
    tokenizers = load_tokenizers(tokenizer_dir, domain)
    if not tokenizers:

        print(f"  No tokenizers found for domain '{domain}'. Run train_tokenizers.py first.")
        return {}

    print(f"\n[Loading corpus from {corpus_dir}]")

    # load the documents for this domain
    docs = []
    filename = CORPUS_TEST_FILES.get(domain)
    corpus_file = corpus_dir / filename if filename else None
    if not filename:
        print(f"  WARNING: unknown domain '{domain}'", file=sys.stderr)
    elif not corpus_file.exists():
        print(f"  WARNING: corpus file not found: {corpus_file}", file=sys.stderr)
    else:

        size_mb = corpus_file.stat().st_size / 1024**2  # file size in MB
        print(f"  Reading {corpus_file.name}  ({size_mb:.1f} MB)")

        # Keep strict decoding so encoding problems are caught early
        text = corpus_file.read_text(encoding="utf-8", errors="strict")

        # Split on blank lines first  - that's how the corpus files are structured
        # Fall back to line-by-line if blank-line splitting produces too few documents
        docs = [doc.strip() for doc in text.split("\n\n") if doc.strip()]
        if len(docs) < 10:
            docs = [line.strip() for line in text.splitlines() if len(line.strip()) > 20]

        # only keep max_docs documents
        if max_docs and len(docs) > max_docs:
            docs = docs[:max_docs]

    if not docs:

        print(f"  No corpus documents found for domain '{domain}'.")
        return {}

    print(f"  Documents loaded: {len(docs):,}")

    print("\n[Computing metrics]")
    results = {}

    # Work out the metrics for each tokenizer
    for tokenizer in tokenizers:

        print(f"  {tokenizer.name}...", end=" ", flush=True)
        results[tokenizer.name] = compute_metrics(tokenizer, docs)
        print("done")

    # compact table used to compare tokenizers at a glance
    print(f"\n{'=' * 96}")
    print(f"{'Tokenizer':<20} {'Vocab':>8} {'AvgToks':>9} {'CompRatio':>10} "
          f"{'UNK%':>7} {'VocabCov%':>10} {'Throughput':>12} {'PeakMem(KB)':>12}")
    print(f"{'-' * 96}")

    # one row per tokenizer
    for name, metrics in results.items():
        print(f"{name:<20} {metrics['vocab_size']:>8,} "
              f"{metrics['avg_tokens']:>9.1f} {metrics['compression']:>10.3f} "
              f"{metrics['unk_rate'] * 100:>7.3f} "
              f"{metrics['vocab_coverage'] * 100:>10.2f} "
              f"{metrics['throughput']:>10,.0f}/s "
              f"{metrics['peak_mem_kb']:>10.1f} KB")

    print(f"{'=' * 96}\n")

    print("\n=== 4.1  Token Length Distributions ===")
    for name, metrics in results.items():

        freq = metrics["token_len_freq"]
        total = sum(freq.values())
        if not total:
            continue

        # average token length
        mean_len = sum(length * count for length, count in freq.items()) / total

        # token length at the 50th and 90th percentile from the frequency table
        pcts = []
        for p in (0.50, 0.90):

            running_total = 0
            found = max(freq)
            # add up counts until p of the tokens are covered
            for length in sorted(freq):

                running_total += freq[length]
                if running_total >= total * p:

                    found = length
                    break

            pcts.append(found)

        print(f"  {name:<20}  mean={mean_len:.2f}  p50={pcts[0]}  p90={pcts[1]}  total_tokens={total:,}")

    # Print the most common tokens for each tokenizer
    top_n = 20
    print(f"\n=== Top-{top_n} Tokens by Frequency ===")
    for name, metrics in results.items():

        print(f"\n  {name}:")
        for token, count in metrics["token_freq"].most_common(top_n):
            print(f"    {repr(token):<30} {count:>8,}")

    # only make plots if matplotlib is installed
    if HAS_MPL:

        print(f"\n[Saving plots to {plots_dir}]")
        save_plots(results, domain, plots_dir)

    else:
        print("\nINFO: matplotlib not found  - skipping plots. Run: pip install matplotlib")

    plots_dir.mkdir(parents=True, exist_ok=True)

    # Serialisable subset of metrics for use by plot_results.py (normalised loss)
    save_keys = [
        "vocab_size", "avg_tokens", "avg_chars", "compression", "bytes_per_token",
        "total_tokens", "total_chars", "total_bytes", "total_docs",
        "throughput", "peak_mem_kb", "rare_fraction", "unk_rate", "vocab_coverage",
    ]
    # Add this domain to the existing metrics file
    out_path = plots_dir / "eda_metrics.json"
    existing = json.loads(out_path.read_text(encoding="utf-8")) if out_path.exists() else {}
    existing[domain] = {name: {k: m[k] for k in save_keys if k in m} for name, m in results.items()}
    out_path.write_text(json.dumps(existing, indent=2), encoding="utf-8")
    print(f"  EDA metrics saved to {out_path}")

    return results


def main():

    parser = argparse.ArgumentParser(description="Post-tokenizer EDA: tokenizer metrics and token length distributions.")
    parser.add_argument("--domain", choices=["nl", "code", "noisy_nl", "noisy_code", "mixed", "all"], default="all",
                        help="Domain to evaluate: nl, code, noisy_nl, noisy_code, mixed, or all (default: all).")
    parser.add_argument("--tokenizer-dir", type=Path, default=Path("trained_tokenizers"),
                        help="Root directory of trained tokenizer models (default: trained_tokenizers).")
    parser.add_argument("--corpus-dir", type=Path, default=Path("corpus"),
                        help="Directory containing corpus test files (default: corpus).")
    parser.add_argument("--plots-dir", type=Path, default=Path("plots/tokenizer_eda"),
                        help="Directory to save plots (default: plots/tokenizer_eda).")
    parser.add_argument("--max-docs", type=int, default=2000,
                        help="Maximum number of documents to evaluate per domain (default: 2000).")
    args = parser.parse_args()

    # Interpret relative paths from the script directory, not the shell cwd
    script_dir = Path(__file__).resolve().parent.parent
    resolve = lambda p: p if p.is_absolute() else script_dir / p
    tokenizer_dir = resolve(args.tokenizer_dir)
    corpus_dir = resolve(args.corpus_dir)
    plots_dir = resolve(args.plots_dir)

    print(f"Tokenizer directory : {tokenizer_dir}")
    print(f"Corpus directory    : {corpus_dir}")
    print(f"Plots directory     : {plots_dir}  ({'enabled' if HAS_MPL else 'disabled  - install matplotlib'})")
    print(f"Max docs per domain : {args.max_docs:,}")

    # run every domain or just the one asked for
    domains = list(CORPUS_TEST_FILES.keys()) if args.domain == "all" else [args.domain]
    all_results = {}
    for domain in domains:
        all_results[domain] = run_domain(domain, tokenizer_dir, corpus_dir, args.max_docs, plots_dir)

    # combined figures for the report
    if HAS_MPL:
        save_report_figures({d: r for d, r in all_results.items() if r}, plots_dir)

    print("\nDone.")


if __name__ == "__main__":
    main()
