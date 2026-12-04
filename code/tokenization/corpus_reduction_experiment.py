# Trains BPE at 25%/50%/100% corpus size and compares vocabulary overlap.
# uses byte_level_bpe (the BPE variant in the LM grid - plain bpe was dropped) at the grids vocab size
# and character cap so the answer applies to the tokenizers the language models actually used

import argparse
import json
import random
import sys
import time
from pathlib import Path

# let the script import from the src folder
_SRC = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_SRC))

from tokenizers.byte_level_bpe import RegexTokenizer

FRACTIONS = [0.25, 0.50, 1.00]
# Cutoff sizes at which vocabulary overlap is measured
# as fractions of the vocab size so they scale with --vocab-size (at 4000 these are the original
# 500/1000/2000/3000/3500 cutoffs)
CUTOFF_FRACTIONS = [0.125, 0.25, 0.50, 0.75, 0.875]


def run_experiment(corpus_name, corpus_path, vocab_size, seed, max_chars=0):

    print(f"\n{'='*55}")
    print(f"Corpus: {corpus_name}  ({corpus_path.stat().st_size / 1024:.1f} KB)")
    print(f"{'='*55}")

    # read the corpus and cut it to the cap
    text = corpus_path.read_text(encoding="utf-8")
    if max_chars > 0:
        text = text[:max_chars]

    total_lines = text.count("\n")
    print(f"Total lines: {total_lines:,}  |  Vocab size target: {vocab_size}\n")

    # merged tokens for each corpus fraction
    merged = {}
    for frac in FRACTIONS:

        # random fraction of the corpus lines, shuffled with fixed seed
        lines = text.splitlines(keepends=True)
        k = max(1, int(len(lines) * frac))
        sample = "".join(random.Random(seed).sample(lines, k))

        lines_used = sample.count("\n")
        print(f"  {int(frac*100):>3}%  ({lines_used:>6,} lines)  training ...", end="", flush=True)
        # Train a fresh BPE on the sample and time it
        t0 = time.perf_counter()
        tok = RegexTokenizer()
        tok.train(sample, vocab_size=vocab_size, verbose=False)
        elapsed = time.perf_counter() - t0

        # vocab IDs >= 256 are merge tokens; the first 256 are raw bytes
        actual_merges = len([i for i in tok.vocab if i >= 256])
        print(f"  done in {elapsed:.1f}s  |  merges learned: {actual_merges}")

        # merge tokens in merge order, leaving out the base bytes
        merged[frac] = [tok.vocab[i] for i in sorted(tok.vocab) if i >= 256]

    # The 100% run is the baseline; smaller runs are compared against it
    baseline = merged[1.00]
    results = {"corpus": corpus_name, "vocab_size": vocab_size, "seed": seed, "max_chars": max_chars,
               "tokenizer": "byte_level_bpe", "comparisons": {}}
    # turn the cutoff fractions into token counts
    cutoffs = [int(vocab_size * f) for f in CUTOFF_FRACTIONS]

    print()
    # compare each smaller run against the full one
    for frac in [0.25, 0.50]:

        candidate = merged[frac]
        label = f"{int(frac*100)}% vs 100%"
        results["comparisons"][label] = {}
        print(f"  {label}")
        print(f"  {'Cutoff':>8}  {'Shared':>8}  {'Overlap':>9}")
        print(f"  {'-'*30}")

        for n in cutoffs:

            # compare the top n merged tokens of both vocabularies
            n_capped = min(n, len(baseline), len(candidate))
            shared = len(set(baseline[:n_capped]) & set(candidate[:n_capped]))
            stats = {"shared": shared, "total": n_capped, "overlap_%": round(100 * shared / n_capped, 2)}  # percent of tokens shared
            results["comparisons"][label][n] = stats
            print(f"  top-{n_capped:<4}   {stats['shared']:>6}  {stats['overlap_%']:>8.1f}%")

        print()

    return results


def main():

    parser = argparse.ArgumentParser()
    parser.add_argument("--vocab-size", type=int, default=8000)
    parser.add_argument("--seed", type=int, default=42)
    # 250M chars is the cap the nl/code tokenizers were trained with (0 = whole file)
    parser.add_argument("--max-chars", type=int, default=250_000_000)
    parser.add_argument("--corpus-dir", type=Path, default=_SRC / "corpus")
    parser.add_argument("--output", type=Path, default=_SRC / "experiments" / "corpus_reduction_results.json")
    args = parser.parse_args()

    # the two training corpora to test
    corpora = [
        ("nl", args.corpus_dir / "nl_train.txt"),
        ("code", args.corpus_dir / "code_train.txt"),
    ]

    all_results = []
    # run the experiment on each corpus
    for name, path in corpora:

        if not path.exists():

            print(f"SKIP {name}: {path} not found", file=sys.stderr)
            continue

        all_results.append(run_experiment(name, path, args.vocab_size, args.seed, args.max_chars))

    # Summary verdict
    print(f"\n{'='*55}")
    print("SUMMARY")
    print(f"{'='*55}")
    # Print the overlap at the smallest and biggest cutoff
    for result in all_results:

        print(f"\n{result['corpus'].upper()} corpus:")
        for label, cutoffs in result["comparisons"].items():

            top_key = max(cutoffs.keys())
            hi_key = min(cutoffs.keys())
            print(f"  {label}:  top-{hi_key} overlap = {cutoffs[hi_key]['overlap_%']}%  |  "
                  f"top-{top_key} overlap = {cutoffs[top_key]['overlap_%']}%")

    # Save results
    out_path = args.output
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(all_results, indent=2), encoding="utf-8")
    print(f"\nResults saved to {out_path}")


if __name__ == "__main__":
    main()
