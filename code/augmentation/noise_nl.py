# Adds controlled character-level noise to the NL corpus at four levels (clean/low/medium/high).

import argparse
import json
import random
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

# splits documents in the corpus files
SEPARATOR = "<|endofdoc|>"
# Rates are fractions  - 0.03 means 3% of words get mutated
NOISE_LEVELS = {
    "clean": 0.00,
    "low": 0.01,
    "medium": 0.03,
    "high": 0.05,
}
# letters used for inserts and swaps
ALPHABET = "abcdefghijklmnopqrstuvwxyz"

# Matches words that are worth mutating: 3+ chars, mostly alphabetic
WORD_RE = re.compile(r"[A-Za-z]{3,}")

# the five ways a word can be changed, picked at random for each mutated word
OPERATIONS = ["delete", "insert", "substitute", "swap", "case"]


def apply_noise(text, rate, rng):

    if rate == 0.0:
        return text

    # called once for every word the regex finds
    def mutate_match(m):

        word = m.group(0)

        # Each matching word is independently rolled against the rate
        if rng.random() >= rate:
            return word

        # Pick a random mutation for this word
        op = rng.choice(OPERATIONS)
        if op == "delete":

            # drop one letter
            i = rng.randint(0, len(word) - 1)
            return word[:i] + word[i + 1:]

        if op == "insert":

            # add a random letter somewhere
            i = rng.randint(0, len(word))
            return word[:i] + rng.choice(ALPHABET) + word[i:]

        if op == "substitute":

            # Replace one letter with a random one
            i = rng.randint(0, len(word) - 1)
            return word[:i] + rng.choice(ALPHABET) + word[i + 1:]

        if op == "swap":

            # swap two neighbouring characters
            if len(word) < 2:
                return word

            i = rng.randint(0, len(word) - 2)
            chars = list(word)
            chars[i], chars[i + 1] = chars[i + 1], chars[i]
            return "".join(chars)

        # flip the case of about half the letters
        return "".join(c.swapcase() if rng.random() < 0.5 else c for c in word)

    # run mutate_match on every matching word
    return WORD_RE.sub(mutate_match, text)


def main():

    parser = argparse.ArgumentParser(description="Add character-level noise to the NL corpus at four levels.")
    parser.add_argument("--corpus-dir", type=Path, default=Path("corpus"),
                        help="Directory containing nl_*.txt splits (default: corpus).")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed for reproducibility (default: 42).")
    parser.add_argument("--noise-amount", type=float, default=1.0,
                        help="Percentage of words to mutate, 0–100 (default: 1 = low).")
    # Only the medium files are used by the rest of the pipeline so the default skips the other
    # three levels, each level re-seeds the RNG so the files produced are the same either way
    parser.add_argument("--levels", nargs="+", default=list(NOISE_LEVELS), choices=list(NOISE_LEVELS),
                        help="Which noise levels to generate (default: all four).")
    args = parser.parse_args()

    # paths are relative to the repo root
    script_dir = Path(__file__).parent.parent
    corpus_dir = script_dir / args.corpus_dir if not args.corpus_dir.is_absolute() else args.corpus_dir

    if not corpus_dir.exists():

        print(f"ERROR: corpus directory not found: {corpus_dir}", file=sys.stderr)
        sys.exit(1)

    if not (0 <= args.noise_amount <= 100):

        print("ERROR: --noise-amount must be between 0 and 100.", file=sys.stderr)
        sys.exit(1)

    # turn the percent into a fraction
    noise_rate = args.noise_amount / 100
    # Use fixed levels unless the user passed a custom noise amount
    levels = ({"custom": noise_rate} if args.noise_amount != 1.0
              else {level: NOISE_LEVELS[level] for level in args.levels})

    all_metrics = {}

    # go through each corpus split
    for split in ["train", "val", "test"]:

        src = corpus_dir / f"nl_{split}.txt"
        if not src.exists():

            print(f"  SKIPPING {split}  - {src.name} not found")
            continue

        # Break the file into separate docs
        docs = [d.strip() for d in src.read_text(encoding="utf-8").split(SEPARATOR) if d.strip()]
        print(f"\n{split}  ({len(docs):,} docs)")
        split_metrics = {"total_docs": len(docs), "levels": {}}

        for level, rate in levels.items():

            # Re-seed the RNG for each level so runs are reproducible and independent
            rng = random.Random(args.seed)

            noisy = [apply_noise(doc, rate, rng) for doc in docs]

            # custom runs get the percent in the file name
            out_path = corpus_dir / f"nl_{split}_{level if level != 'custom' else f'{args.noise_amount:g}pct'}.txt"
            with out_path.open("w", encoding="utf-8") as f:

                for doc in noisy:

                    f.write(doc)
                    f.write(f"\n\n{SEPARATOR}\n\n")

            # count how many docs actually changed
            mutated = sum(1 for orig, nois in zip(docs, noisy) if orig != nois)
            mutated_pct = mutated / len(docs) * 100 if docs else 0
            print(f"  {level:<6}  rate={rate:.0%}  docs mutated: {mutated:,} ({mutated_pct:.1f}%)  → {out_path.name}")

            split_metrics["levels"][level] = {
                "noise_rate": rate,
                "docs_mutated": mutated,
                "docs_mutated_pct": round(mutated_pct, 2),
            }

        all_metrics[split] = split_metrics

    # add the counts to trained_tokenizers/metrics.json if that folder is there
    metrics_path = corpus_dir.parent / "trained_tokenizers" / "metrics.json"
    if metrics_path.parent.exists():

        existing = json.loads(metrics_path.read_text(encoding="utf-8")) if metrics_path.exists() else {}
        existing.setdefault("noise_nl", {})
        existing["noise_nl"].update(all_metrics)
        existing["noise_nl"]["timestamp"] = datetime.now(timezone.utc).isoformat()
        metrics_path.write_text(json.dumps(existing, indent=2), encoding="utf-8")
        print(f"\nMetrics saved to {metrics_path}")

    print("\nDone.")


if __name__ == "__main__":
    main()
