# Adds controlled structural noise to the code corpus at four levels (clean/low/medium/high).

import argparse
import json
import random
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

# splits documents in the corpus files
SEPARATOR = "<|endofdoc|>"
NOISE_LEVELS = {
    "clean": 0.00,
    "low": 0.01,
    "medium": 0.03,
    "high": 0.05,
}

# Matches multi-character snake_case or camelCase identifiers
IDENTIFIER_RE = re.compile(r"\b([a-zA-Z_][a-zA-Z0-9_]{3,})\b")
CAMEL_RE = re.compile(r"\b([a-z]+[A-Z][a-zA-Z0-9]+)\b")

# fake comments that get dropped into code
TODO_COMMENTS = [
    "# TODO: check this",
    "# TODO: refactor",
    "# FIXME: review later",
    "# NOTE: might need updating",
]
TRAILING_PUNCT = ["...", "!", "?", "(?)", "..."]


def rename_identifiers(text, rate, rng):

    # Count how often each name shows up
    counts = {}
    for n in IDENTIFIER_RE.findall(text):
        counts[n] = counts.get(n, 0) + 1

    # Only rename identifiers that appear more than once  - single-use names are likely unique and renaming them changes meaning too drastically
    candidates = [n for n, c in counts.items() if c > 1]
    if not candidates:
        return text

    # pick how many names to rename
    n_rename = max(1, round(len(candidates) * rate))
    to_rename = rng.sample(candidates, min(n_rename, len(candidates)))

    # Shorten an identifier by removing interior vowels from each word part
    shorten = lambda part: part if len(part) <= 3 else part[0] + re.sub(r"[aeiou]", "", part[1:-1]) + part[-1]

    # swap each chosen name for its shortened version
    for old in to_rename:

        new = "_".join(shorten(p) for p in old.split("_")) if "_" in old else shorten(old)
        if new != old:
            text = re.sub(r"\b" + re.escape(old) + r"\b", new, text)

    return text


def apply_noise(text, rate, rng):

    # nothing to do for the clean level
    if rate == 0.0:
        return text

    # Token-level operations run on the full string
    text = rename_identifiers(text, rate, rng)
    # lowercase some camelCase names
    text = CAMEL_RE.sub(lambda m: m.group(0).lower() if rng.random() < rate else m.group(0), text)

    # Line-level operations need the text split first
    lines = text.splitlines()

    # whitespace noise - trailing spaces, extra indent or a blank line before
    result = []
    for line in lines:

        if line.strip() and rng.random() < rate:

            # pick one of the three whitespace changes
            op = rng.randint(0, 2)
            if op == 0:
                line = line + "  "
            elif op == 1:
                indent = len(line) - len(line.lstrip())
                line = " " * (indent + 2) + line.lstrip()
            else:
                result.append("")

        result.append(line)

    lines = result

    # insert TODO style comments above some lines
    result = []
    for line in lines:

        stripped = line.strip()
        if stripped and not stripped.startswith("#") and rng.random() < rate:

            indent = " " * (len(line) - len(line.lstrip()))
            result.append(indent + rng.choice(TODO_COMMENTS))

        result.append(line)

    lines = result

    # trailing punctuation on some comments
    result = []
    for line in lines:  # only touches lines that are comments

        if line.strip().startswith("#") and rng.random() < rate:
            line = line.rstrip() + " " + rng.choice(TRAILING_PUNCT)

        result.append(line)

    return "\n".join(result)


def main():

    parser = argparse.ArgumentParser(description="Add structural noise to the code corpus at four levels.")
    parser.add_argument("--corpus-dir", type=Path, default=Path("corpus"),
                        help="Directory containing code_*.txt splits (default: corpus).")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed for reproducibility (default: 42).")
    parser.add_argument("--noise-amount", type=float, default=1.0,
                        help="Percentage of opportunities to mutate, 0–100 (default: 1 = low).")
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

    # Go through each corpus split
    for split in ["train", "val", "test"]:

        src = corpus_dir / f"code_{split}.txt"
        if not src.exists():

            print(f"  SKIPPING {split}  - {src.name} not found")
            continue

        # break the file into separate docs
        docs = [d.strip() for d in src.read_text(encoding="utf-8").split(SEPARATOR) if d.strip()]
        print(f"\n{split}  ({len(docs):,} docs)")
        split_metrics = {"total_docs": len(docs), "levels": {}}

        for level, rate in levels.items():

            # Same seed for every level
            rng = random.Random(args.seed)

            noisy = [apply_noise(doc, rate, rng) for doc in docs]

            # custom runs get the percent in the file name
            out_path = corpus_dir / f"code_{split}_{level if level != 'custom' else f'{args.noise_amount:g}pct'}.txt"
            with out_path.open("w", encoding="utf-8") as f:

                for doc in noisy:

                    f.write(doc)
                    f.write(f"\n\n{SEPARATOR}\n\n")

            # Count how many docs actually changed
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
        existing.setdefault("noise_code", {})
        existing["noise_code"].update(all_metrics)
        existing["noise_code"]["timestamp"] = datetime.now(timezone.utc).isoformat()
        metrics_path.write_text(json.dumps(existing, indent=2), encoding="utf-8")
        print(f"\nMetrics saved to {metrics_path}")

    print("\nDone.")


if __name__ == "__main__":
    main()
