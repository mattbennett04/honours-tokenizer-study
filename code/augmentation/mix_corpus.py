# Mixes the NL and code corpora in blocks for multi-domain tokenizer training.

import argparse
import random
import sys
from pathlib import Path

SEPARATOR = "<|endofdoc|>"


### Take documents from a list until it reaches a target num of chars ###
def sample_to_char_target(docs, target_chars):

    sampled = []
    total_chars = 0

    # keep adding docs until we hit the target
    for doc in docs:

        if total_chars >= target_chars:
            break

        sampled.append(doc)
        total_chars += len(doc)

    return sampled


def mix_split(nl_path, code_path, out_path, nl_ratio, block_size, seed):

    # code share is whatever is left over
    code_ratio = 1.0 - nl_ratio

    # load docs
    ### reads corpus file are returns list of documents ###
    # split by seperator
    nl_docs = [doc.strip() for doc in nl_path.read_text(encoding="utf-8").split(SEPARATOR) if doc.strip()]
    code_docs = [doc.strip() for doc in code_path.read_text(encoding="utf-8").split(SEPARATOR) if doc.strip()]

    if not nl_docs:
        print(f"  WARNING: no NL documents found in {nl_path}", file=sys.stderr)

    if not code_docs:
        print(f"  WARNING: no code documents found in {code_path}", file=sys.stderr)

    # shuffle courpus
    rng = random.Random(seed)
    rng.shuffle(nl_docs)
    rng.shuffle(code_docs)

    # script uses character count for ratio
    nl_chars = sum(len(doc) for doc in nl_docs)
    code_chars = sum(len(doc) for doc in code_docs)

    # Work out how much code is needed to match the requested NL/code ratio
    # If there is not enough code, use all the code and reduce the NL side
    target_code_chars = int(nl_chars * (code_ratio / nl_ratio))

    # when enough code is available, keep all NL and trim the code side
    if target_code_chars <= code_chars:

        sampled_nl = nl_docs
        sampled_code = sample_to_char_target(code_docs, target_code_chars)

    # Not enough code so cut down the NL instead
    else:

        target_nl_chars = int(code_chars * (nl_ratio / code_ratio))
        sampled_nl = sample_to_char_target(nl_docs, target_nl_chars)
        sampled_code = code_docs

    ### Mixes the NL and code in blocks based on a block size ###
    nl_blocks = [sampled_nl[i:i + block_size] for i in range(0, len(sampled_nl), block_size)]
    code_blocks = [sampled_code[i:i + block_size] for i in range(0, len(sampled_code), block_size)]

    mixed_docs = []
    # alternate one NL block then one code block
    for i in range(max(len(nl_blocks), len(code_blocks))):

        if i < len(nl_blocks):
            mixed_docs.extend(nl_blocks[i])

        if i < len(code_blocks):
            mixed_docs.extend(code_blocks[i])

    # Work out the real split after sampling
    actual_nl_chars = sum(len(doc) for doc in sampled_nl)
    actual_code_chars = sum(len(doc) for doc in sampled_code)
    total_chars = actual_nl_chars + actual_code_chars

    actual_nl_pct = actual_nl_chars / total_chars * 100 if total_chars else 0
    actual_code_pct = actual_code_chars / total_chars * 100 if total_chars else 0

    ### Writes back documents back into file ###
    with out_path.open("w", encoding="utf-8") as file:

        for doc in mixed_docs:

            file.write(doc)
            file.write(f"\n\n{SEPARATOR}\n\n")

    print(f"  {out_path.name}")
    print(f"    NL   : {len(sampled_nl):>6,} docs  {actual_nl_chars:>12,} chars  ({actual_nl_pct:.1f}%)")
    print(f"    Code : {len(sampled_code):>6,} docs  {actual_code_chars:>12,} chars  ({actual_code_pct:.1f}%)")
    print(f"    Total: {len(mixed_docs):>6,} docs  {total_chars:>12,} chars")
    print(f"    Block size: {block_size} docs per domain stretch\n")


def main():

    parser = argparse.ArgumentParser(description="Mix NL and code corpora into one mixed-domain corpus.")
    parser.add_argument("--corpus-dir", type=Path, default=Path("corpus"),
                        help="Directory containing nl_*.txt and code_*.txt files.")
    parser.add_argument("--nl-ratio", type=float, default=65,
                        help="Percentage of characters to take from natural language.")
    parser.add_argument("--block-size", type=int, default=20,
                        help="Number of documents to keep together before switching domain.")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed used when shuffling documents.")
    args = parser.parse_args()

    ### gets absolute path for output ###
    script_dir = Path(__file__).parent.parent
    corpus_dir = args.corpus_dir if args.corpus_dir.is_absolute() else script_dir / args.corpus_dir

    if not corpus_dir.exists():

        print(f"ERROR: corpus directory not found: {corpus_dir}", file=sys.stderr)
        sys.exit(1)

    if not (0 < args.nl_ratio < 100):

        print("ERROR: --nl-ratio must be between 0 and 100.", file=sys.stderr)
        sys.exit(1)

    # turn the percent into a fraction
    nl_ratio = args.nl_ratio / 100

    print(f"Corpus directory : {corpus_dir}")
    print(f"NL ratio         : {args.nl_ratio:.0f}%  /  Code ratio: {100 - args.nl_ratio:.0f}%")
    print(f"Block size       : {args.block_size} docs\n")

    # each split gets its own seed
    for split, seed in [("train", args.seed), ("val", args.seed + 1), ("test", args.seed + 2)]:

        # file names for this split
        nl_path = corpus_dir / f"nl_{split}.txt"
        code_path = corpus_dir / f"code_{split}.txt"
        nl_pct = int(args.nl_ratio)
        code_pct = 100 - nl_pct
        out_path = corpus_dir / f"mixed_{nl_pct}_{code_pct}_{split}.txt"

        # Skip the split if either input file is missing
        missing_files = [path for path in (nl_path, code_path) if not path.exists()]
        if missing_files:

            names = ", ".join(path.name for path in missing_files)
            print(f"  SKIPPING {split} - missing: {names}")
            continue

        mix_split(nl_path, code_path, out_path, nl_ratio, args.block_size, seed)

    print("Done.")


if __name__ == "__main__":
    main()
