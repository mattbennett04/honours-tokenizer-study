# Cleans raw NL text files and writes train/val/test corpus splits.

import argparse
import hashlib
import random
import re
import sys
from pathlib import Path

def clean_natural_language(text):
    """ Clean scraped text while keeping normal sentence structure """

    # replace any bad characters
    text = text.encode("utf-8", errors="replace").decode("utf-8")

    # Wikipedia articles are cut off at the first appendix section
    #  - references and navigation links are not useful training data
    stop_pattern = re.compile(
        r"\n(References|See also|External links|Further reading|Notes|Bibliography|Footnotes)\s*\n",
        re.IGNORECASE,
    )

    # cut at the first appendix heading if there is one
    match = stop_pattern.search(text)
    if match:
        text = text[:match.start()]

    # Strip URLs, citation markers like [1], and [edit] links added by Wikipedia
    text = re.sub(r"http\S+|www\S+", "", text)
    text = re.sub(r"\[[^\]]{0,30}\]", "", text)
    text = re.sub(r"\[\s*edit\s*\]", "", text, flags=re.IGNORECASE)
    text = re.sub(r"^\s*[-•]\s+", "", text, flags=re.MULTILINE)

    # no space before closing punctuation or after an opening bracket
    text = re.sub(r"\s+([,.:;!?)\]])", r"\1", text)
    text = re.sub(r"([\[(])\s+", r"\1", text)

    # tabs become single spaces
    text = re.sub(r"\t+", " ", text)

    # Go through line by line and keep the useful ones
    lines = []

    for line in text.splitlines():

        line = line.strip()

        if len(line) <= 1:  # skip empty or one char lines
            continue

        # drop lines with no real word in them
        if not re.search(r"[a-zA-Z]{3,}", line):
            continue

        lines.append(line)

    text = "\n".join(lines)

    # squash extra blank lines and spaces
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = re.sub(r" {2,}", " ", text)

    return text.strip()


def main():

    parser = argparse.ArgumentParser(description="Clean scraped natural language files and build corpus files.")
    parser.add_argument("--input-dir", type=Path, default=Path("data/raw/natural_language"),
                        help="Folder containing the raw text files.")
    parser.add_argument("--output-dir", type=Path, default=Path("clean"),
                        help="Folder where cleaned files will be written.")
    parser.add_argument("--min-length", type=int, default=200,
                        help="Skip files shorter than this after cleaning.")
    parser.add_argument("--corpus-dir", type=Path, default=Path("corpus"),
                        help="Folder where the train/val/test files will be saved.")
    args = parser.parse_args()

    # paths are relative to the repo root
    base_dir = Path(__file__).parent.parent

    input_dir = args.input_dir if args.input_dir.is_absolute() else base_dir / args.input_dir
    output_dir = args.output_dir if args.output_dir.is_absolute() else base_dir / args.output_dir
    corpus_dir = args.corpus_dir if args.corpus_dir.is_absolute() else base_dir / args.corpus_dir

    if not input_dir.exists():

        print(f"Input directory not found: {input_dir}", file=sys.stderr)
        sys.exit(1)

    # Get all the raw txt files
    files = sorted(input_dir.glob("*.txt"))

    if not files:

        print(f"No .txt files found in {input_dir}", file=sys.stderr)
        sys.exit(1)

    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Input directory : {input_dir}")
    print(f"Output directory: {output_dir}")
    print(f"Files found     : {len(files)}")
    print(f"Min length      : {args.min_length} chars\n")

    # counters for the stats at the end
    docs = []
    seen_hashes = set()

    already_clean = 0
    saved = 0
    skipped_short = 0
    skipped_dupe = 0
    total_raw_chars = 0
    total_cleaned_chars = 0

    # Already-cleaned files are loaded first so they count toward deduplication
    # and appear in the corpus splits, without being re-cleaned
    for file in files:

        out_path = output_dir / file.name
        if out_path.exists():

            cleaned_text = out_path.read_text(encoding="utf-8")
            doc_hash = hashlib.sha256(cleaned_text.encode("utf-8")).hexdigest()
            seen_hashes.add(doc_hash)
            docs.append(cleaned_text)
            total_cleaned_chars += len(cleaned_text)
            already_clean += 1

    if already_clean:
        print(f"  {already_clean} file(s) already cleaned  - skipping\n")

    # now clean the files that havent been done yet
    for file in files:

        out_path = output_dir / file.name
        if out_path.exists():
            continue

        raw_text = file.read_text(encoding="utf-8", errors="replace")
        cleaned_text = clean_natural_language(raw_text)

        total_raw_chars += len(raw_text)

        if len(cleaned_text) < args.min_length:

            # Too little text left after cleaning
            print(f"  skipped short file ({len(cleaned_text)} chars): {file.name}")
            skipped_short += 1
            continue

        doc_hash = hashlib.sha256(cleaned_text.encode("utf-8")).hexdigest()

        # exact duplicate of a document already kept
        if doc_hash in seen_hashes:

            print(f"  skipped duplicate: {file.name}")
            skipped_dupe += 1
            continue

        seen_hashes.add(doc_hash)

        # save the cleaned file
        out_path.write_text(cleaned_text, encoding="utf-8")

        docs.append(cleaned_text)
        saved += 1
        total_cleaned_chars += len(cleaned_text)

        print(f"  cleaned {file.name} ({len(raw_text):,} -> {len(cleaned_text):,} chars)")

    # averages for the stats printout
    avg_cleaned = total_cleaned_chars / len(docs) if docs else 0
    avg_raw = total_raw_chars / max(saved, 1)

    print("\nStats")
    print(f"Already clean    : {already_clean}")
    print(f"Newly saved      : {saved}")
    print(f"Skipped short    : {skipped_short}")
    print(f"Skipped duplicate: {skipped_dupe}")
    retention = total_cleaned_chars / total_raw_chars * 100 if total_raw_chars else 0
    print(f"Raw chars        : {total_raw_chars:,}")
    print(f"Clean chars      : {total_cleaned_chars:,}")
    print(f"Retention        : {retention:.1f}%")
    print(f"Avg raw length   : {avg_raw:,.0f} chars")
    print(f"Avg clean length : {avg_cleaned:,.0f} chars")
    print(f"Clean files in   : {output_dir}")

    # Fixed seed so splits are reproducible across runs
    random.seed(42)
    random.shuffle(docs)

    # work out split sizes
    n_docs = len(docs)
    n_train = int(n_docs * 0.8)
    n_val = int(n_docs * 0.1)

    # 80% train, 10% val, remaining 10% test
    splits = {
        "nl_train.txt": docs[:n_train],
        "nl_val.txt": docs[n_train:n_train + n_val],
        "nl_test.txt": docs[n_train + n_val:],
    }

    corpus_dir.mkdir(parents=True, exist_ok=True)

    print(f"\nWriting corpus files to {corpus_dir}")

    # write each split as one text file
    for filename, split_docs in splits.items():

        out_path = corpus_dir / filename

        with out_path.open("w", encoding="utf-8") as out_file:

            for doc in split_docs:

                out_file.write(doc.strip())
                out_file.write("\n\n<|endofdoc|>\n\n")  # separator between documents

        split_chars = sum(len(doc) for doc in split_docs)
        print(f"  {filename:<16} {len(split_docs):>4} docs  {split_chars:>10,} chars")


if __name__ == "__main__":
    main()
