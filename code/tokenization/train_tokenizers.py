# Train all five tokenizers on the NL and code corpora.
# Output: trained_tokenizers/<domain>/<tokenizer>.{model,json}

import argparse
import concurrent.futures
import json
import os
import sys
import tempfile
import time
import tracemalloc
from datetime import datetime, timezone
from pathlib import Path

from experiment_config import ALL_TOKENIZERS, DOMAINS, TRAIN_FILES


def _iter_text_chunks(text, chunk_chars=1_000_000):
    """ Yield the text in ~1MB pieces cut at newlines, so no word is split across two pieces """

    start = 0
    while start < len(text):

        # take up to chunk_chars from where the last piece ended
        end = min(start + chunk_chars, len(text))
        if end < len(text):

            # move the cut back to the last newline in the piece
            newline = text.rfind("\n", start, end)
            end = newline + 1 if newline > start else end

        yield text[start:end]
        start = end


# step number, display name, what it trains with, sentinel file, saved files and install hint for each tokenizer
TRAINERS = {
    "bpe": ("1/5", "BPE", "HuggingFace/Rust", "bpe.model", "bpe.model + .vocab", ""),
    "byte_level_bpe": ("2/5", "Byte-Level BPE", "HuggingFace/Rust", "byte_level_bpe.model", "byte_level_bpe.model + .vocab", ""),
    "wordpiece": ("3/5", "WordPiece", "HuggingFace/Rust", "wordpiece.json", "wordpiece.json", "  (pip install tokenizers)"),
    "unigram": ("4/5", "Unigram", "SentencePiece/C++", "unigram.model", "unigram.model + .vocab", "  (pip install sentencepiece)"),
    "word_level": ("5/5", "WordLevel", "HuggingFace/Rust", "word_level.json", "word_level.json", "  (pip install tokenizers)"),
}


def train_one(name, text, train_file, vocab_size, output_dir):
    """ Train a single tokenizer and save it, giving back its real vocab size """

    # plain BPE from our own code
    if name == "bpe":

        from tokenizers.bpe import BasicTokenizer
        tok = BasicTokenizer()
        tok.train(text, vocab_size=vocab_size, verbose=False)
        tok.save(str(output_dir / "bpe"))
        return len(tok.vocab)

    # byte level BPE with the regex split
    if name == "byte_level_bpe":

        from tokenizers.byte_level_bpe import RegexTokenizer
        tok = RegexTokenizer()
        tok.train(text, vocab_size=vocab_size, verbose=False)
        tok.save(str(output_dir / "byte_level_bpe"))
        return len(tok.vocab)

    if name == "wordpiece":

        # WordPiece used to train on train_file directly, which ignored --max-chars and read the whole ~1GB file
        # it now trains on the same (capped) text as the other tokenizers
        from tokenizers.wordpiece import WordPieceTokenizer
        tok = WordPieceTokenizer()
        # trains on the text in 1MB pieces
        tok.train_from_iterator(_iter_text_chunks(text), vocab_size=vocab_size, limit_alphabet=1000)
        tok.save(str(output_dir / "wordpiece.json"))
        return tok._tokenizer.get_vocab_size()

    if name == "unigram":

        from tokenizers.unigram import UnigramTokenizer
        tok = UnigramTokenizer()
        # SentencePiece requires a file on disk rather than a string
        with tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=False, encoding="utf-8") as f:

            f.write(text)
            tmp_path = f.name

        try:
            tok.train(tmp_path, model_prefix=str(output_dir / "unigram"), vocab_size=vocab_size)
        finally:
            os.unlink(tmp_path)

        return tok.get_vocab_size()

    # Word-level splits on whitespace and assigns each unique word its own token
    # NOTE like WordPiece used to this trains on the whole train_file and ignores --max-chars, its left
    # unchanged because the existing word_level checkpoints were trained with exactly this tokenizer
    from tokenizers.word_level import WordLevelTokenizer
    tok = WordLevelTokenizer()
    tok.train([str(train_file)], vocab_size=vocab_size)
    tok.save(str(output_dir / "word_level.json"))
    return tok._tokenizer.get_vocab_size()


def train_all(train_file, vocab_size, output_dir, force=False, max_chars=0, tokenizers=ALL_TOKENIZERS):

    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"  Loading {train_file.name}  ({train_file.stat().st_size / 1024**2:.1f} MB)")
    # Read only as much of the training file as asked, the full files are hundreds of MB
    with open(train_file, encoding="utf-8") as f:
        text = f.read(max_chars) if max_chars > 0 else f.read()

    corpus_chars = len(text)
    print(f"  Characters: {corpus_chars:,}\n")

    # Run all five tokenizers in sequence and collect their metrics
    # --tokenizer limits which ones run eg retraining only wordpiece without touching the others
    results = {"corpus_chars": corpus_chars, "vocab_size_target": vocab_size}
    for name in ALL_TOKENIZERS:

        if name not in tokenizers:
            continue

        step, label, backend, sentinel, saved, hint = TRAINERS[name]

        # Skip if already trained unless force flag is set
        if not force and (output_dir / sentinel).exists():

            print(f"  [{step}] {label}  - already trained, skipping  (--force to retrain)")
            results[name] = {"status": "cached"}
            continue

        print(f"  [{step}] Training {'Unigram LM' if name == 'unigram' else label} ({backend})...")
        try:
            # record how long it took and how much memory it used
            tracemalloc.start()
            start = time.perf_counter()
            try:
                actual_vocab = train_one(name, text, train_file, vocab_size, output_dir)
            finally:
                elapsed = time.perf_counter() - start
                _, peak = tracemalloc.get_traced_memory()
                tracemalloc.stop()

            # it worked so save the stats
            print(f"        Saved → {output_dir}/{saved}")
            results[name] = {"status": "trained", "train_time_s": round(elapsed, 3),
                             "peak_memory_mb": round(peak / 1024 ** 2, 3), "vocab_size": actual_vocab}

        except Exception as e:
            # Dont stop the whole run if one tokenizer fails
            print(f"        SKIPPED {'Word-Level' if name == 'word_level' else label}: {e}{hint}")
            results[name] = {"status": "skipped", "reason": str(e)}

    return results


# Entry point for each parallel worker process  - one domain per process
def _train_domain(args_tuple):

    # unpack the arguments for this domain
    domain_name, train_file, vocab_size, output_dir, force, max_chars, tokenizers = args_tuple
    print(f"\n{'='*50}")
    print(f"Training on {domain_name.upper():<12} →  {output_dir}/{domain_name}/")
    print(f"{'='*50}")
    metrics = train_all(train_file, vocab_size, output_dir / domain_name, force, max_chars, tokenizers)

    return domain_name, metrics


def main():

    parser = argparse.ArgumentParser()
    parser.add_argument("--corpus-dir", type=Path, default=Path("corpus"))
    parser.add_argument("--output-dir", type=Path, default=Path("trained_tokenizers"))
    parser.add_argument("--vocab-size", type=int, default=4000)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--max-chars", type=int, default=0)
    # train on one given text file instead of the domains corpus (the GUI uses this for uploaded data)
    parser.add_argument("--corpus-file", type=Path, default=None)
    # Each domain's process trains 5 tokenizer types over its full corpus text at once -
    # with large corpora that's easy to OOM if every domain runs simultaneously.
    # Default (None) keeps the old unbounded behaviour; pass a number to cap it.
    parser.add_argument("--max-workers", type=int, default=None)
    # Optional filters - the original runs trained nl/code at --max-chars 250000000 and the other three
    # domains at 120000000 which needed a folder of symlinks before these existed
    parser.add_argument("--domain", nargs="+", default=DOMAINS, choices=DOMAINS)
    parser.add_argument("--tokenizer", nargs="+", default=ALL_TOKENIZERS, choices=ALL_TOKENIZERS)
    args = parser.parse_args()

    # Resolve paths relative to the script location if not absolute
    script_dir = Path(__file__).resolve().parent.parent
    corpus_dir = script_dir / args.corpus_dir if not args.corpus_dir.is_absolute() else args.corpus_dir
    output_dir = script_dir / args.output_dir if not args.output_dir.is_absolute() else args.output_dir

    # Each domain maps to a different training file, unless one file was given
    if args.corpus_file:
        domain_files = [(args.domain[0], args.corpus_file)]
    else:
        domain_files = [(name, corpus_dir / TRAIN_FILES[name]) for name in args.domain]

    # split into files that exist and ones that dont
    available = [(name, path) for name, path in domain_files if path.exists()]
    missing = [(name, path) for name, path in domain_files if not path.exists()]

    if not available:

        print("ERROR: no training files found.", file=sys.stderr)
        sys.exit(1)

    for name, path in missing:
        print(f"  SKIP {name}: {path.name} not found", file=sys.stderr)

    print(f"Corpus directory : {corpus_dir}")
    print(f"Output directory : {output_dir}")
    print(f"Vocab size       : {args.vocab_size}")
    print(f"Force retrain    : {args.force}")
    print(f"Domains to train : {[n for n, _ in available]}")
    print(f"Tokenizers       : {args.tokenizer}")
    # show unbounded if no limit was given
    workers_desc = args.max_workers if args.max_workers else "unbounded"
    print(f"Running {len(available)} domain(s) in parallel (max workers: {workers_desc})...\n")

    # Merge into any existing metrics file so previous results are not overwritten
    metrics_path = output_dir / "metrics.json"
    existing = json.loads(metrics_path.read_text(encoding="utf-8")) if metrics_path.exists() else {}
    existing.setdefault("train_tokenizers", {})

    # one job per domain
    work = [(name, path, args.vocab_size, output_dir, args.force, args.max_chars, args.tokenizer)
            for name, path in available]

    # Each domain trains independently so running them in parallel is safe
    all_metrics = {}
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.max_workers) as executor:

        futures = {executor.submit(_train_domain, item): item[0] for item in work}
        # collect the results as each domain finishes
        for future in concurrent.futures.as_completed(futures):

            domain_name, metrics = future.result()
            all_metrics[domain_name] = metrics

    # merge per tokenizer so retraining one tokenizer keeps the other tokenizers earlier metrics
    for domain_name, metrics in all_metrics.items():
        existing["train_tokenizers"].setdefault(domain_name, {}).update(metrics)

    # time stamp for this run
    existing["train_tokenizers"]["timestamp"] = datetime.now(timezone.utc).isoformat()

    # save the merged metrics
    output_dir.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(json.dumps(existing, indent=2), encoding="utf-8")

    trained_dirs = ", ".join(f"{output_dir}/{n}" for n, _ in available)
    print(f"\nDone. All tokenizers trained.")
    print(f"Models saved to: {trained_dirs}")
    print(f"Metrics saved to {metrics_path}")


if __name__ == "__main__":
    main()
