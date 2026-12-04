# Measures how much a tokenizer's own segmentation changes between the clean and
# character-noised versions of the same text - independent of what any language model
# then does with that segmentation. Complements robustness_delta.py --source lm (which
# measures the LM's performance drop) by isolating whether instability comes from the
# tokenizer itself or from the model.
#
# Clean and noisy corpus files are document-aligned via the same "<|endofdoc|>" separator
# augmentation/noise_nl.py and noise_code.py both write. Pairing must happen at the
# document level, not the line level: noise_code.py's insert_comments() adds whole new
# lines within a document, so clean/noisy line COUNTS diverge (confirmed: 3,621,319 vs
# 3,743,961 lines for the code test split) even though document counts stay 1:1.

import argparse
import json
import sys
from pathlib import Path

# let the script import from the src folder
_SRC = Path(__file__).resolve().parent.parent
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from evaluation.tokenizer_eval import load_tokenizer_handle, TOKENIZERS, _levenshtein, _TokenizerHandle
from experiment_config import NOISE_PAIRS, TEST_FILES

SEPARATOR = "<|endofdoc|>"


def load_transducer_handle(domain, tok_dir):
    """ The automata based tokenizer built from this domains byte level BPE merges """

    # same GPT-4 pre-split so its stability under noise can be compared with the BPE it copies (RQ4)
    from automata.transducer_eval import (load_byte_level_bpe, extract_byte_rules, make_bytes_to_id, build_dfa,
                                          build_transducer, to_array_transducer, encode_with_array_transducer)
    # load the BPE and turn its merges into the token DFA and then the transducer
    tok = load_byte_level_bpe(tok_dir, domain)
    dfa, _ = build_dfa(extract_byte_rules(tok))
    transducer, _ = build_transducer(dfa)
    array_t, _ = to_array_transducer(transducer, make_bytes_to_id(tok))

    # wrap it so it looks like the other tokenizers
    return _TokenizerHandle(lambda t: encode_with_array_transducer(array_t, tok.compiled_pattern.findall(t)),
                            tok.decode, len(tok.vocab), unk_id=None,
                            token_bytes_fn=lambda i: tok.vocab.get(i), byte_lossless=True)


def compare_segmentation(handle, clean_docs, noisy_docs, max_docs, max_doc_chars):
    """ Compare the tokens of each clean and noisy document pair """

    # gives how often the segmentation changed at all and by how much (edit distance over token ids)
    # Documents are truncated to max_doc_chars (same cut on both sides) before encoding - edit distance
    # is O(n*m), and code documents in particular can be very long.
    # running totals across all the doc pairs
    n_compared = 0
    n_changed = 0
    total_token_edit_rate = 0.0
    total_token_count_delta = 0.0

    for clean_doc, noisy_doc in zip(clean_docs, noisy_docs):

        if not clean_doc.strip():
            continue
        if n_compared >= max_docs:  # stop once weve done enough docs
            break

        # Encode the same cut of both versions
        clean_ids = handle.encode(clean_doc[:max_doc_chars])
        noisy_ids = handle.encode(noisy_doc[:max_doc_chars])
        n_compared += 1

        if clean_ids == noisy_ids:
            continue  # identical segmentation - the (rare) unmutated doc, or a mutation the tokenizer absorbed

        n_changed += 1
        # treat token ids as a string of single "characters" so the same Levenshtein
        # helper measures edit distance over token sequences instead of characters
        edit_dist = _levenshtein(
            "".join(chr(t) for t in clean_ids),
            "".join(chr(t) for t in noisy_ids),
        )
        # normalise by the longer sequence
        longest = max(len(clean_ids), len(noisy_ids))
        total_token_edit_rate += edit_dist / longest if longest else 0.0
        total_token_count_delta += abs(len(noisy_ids) - len(clean_ids))  # how many extra or fewer tokens

    if n_compared == 0:
        return {"status": "skipped", "reason": "no comparable documents"}

    # Averages over the compared docs
    return {
        "status": "ok",
        "n_docs_compared": n_compared,
        "pct_docs_resegmented": round(n_changed / n_compared * 100, 4),
        "mean_token_edit_rate_on_changed_docs": round(total_token_edit_rate / n_changed, 6) if n_changed else 0.0,
        "mean_abs_token_count_delta": round(total_token_count_delta / n_compared, 6),
    }


def main():

    parser = argparse.ArgumentParser(description="Measure tokenizer segmentation stability under character-level noise (CPU-only).")
    parser.add_argument("--tokenizer", nargs="+", default=TOKENIZERS, choices=TOKENIZERS + ["transducer"])
    parser.add_argument("--output-name", default="tokenizer_noise_robustness",
                        help="Base name of the result files in language_model/. Use a different name when adding "
                             "the transducer, so the four-tokenizer results behind the report's figure are kept.")
    parser.add_argument("--corpus-dir", default="corpus")
    parser.add_argument("--tokenizer-dir", default="trained_tokenizers")
    parser.add_argument("--max-docs", type=int, default=500,
                        help="Cap documents compared per (domain, tokenizer) for speed.")
    parser.add_argument("--max-doc-chars", type=int, default=800,
                        help="Truncate each document to this many chars before encoding - edit distance is "
                             "O(n*m) in token count, and byte-level tokenizers can produce thousands of "
                             "tokens for a few thousand characters of verbose code, so keep this modest.")
    args = parser.parse_args()

    # paths are relative to the src folder
    src_dir = Path(__file__).resolve().parent.parent
    corpus_dir = src_dir / args.corpus_dir
    tok_dir = src_dir / args.tokenizer_dir

    results = {}
    # loop over each clean and noisy domain pair
    for clean_domain, noisy_domain, label in NOISE_PAIRS:

        clean_path = corpus_dir / TEST_FILES[clean_domain]
        noisy_path = corpus_dir / TEST_FILES[noisy_domain]
        if not clean_path.exists() or not noisy_path.exists():

            print(f"  SKIP {label}: corpus file(s) not found")
            continue

        # split both files into documents
        clean_docs = [d.strip() for d in clean_path.read_text(encoding="utf-8").split(SEPARATOR) if d.strip()]
        noisy_docs = [d.strip() for d in noisy_path.read_text(encoding="utf-8").split(SEPARATOR) if d.strip()]

        print(f"\n{label}  ({len(clean_docs):,} clean docs, {len(noisy_docs):,} noisy docs)")
        if len(clean_docs) != len(noisy_docs):
            print(f"  WARNING: document counts differ - pairing by position may drift near the end", file=sys.stderr)

        results[label] = {}
        # Run every tokenizer on this pair
        for tok_name in args.tokenizer:

            try:
                if tok_name == "transducer":
                    handle = load_transducer_handle(clean_domain, tok_dir)
                else:
                    handle = load_tokenizer_handle(tok_name, clean_domain, tok_dir)

                stats = compare_segmentation(handle, clean_docs, noisy_docs, args.max_docs, args.max_doc_chars)
                results[label][tok_name] = stats

                if stats["status"] == "ok":
                    print(f"  {tok_name:<16}  {stats['pct_docs_resegmented']:.2f}% docs resegmented"
                          f"  (mean edit rate {stats['mean_token_edit_rate_on_changed_docs']:.4f})")
                else:
                    print(f"  {tok_name:<16}  {stats['status']}")

            except Exception as exc:
                print(f"  {tok_name:<16}  ERROR: {exc}", file=sys.stderr)
                results[label][tok_name] = {"status": "error", "error": str(exc)}

    # save the raw results as json
    out_dir = src_dir / "language_model"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"{args.output_name}.json").write_text(json.dumps(results, indent=2), encoding="utf-8")

    # text table
    col_w = 18
    header = (
        f"{'Tokenizer':<{col_w}}  {'Docs':>7}  {'%Resegmented':>13}"
        f"  {'MeanEditRate':>13}  {'MeanTokΔ':>9}"
    )
    sep = "-" * len(header)
    lines = []

    # One block per domain pair
    for label, tok_results in results.items():

        lines += [f"\n{label}", sep, header, sep]

        for tok, r in sorted(tok_results.items()):

            # cant print numbers for a failed run
            if r.get("status") != "ok":

                lines.append(f"  {tok:<{col_w-2}}  {r.get('status', 'error'):>7}")
                continue

            lines.append(
                f"  {tok:<{col_w-2}}"
                f"  {r['n_docs_compared']:>7}"
                f"  {r['pct_docs_resegmented']:>12.2f}%"
                f"  {r['mean_token_edit_rate_on_changed_docs']:>13.4f}"
                f"  {r['mean_abs_token_count_delta']:>9.4f}"
            )

        lines.append(sep)

    # save the table as well as printing it
    table = "\n".join(lines)
    (out_dir / f"{args.output_name}_table.txt").write_text(table, encoding="utf-8")

    print(table)
    print(f"\nResults saved to {out_dir}/{args.output_name}.json")
    print(f"Table saved to   {out_dir}/{args.output_name}_table.txt")


if __name__ == "__main__":
    main()
