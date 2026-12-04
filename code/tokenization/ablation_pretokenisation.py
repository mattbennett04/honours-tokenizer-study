# Pre-tokenisation ablation: separates the subword algorithm from the rest of the tokenization pipeline
#
# In the main grid each tokenizer brings its own normaliser and pre-tokeniser, so "WordPiece vs byte-level BPE"
# changes the algorithm, the pre-tokeniser, lowercasing and whitespace handling all at once. This script trains
# the two missing corners of a 2 x 2 design, on the NL and code training text, with the grid's settings
# (vocab 8000, first 250M training characters):
#
#                          lossless byte-level set-up          BERT set-up
#                          (GPT-4 regex, bytes, no normaliser) (lowercase + punctuation split)
#     BPE algorithm        byte_level_bpe       (grid)         bpe_bert             (new)
#     WordPiece algorithm  wordpiece_bytelevel  (new)          wordpiece            (grid)
#
# Then, on the CPU, it compares all four on the intrinsic metrics (compression, [UNK] rate, exact round-trip)
# and on code-syntax alignment, and writes language_model/ablation_pretokenisation.json (+ _table.txt). The
# four language models for the new tokenizers are trained separately on the GPU - see STILL_TO_DO.md.
#
# Run from code/:
#     python3 ablation_pretokenisation.py              (train + evaluate)
#     python3 ablation_pretokenisation.py --skip-train (evaluate only)

import argparse
import json
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

_SRC = Path(__file__).resolve().parent.parent
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from experiment_config import ABLATION_DOMAINS, TRAIN_FILES, TEST_FILES, TOKENIZER_LABELS
from tokenizers.byte_level_bpe import GPT4_SPLIT_PATTERN
from tokenization.train_tokenizers import _iter_text_chunks

# bpe_punct is a fifth cell outside the 2 x 2: BPE with byte-level BPE's lossless set-up plus punctuation
# splitting
CELLS = {
    "byte_level_bpe": ("BPE", "byte-level"),
    "bpe_bert": ("BPE", "BERT"),
    "wordpiece_bytelevel": ("WordPiece", "byte-level"),
    "wordpiece": ("WordPiece", "BERT"),
    "bpe_punct": ("BPE", "byte-level + punctuation split"),
}
# special tokens shared with the other hf tokenizers
SPECIALS = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"]
# the byte-level WordPiece marks a piece inside a pre-token with ▁ instead of ##. ByteLevel maps the byte #
# to the character #, so with ## the entry ### would mean both "###" at the start of a word and "#" inside one,
# and one ID would stand for two different byte strings. ▁ is not one of the 256 ByteLevel characters
CONT = "▁"
# the GPT-4 split with two changes, so every punctuation or symbol character is its own pre-token while a
# single space in front of it stays attached, as GPT-4 does for words: the optional character before a word
# may no longer be punctuation or a symbol (GPT-4 lets "(x" or ".append" be one chunk), and a run of punctuation
# is split into single characters (GPT-4 keeps "):" or "==" together)
PUNCT_SPLIT_PATTERN = (r"""'(?i:[sdmt]|ll|ve|re)|[^\r\n\p{L}\p{N}\p{P}\p{S}]?+\p{L}+|\p{N}{1,3}"""
                       r"""| ?[^\s\p{L}\p{N}][\r\n]*|\s*[\r\n]|\s+(?!\S)|\s+""")


def train_wordpiece_bytelevel(text, vocab_size, out_path):
    """ The WordPiece algorithm with byte level BPEs set up """

    # no normaliser, the same GPT-4 regex split, then every byte mapped to a printable character,
    # so the alphabet is the 256 bytes and nothing is lost
    # imported here so hugging face is only needed when training
    from tokenizers import Tokenizer, Regex, models, pre_tokenizers, trainers
    tok = Tokenizer(models.WordPiece(unk_token="[UNK]", continuing_subword_prefix=CONT,
                                     max_input_chars_per_word=10_000))
    # split with the GPT4 regex then map bytes to characters
    tok.pre_tokenizer = pre_tokenizers.Sequence([
        pre_tokenizers.Split(Regex(GPT4_SPLIT_PATTERN), behavior="isolated"),
        pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
    ])
    # min_frequency 2 and the specials match the grid's WordPiece; with only 256 bytes in the alphabet no
    # limit_alphabet is needed
    alphabet = pre_tokenizers.ByteLevel.alphabet()

    # Trains the tokenizer with a given vocab size and returns its vocab
    def train(size):

        trainer = trainers.WordPieceTrainer(vocab_size=size, min_frequency=2, special_tokens=SPECIALS,
                                            initial_alphabet=alphabet, continuing_subword_prefix=CONT)
        tok.train_from_iterator(_iter_text_chunks(text), trainer=trainer)

        return tok.get_vocab()

    # WordPiece needs the continuation form of a byte to continue a word with it, and the trainer only learns
    # the forms it sees. A missing one turns the whole word into [UNK], so every continuation byte is added to the
    # vocabulary; the trainer is run with that many fewer entries, so the total stays at vocab_size and the set-up
    # stays lossless
    vocab = train(vocab_size)
    # find any continuation bytes the trainer didnt learn
    missing = [f"{CONT}{c}" for c in alphabet if f"{CONT}{c}" not in vocab]
    if missing:

        vocab = train(vocab_size - len(missing))
        # add the missing continuation bytes at the end
        for c in alphabet:

            if f"{CONT}{c}" not in vocab:
                vocab[f"{CONT}{c}"] = len(vocab)

        # rebuild the model with the full vocab
        tok.model = models.WordPiece(vocab=vocab, unk_token="[UNK]", continuing_subword_prefix=CONT,
                                     max_input_chars_per_word=10_000)

    # save as a hugging face json file
    tok.save(str(out_path))

    return tok.get_vocab_size()


def train_bpe_bert(text, vocab_size, out_path):
    """ The BPE algorithm with WordPieces BERT set up """

    # the same normaliser (lowercase, strip accents) and pre-tokeniser (split on whitespace and every
    # punctuation character), and the same alphabet limit of 1,000 characters. </w> marks the end of a word
    # so the text can be decoded back into words
    from tokenizers import Tokenizer, decoders, models, normalizers, pre_tokenizers, trainers
    # end of word marker so words can be rebuilt
    tok = Tokenizer(models.BPE(unk_token="[UNK]", end_of_word_suffix="</w>"))
    tok.normalizer = normalizers.BertNormalizer(lowercase=True)
    tok.pre_tokenizer = pre_tokenizers.BertPreTokenizer()
    tok.decoder = decoders.BPEDecoder(suffix="</w>")
    # same settings as the grid wordpiece
    trainer = trainers.BpeTrainer(vocab_size=vocab_size, min_frequency=2, special_tokens=SPECIALS,
                                  limit_alphabet=1000, end_of_word_suffix="</w>")
    tok.train_from_iterator(_iter_text_chunks(text), trainer=trainer)
    tok.save(str(out_path))

    return tok.get_vocab_size()


def train_bpe_punct(text, vocab_size, out_path):
    """ The BPE algorithm with byte level BPEs lossless set up but splitting off every punctuation character """

    # no normaliser, the GPT-4 regex split, bytes - except that the split isolates every punctuation character
    # (PUNCT_SPLIT_PATTERN), so a merge can no longer join punctuation into pieces such as "):". Case and
    # whitespace are kept and the ByteLevel decoder joins the bytes back, so the text is rebuilt exactly. It
    # isolates the effect of punctuation splitting, which the BERT set-up changes together with lowercasing
    # and dropping whitespace
    from tokenizers import Tokenizer, Regex, decoders, models, pre_tokenizers, trainers
    # plain BPE model with no unk token
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.Sequence([
        pre_tokenizers.Split(Regex(PUNCT_SPLIT_PATTERN), behavior="isolated"),
        pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
    ])
    tok.decoder = decoders.ByteLevel()
    # the 256 byte characters are the starting alphabet, so every byte is representable and no [UNK] is
    # needed, as in the grid's byte-level BPE; the specials only keep the ids in line with the other HF files
    trainer = trainers.BpeTrainer(vocab_size=vocab_size, min_frequency=2, special_tokens=SPECIALS,
                                  initial_alphabet=pre_tokenizers.ByteLevel.alphabet())
    tok.train_from_iterator(_iter_text_chunks(text), trainer=trainer)
    tok.save(str(out_path))

    return tok.get_vocab_size()


def train_all(domains, corpus_dir, tok_dir, max_chars, vocab_size, force):

    stats = {}
    # train the new tokenizers for each domain
    for domain in domains:

        out_dir = tok_dir / domain
        out_dir.mkdir(parents=True, exist_ok=True)
        jobs = [("wordpiece_bytelevel", train_wordpiece_bytelevel), ("bpe_bert", train_bpe_bert),
                ("bpe_punct", train_bpe_punct)]

        # only the missing tokenizers are trained, so adding bpe_punct leaves the two used by the existing
        # ablation models untouched
        if not force:
            jobs = [(name, fn) for name, fn in jobs if not (out_dir / f"{name}.json").exists()]

        if not jobs:

            print(f"  {domain}: already trained (--force to retrain)")
            continue

        print(f"  {domain}: reading the first {max_chars:,} characters of {TRAIN_FILES[domain]} ...")
        # Only the first max_chars of the training text is used
        text = (corpus_dir / TRAIN_FILES[domain]).read_text(encoding="utf-8")[:max_chars]
        stats[domain] = {}
        # train each tokenizer and record its time
        for name, fn in jobs:

            t0 = time.perf_counter()
            size = fn(text, vocab_size, out_dir / f"{name}.json")
            stats[domain][name] = {"vocab_size": size, "train_seconds": round(time.perf_counter() - t0, 1)}
            print(f"    {name:<20} vocab {size:,}  {stats[domain][name]['train_seconds']:.0f} s")

    return stats


def intrinsic(domains, corpus_dir, tok_dir, eval_chars):

    # reuse the metrics code from tokenizer_eval
    from evaluation.tokenizer_eval import load_tokenizer_handle, evaluate_tokenizer
    # metrics kept for the ablation results
    keep = ["compression_rate", "fertility_tokens_per_word", "vocab_utilisation", "oov_rate",
            "detok_exact_match_rate", "detok_mean_char_error_rate", "renyi_efficiency_alpha2"]

    out = {}
    # Score all five tokenizers on the test text
    for domain in domains:

        text = (corpus_dir / TEST_FILES[domain]).read_text(encoding="utf-8")[:eval_chars]
        out[domain] = {}
        for name in CELLS:

            handle = load_tokenizer_handle(name, domain, tok_dir)
            m = evaluate_tokenizer(handle, text)
            out[domain][name] = {k: m.get(k) for k in keep}
            print(f"  {domain:<5} {name:<20} chars/token={m['compression_rate']:.3f}  "
                  f"round-trip={m['detok_exact_match_rate']:.2f}  [UNK]={m['oov_rate']}")

    return out


def code_alignment(corpus_dir, tok_dir, jsonl_path, docs_per_lang):
    """ The same syntax tree alignment as code_tokenization_eval.py on the code test documents """

    # written here instead of re-running that script so its full results file is left alone
    from evaluation import code_tokenization_eval as cte
    from evaluation.tokenizer_eval import load_tokenizer_handle
    # Work out which language each code doc is
    lang_index = cte.load_language_index(jsonl_path)
    parsers = {lang: cte.get_parser(g) for lang, g in cte.TS_GRAMMAR.items()}
    docs = cte.read_docs(corpus_dir / TEST_FILES["code"])

    # Pick up to docs_per_lang docs for each language with a grammar
    sample = defaultdict(list)
    for doc in docs:

        lang = lang_index.get(cte._text_key(doc))
        if lang in cte.TS_GRAMMAR and len(doc) <= 20_000 and len(sample[lang]) < docs_per_lang:
            sample[lang].append(doc)

    out = {}
    # score every tokenizer on the same sample
    for name in CELLS:

        handle = load_tokenizer_handle(name, "code", tok_dir)
        raw = cte.load_raw_tokenizer(name, "code", tok_dir)
        # totals for this tokenizer over all languages
        acc = cte.new_acc()
        for lang, lang_docs in sorted(sample.items()):

            for doc in lang_docs:
                cte.evaluate_doc(doc, cte.TS_GRAMMAR[lang], parsers[lang], cte.token_char_spans(name, handle, raw, doc), acc)

        # turn the totals into the final rates
        s = cte.summarise(acc)
        out[name] = {"ast_boundary_alignment": s["ast_boundary_alignment"],
                     "mean_tokens_per_identifier": s["mean_tokens_per_identifier"],
                     "identifier_fragmentation_rate": s["identifier_fragmentation_rate"]}
        print(f"  code  {name:<20} AST aligned={s['ast_boundary_alignment']:.4f}  "
              f"tokens/identifier={s['mean_tokens_per_identifier']:.2f}")

    return out


def main():

    # command line options
    parser = argparse.ArgumentParser(description="Pre-tokenisation ablation (train the 2 new tokenizers, then CPU evaluation).")
    parser.add_argument("--domain", nargs="+", default=ABLATION_DOMAINS, choices=ABLATION_DOMAINS)
    parser.add_argument("--corpus-dir", default="corpus")
    parser.add_argument("--tokenizer-dir", default="trained_tokenizers")
    parser.add_argument("--max-chars", type=int, default=250_000_000,
                        help="Training characters, the same cap the grid's NL and code tokenizers used.")
    parser.add_argument("--vocab-size", type=int, default=8000)
    parser.add_argument("--eval-chars", type=int, default=2_000_000,
                        help="Test characters for the intrinsic metrics (same as tokenizer_eval.py).")
    parser.add_argument("--docs-per-lang", type=int, default=100)
    parser.add_argument("--code-jsonl", default="data/clean/code/code_clean.jsonl")
    parser.add_argument("--skip-train", action="store_true")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    # paths are taken from the src folder
    corpus_dir, tok_dir = _SRC / args.corpus_dir, _SRC / args.tokenizer_dir
    results = {"timestamp": datetime.now(timezone.utc).isoformat(), "args": vars(args),
               "cells": {k: {"algorithm": a, "pretokenisation": p, "label": TOKENIZER_LABELS.get(k, k)}
                         for k, (a, p) in CELLS.items()}}

    # training times already recorded are kept, so --skip-train or training only a missing tokenizer does not
    # drop the times of the ones trained earlier
    old_path = _SRC / "language_model" / "ablation_pretokenisation.json"
    results["training"] = json.loads(old_path.read_text(encoding="utf-8")).get("training", {}) if old_path.exists() else {}
    # Train unless told to skip
    if not args.skip_train:

        print("Training the ablation tokenizers")
        for domain, stats in train_all(args.domain, corpus_dir, tok_dir, args.max_chars, args.vocab_size,
                                       args.force).items():
            results["training"].setdefault(domain, {}).update(stats)

    # Score every tokenizer on the test text
    print("\nIntrinsic metrics")
    results["intrinsic"] = intrinsic(args.domain, corpus_dir, tok_dir, args.eval_chars)
    # syntax alignment only makes sense for code
    if "code" in args.domain:

        print("\nCode syntax alignment")
        results["code_alignment"] = code_alignment(corpus_dir, tok_dir, _SRC / args.code_jsonl, args.docs_per_lang)

    # save all the results as json
    out_dir = _SRC / "language_model"
    (out_dir / "ablation_pretokenisation.json").write_text(json.dumps(results, indent=2), encoding="utf-8")

    # the 2 x 2 table, algorithm down the side and pre tokenisation set up along the top
    lines = ["Pre-tokenisation ablation: algorithm (rows) x pre-tokenisation set-up (columns)", ""]
    metrics = [("compression_rate", "chars/token", "{:.3f}"), ("oov_rate", "[UNK] rate", "{:.4f}"),
               ("detok_exact_match_rate", "exact round-trip", "{:.2f}"),
               ("detok_mean_char_error_rate", "char error rate", "{:.3f}")]
    pairs = (("BPE", ("byte_level_bpe", "bpe_bert")), ("WordPiece", ("wordpiece_bytelevel", "wordpiece")))

    # one block of the table per domain
    for domain, per_tok in results["intrinsic"].items():

        lines.append(f"=== {domain.upper()} ===")
        lines.append(f"{'':<14}{'metric':<20}{'byte-level':>14}{'BERT':>14}")
        # BPE row then WordPiece row
        for algo, (bl, bert) in pairs:

            for key, label, fmt in metrics:

                cell = lambda n: fmt.format(per_tok[n][key]) if per_tok[n].get(key) is not None else "-"
                lines.append(f"{algo:<14}{label:<20}{cell(bl):>14}{cell(bert):>14}")
                # Only print the algorithm name on the first line
                algo = ""

        # add the extra bpe_punct cell if it was trained
        if "bpe_punct" in per_tok:

            for key, label, fmt in metrics:

                v = per_tok["bpe_punct"].get(key)
                lines.append(f"{'BPE + punct.' if key == metrics[0][0] else '':<14}{label:<20}{fmt.format(v) if v is not None else '-':>14}")

        lines.append("")

    # code alignment table
    if results.get("code_alignment"):

        ca = results["code_alignment"]
        lines.append("=== CODE: syntax alignment ===")
        lines.append(f"{'':<14}{'metric':<20}{'byte-level':>14}{'BERT':>14}")
        for algo, (bl, bert) in pairs:

            lines.append(f"{algo:<14}{'AST aligned':<20}{ca[bl]['ast_boundary_alignment']:>14.4f}{ca[bert]['ast_boundary_alignment']:>14.4f}")
            lines.append(f"{'':<14}{'tokens/identifier':<20}{ca[bl]['mean_tokens_per_identifier']:>14.2f}{ca[bert]['mean_tokens_per_identifier']:>14.2f}")

        if "bpe_punct" in ca:

            lines.append(f"{'BPE + punct.':<14}{'AST aligned':<20}{ca['bpe_punct']['ast_boundary_alignment']:>14.4f}")
            lines.append(f"{'':<14}{'tokens/identifier':<20}{ca['bpe_punct']['mean_tokens_per_identifier']:>14.2f}")

    # save the table and print it
    table = "\n".join(lines)
    (out_dir / "ablation_pretokenisation_table.txt").write_text(table + "\n", encoding="utf-8")
    print("\n" + table)


if __name__ == "__main__":
    main()
