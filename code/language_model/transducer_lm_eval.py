""" Score the byte-level BPE models on text tokenized by BPE and by the transducer built from the same merges """

# the transducer has the same vocabulary and ids and follows the construction of Berglund et al so it
# should give exactly the same tokens as BPE and the same BPC, this checks that through the model
# both runs score the same documents so the difference gets a paired bootstrap over documents
# each target is scored once with --stride like in evaluate_lm.py which keeps it quick
# results go to language_model/transducer_lm_eval.json and _table.txt

import argparse
import json
import math
import random
import sys
from pathlib import Path

import torch

# let the script import from the src folder
_SRC = Path(__file__).resolve().parent.parent
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from language_model.evaluate_lm import evaluate_checkpoint
from automata.transducer_eval import (load_byte_level_bpe, extract_byte_rules, make_bytes_to_id, build_dfa,
                                      build_transducer, to_array_transducer, encode_with_array_transducer)
from experiment_config import DOMAINS, TEST_FILES

# used to turn nats into bits
LN2 = math.log(2)


class TransducerEncoder:
    """ The same GPT-4 pre-split as byte-level BPE then the array transducer on each chunk """

    def __init__(self, tok_dir, domain):

        # Build the token DFA and the transducer from the BPE merges
        tok = load_byte_level_bpe(tok_dir, domain)
        dfa, _ = build_dfa(extract_byte_rules(tok))
        transducer, _ = build_transducer(dfa)
        self.array_t, _ = to_array_transducer(transducer, make_bytes_to_id(tok))
        self.pattern = tok.compiled_pattern

    # pre split the text then run the transducer on each chunk
    def encode(self, text):

        return encode_with_array_transducer(self.array_t, self.pattern.findall(text))


def paired_bpc(a, b, n_boot, seed):
    """ BPC of b minus BPC of a over the same documents with a bootstrap over documents """

    # BPC = total nats / (ln 2 x total characters) like in lm_significance.py
    # the last document gets dropped when the character cap cut it short
    pa = a["per_document"]
    pb = b["per_document"]
    n = pa["n_docs"]
    if not pa["last_doc_complete"]:
        n -= 1

    # per document nats and character counts
    na = pa["nats"][:n]
    nb = pb["nats"][:n]
    ch = pa["n_chars"][:n]

    # bpc difference for a chosen set of documents
    def diff(idx):

        return (sum(nb[i] for i in idx) - sum(na[i] for i in idx)) / (LN2 * sum(ch[i] for i in idx))

    # resample the documents n_boot times
    rng = random.Random(seed)
    boots = []
    for _ in range(n_boot):

        idx = [rng.randrange(n) for _ in range(n)]
        boots.append(diff(idx))

    # sorted so we can read off the 95 percent interval
    boots.sort()

    # how many documents got the same number of tokens both ways
    same = 0
    for x, y in zip(pa["n_tokens"][:n], pb["n_tokens"][:n]):

        if x == y:
            same += 1

    return {"n_docs": n, "difference": round(diff(range(n)), 6),
            "ci95": [round(boots[int(0.025 * n_boot)], 6), round(boots[int(0.975 * n_boot) - 1], 6)],
            "docs_tokenized_identically": same}


def check_tokens(args):
    """ Compare the token ids of BPE and the transducer on the text the models are scored on """

    tok_dir = _SRC / args.tokenizer_dir
    results = {}
    for domain in args.domain:

        corpus_file = _SRC / args.corpus_dir / TEST_FILES[domain]
        if not corpus_file.exists():

            print(f"  SKIP {domain}: test file not found")
            continue

        # the same first max_chars characters evaluate_lm.py reads
        with open(corpus_file, encoding="utf-8") as f:
            text = f.read(args.max_chars)

        enc = TransducerEncoder(tok_dir, domain)
        tok = load_byte_level_bpe(tok_dir, domain)

        # both split the text the same way so checking every chunk covers any document split as well
        n_chunks = 0
        n_diff = 0
        n_tokens = 0
        for chunk in tok.compiled_pattern.findall(text):

            data = chunk.encode("utf-8")
            bpe_ids = tok._encode_chunk(data)
            n_chunks += 1
            n_tokens += len(bpe_ids)
            if encode_with_array_transducer(enc.array_t, [chunk]) != bpe_ids:
                n_diff += 1

        results[domain] = {"chars": len(text), "chunks": n_chunks, "bpe_tokens": n_tokens,
                           "chunks_different": n_diff, "identical": n_diff == 0}
        print(f"  {domain:<11} {len(text):,} chars  {n_chunks:,} chunks  {n_tokens:,} tokens  "
              f"different chunks {n_diff}  identical={n_diff == 0}")

    # saved next to the GPU results so it doesnt overwrite them
    out_dir = _SRC / args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "transducer_lm_tokens.json").write_text(json.dumps({"args": vars(args), "results": results}, indent=2),
                                                       encoding="utf-8")
    print(f"Saved {out_dir / 'transducer_lm_tokens.json'}")


def main():

    parser = argparse.ArgumentParser(description="Score the byte-level BPE models on transducer-tokenized text.")
    parser.add_argument("--domain", nargs="+", default=DOMAINS, choices=DOMAINS)
    parser.add_argument("--corpus-dir", default="corpus")
    parser.add_argument("--tokenizer-dir", default="trained_tokenizers")
    parser.add_argument("--checkpoint-dir", default="language_model/checkpoints")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--max-chars", type=int, default=10_000_000)
    parser.add_argument("--stride", type=int, default=128)
    parser.add_argument("--n-boot", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", default="language_model")
    parser.add_argument("--tokens-only", action="store_true",
                        help="Only check on the CPU that the transducer gives the same token ids as BPE on the text the "
                             "models are scored on. If every chunk matches the two runs are the same input to the model.")
    args = parser.parse_args()

    if args.tokens_only:

        check_tokens(args)
        return

    # use the gpu if there is one
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok_dir = _SRC / args.tokenizer_dir
    results = {}

    # loop over each domain
    for domain in args.domain:

        # Only the byte level BPE model is used here
        ckpt = _SRC / args.checkpoint_dir / domain / "byte_level_bpe" / "best.pt"
        corpus_file = _SRC / args.corpus_dir / TEST_FILES[domain]
        if not ckpt.exists() or not corpus_file.exists():

            print(f"  SKIP {domain}: checkpoint or test file not found")
            continue

        print(f"\n=== {domain} ===")

        # once with the normal BPE tokens and once with the transducer tokens
        bpe = evaluate_checkpoint(ckpt, corpus_file, tok_dir, device, args.batch_size, args.max_chars,
                                  per_document=True, stride=args.stride)
        trans = evaluate_checkpoint(ckpt, corpus_file, tok_dir, device, args.batch_size, args.max_chars,
                                    per_document=True, stride=args.stride,
                                    tokenizer=TransducerEncoder(tok_dir, domain))

        # compare the two runs document by document
        test = paired_bpc(bpe, trans, args.n_boot, args.seed)
        results[domain] = {
            "bpe_bpc": bpe["bits_per_char"], "transducer_bpc": trans["bits_per_char"],
            "bpe_tokens_per_char": bpe["tokens_per_char"], "transducer_tokens_per_char": trans["tokens_per_char"],
            "bpe_top1": bpe["top1_accuracy"], "transducer_top1": trans["top1_accuracy"],
            "paired": test,
        }
        print(f"  BPE {bpe['bits_per_char']:.4f}  transducer {trans['bits_per_char']:.4f}  "
              f"difference {test['difference']:+.4f} [{test['ci95'][0]:+.4f}, {test['ci95'][1]:+.4f}]")

    # text table
    lines = [f"{'Domain':<12}{'BPE BPC':>10}{'Trans. BPC':>12}{'Diff.':>10}{'95% CI':>22}{'Tok/char B/T':>16}"]
    # One row per domain
    for d, r in results.items():

        p = r["paired"]
        ci = f"[{p['ci95'][0]:+.4f}, {p['ci95'][1]:+.4f}]"
        lines.append(f"{d:<12}{r['bpe_bpc']:>10.4f}{r['transducer_bpc']:>12.4f}{p['difference']:>+10.4f}{ci:>22}"
                     f"{r['bpe_tokens_per_char']:>8.4f}/{r['transducer_tokens_per_char']:.4f}")

    table = "\n".join(lines)

    # save the json and the table
    out_dir = _SRC / args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "transducer_lm_eval.json").write_text(json.dumps({"args": vars(args), "results": results}, indent=2),
                                                     encoding="utf-8")
    (out_dir / "transducer_lm_eval_table.txt").write_text(table + "\n", encoding="utf-8")

    print("\n" + table)


if __name__ == "__main__":
    main()
