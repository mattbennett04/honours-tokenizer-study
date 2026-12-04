""" Cross-domain evaluation for RQ3, each model is scored on the test file of another domain """

# evaluate_lm.py only scores a model on its own domain
# here eg the NL models get scored on code and the code models on NL, each with its own tokenizer
# the table shows BPC, BPC without UNK targets and the share of characters behind UNK
# next to the BPC of the model trained on the test domain itself from results.json
#
# it also does noise robustness the usual way with one model on clean and noisy text
# --pairs nl:noisy_nl code:noisy_code scores the clean models on the noisy files
# and own test is the same model on its own clean test file so change is the cost of the noise
#
# results go to <output-dir>/cross_domain.json and cross_domain_table.txt

import argparse
import json
import sys
from pathlib import Path

import torch

# let the script import from the src folder
_SRC = Path(__file__).resolve().parent.parent
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from language_model.evaluate_lm import evaluate_checkpoint
from experiment_config import DOMAINS, GRID_TOKENIZERS, LM_TOKENIZERS, TEST_FILES


def parse_pair(text):
    """ Turn train:test into a pair of domains for argparse """

    # split on the colon
    train, test = text.split(":")
    if train not in DOMAINS or test not in DOMAINS:
        raise argparse.ArgumentTypeError(f"unknown domain in {text!r}; choose from {DOMAINS}")

    return train, test


def main():

    parser = argparse.ArgumentParser(description="Score each domain's checkpoints on another domain's test file.")
    parser.add_argument("--pairs", nargs="+", type=parse_pair, default=[("nl", "code"), ("code", "nl")],
                        help="train:test domain pairs, e.g. nl:code code:nl")
    parser.add_argument("--tokenizer", nargs="+", default=GRID_TOKENIZERS, choices=LM_TOKENIZERS)
    parser.add_argument("--corpus-dir", default="corpus")
    parser.add_argument("--tokenizer-dir", default="trained_tokenizers")
    parser.add_argument("--checkpoint-dir", default="language_model/checkpoints")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-chars", type=int, default=0,
                        help="Same meaning as in evaluate_lm.py; use 10000000 to match the main results.")
    parser.add_argument("--stride", type=int, default=0, help="Same meaning as in evaluate_lm.py.")
    parser.add_argument("--in-domain-results", default="language_model/results.json",
                        help="results.json from evaluate_lm.py with the same --max-chars and --stride, for the in-domain column.")
    parser.add_argument("--output-dir", default="language_model")
    parser.add_argument("--output-name", default="cross_domain",
                        help="Base name of the result files, e.g. noise_clean_models for the noise pairs.")
    args = parser.parse_args()

    # use the gpu if there is one
    device = "cuda" if torch.cuda.is_available() else "cpu"
    corpus_dir = _SRC / args.corpus_dir
    tok_dir = _SRC / args.tokenizer_dir
    ckpt_root = _SRC / args.checkpoint_dir

    # the normal in domain results to compare against
    ref_path = _SRC / args.in_domain_results
    in_domain = {}
    if ref_path.exists():
        in_domain = json.loads(ref_path.read_text(encoding="utf-8"))

    results = {}
    # loop over each train and test domain pair
    for train, test in args.pairs:

        pair = f"{train} -> {test}"
        corpus_file = corpus_dir / TEST_FILES[test]
        results[pair] = {}

        if not corpus_file.exists():

            print(f"  SKIP {pair}: {corpus_file.name} not found")
            continue

        print(f"\n=== {pair}  ({corpus_file.name}) ===")

        # Score each tokenizers model on this test file
        for tok_name in args.tokenizer:

            # checkpoint from the training domain
            ckpt_path = ckpt_root / train / tok_name / "best.pt"
            if not ckpt_path.exists():

                print(f"  {tok_name:<22}  no checkpoint  - skipping")
                results[pair][tok_name] = {"status": "missing"}
                continue

            print(f"  {tok_name:<22}  evaluating ...", flush=True)
            # run the full evaluation on the other domains text
            res = evaluate_checkpoint(ckpt_path, corpus_file, tok_dir, device, args.batch_size, args.max_chars,
                                      stride=args.stride)
            res["train_domain"] = train
            res["test_domain"] = test

            # the model that was trained on the test domain
            ref = in_domain.get(test, {}).get(tok_name, {})
            if ref.get("status") == "ok":
                res["in_domain_bpc"] = ref["bits_per_char"]

            # The same model on its own test file which is the baseline for a noise pair
            own = in_domain.get(train, {}).get(tok_name, {})
            if own.get("status") == "ok":
                res["own_domain_bpc"] = own["bits_per_char"]

            # Print the main numbers if it worked
            results[pair][tok_name] = res
            if res["status"] == "ok":
                print(f"    bpc={res['bits_per_char']:.4f}  bpc_excl_unk={res['bits_per_char_excl_unk']:.4f}"
                      f"  unk_chars={100 * res['unk_char_rate']:.2f}%")

    out_dir = _SRC / args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    # save the args too but with the pairs written back as train:test
    saved_args = vars(args).copy()
    saved_args["pairs"] = [f"{a}:{b}" for a, b in args.pairs]
    payload = {"args": saved_args, "results": results}
    (out_dir / f"{args.output_name}.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    # build the text table
    header = (f"{'Tokenizer':<16}  {'BPC':>8}  {'Own test':>9}  {'Change':>8}  {'In-domain':>10}  {'Change':>8}"
              f"  {'BPC noUNK':>10}  {'UNK chars':>10}")
    sep = "-" * len(header)
    lines = []

    # one block per domain pair
    for pair, tok_results in results.items():

        lines += [f"\n{pair}", sep, header, sep]

        for tok, r in tok_results.items():

            # cant print numbers for a failed run
            if r.get("status") != "ok":

                lines.append(f"  {tok:<14}  {r.get('status', 'error'):>8}")
                continue

            own = r.get("own_domain_bpc")
            ref = r.get("in_domain_bpc")

            # percent change against own test and against the in domain model
            own_change = f"{100 * (r['bits_per_char'] / own - 1):+.1f}%" if own else "-"
            ref_change = f"{100 * (r['bits_per_char'] / ref - 1):+.1f}%" if ref else "-"

            lines.append(f"  {tok:<14}  {r['bits_per_char']:>8.4f}  {own if own else float('nan'):>9.4f}  {own_change:>8}"
                         f"  {ref if ref else float('nan'):>10.4f}  {ref_change:>8}"
                         f"  {r['bits_per_char_excl_unk']:>10.4f}  {100 * r['unk_char_rate']:>9.2f}%")

        lines.append(sep)

    # save the table as well as printing it
    table = "\n".join(lines)
    (out_dir / f"{args.output_name}_table.txt").write_text(table + "\n", encoding="utf-8")

    print(table)
    print(f"\nResults saved to {out_dir}/{args.output_name}.json")


if __name__ == "__main__":
    main()
