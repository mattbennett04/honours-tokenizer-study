# Verifies that rebuilt tokenizers + corpus reproduce the originals the LM checkpoints were
# trained on.
#
# For each (domain, tokenizer): check the tokenizer's vocab size matches the checkpoint's, then
# rebuild the exact validation split train_lm.py used (first --max-chars chars of the train file,
# contiguous 90/10 split with a context_len gap) and compare the checkpoint's loss on it with its
# saved val_loss. Uses non-overlapping windows over the val region, an unbiased and much faster
# estimate of train_lm.py's stride-1 mean (expect ~0.1% estimator noise).
#
# A match (default tolerance 3%) means the tokenizer is identical to the original in practice;
# a wrong tokenizer gives a loss that's off by a large factor, not a few percent.
#
#   python3 scripts/wordpiece_recovery/verify_tokenizers.py
#   python3 scripts/wordpiece_recovery/verify_tokenizers.py --domain code --tokenizer wordpiece

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

# let the script import from the src folder
SRC = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(SRC))

import torch

DOMAINS = ["nl", "code", "noisy_nl", "noisy_code", "mixed"]
TOKENIZERS = ["byte_level_bpe", "wordpiece", "unigram", "word_level"]


def tokenize(job):
    """ Tokenize the training text for one domain and tokenizer and cache the ids """

    domain, tok_name, tok_dir, max_chars, cache_dir = job
    from language_model.train_lm import load_tokenizer
    from experiment_config import TRAIN_FILES as CORPUS_TRAIN_FILES
    out = Path(cache_dir) / f"{domain}_{tok_name}.pt"
    tok, vocab = load_tokenizer(tok_name, domain, Path(tok_dir))

    # read only what's needed - same chars as read_text()[:max_chars] (both use universal newlines)
    with open(SRC / "corpus" / CORPUS_TRAIN_FILES[domain], encoding="utf-8") as f:
        text = f.read(max_chars)

    # encode it and save the ids to the cache
    ids = torch.tensor(tok.encode(text), dtype=torch.long)
    torch.save({"ids": ids, "vocab": vocab}, out)

    return domain, tok_name, len(ids)


def main():

    parser = argparse.ArgumentParser(description="Verify rebuilt tokenizers against LM checkpoint val losses (GPU).")
    parser.add_argument("--domain", nargs="+", default=DOMAINS, choices=DOMAINS)
    parser.add_argument("--tokenizer", nargs="+", default=TOKENIZERS, choices=TOKENIZERS)
    parser.add_argument("--tokenizer-dir", default=str(SRC / "trained_tokenizers"))
    parser.add_argument("--cache-dir", default="/tmp/verify_ids",
                        help="Where tokenized train ids are cached (recover_wordpiece_ids.py reuses them).")
    parser.add_argument("--max-chars", type=int, default=10_000_000, help="Must match training (10M).")
    parser.add_argument("--workers", type=int, default=10,
                        help="Parallel tokenization processes - keep modest, each holds a 10M-char corpus slice.")
    parser.add_argument("--tolerance", type=float, default=0.03, help="Max relative val-loss difference.")
    args = parser.parse_args()

    # Tokenize every domain and tokenizer pair in parallel
    Path(args.cache_dir).mkdir(parents=True, exist_ok=True)
    jobs = [(d, t, args.tokenizer_dir, args.max_chars, args.cache_dir) for d in args.domain for t in args.tokenizer]
    with ProcessPoolExecutor(max_workers=args.workers) as ex:

        for d, t, n in ex.map(tokenize, jobs):
            print(f"tokenized {d}/{t}: {n:,} tokens", flush=True)

    from language_model.model import GPT, GPTConfig
    results = {}
    # check each checkpoint against its tokenizer
    for d, t, *_ in jobs:

        ckpt = torch.load(SRC / "language_model/checkpoints" / d / t / "best.pt", map_location="cuda", weights_only=False)
        cfg = ckpt["cfg"] if isinstance(ckpt["cfg"], GPTConfig) else GPTConfig(**ckpt["cfg"])
        cached = torch.load(Path(args.cache_dir) / f"{d}_{t}.pt")
        ids, vocab = cached["ids"], cached["vocab"]

        row = {"ckpt_vocab": cfg.vocab_size, "tok_vocab": vocab, "saved_val_loss": round(ckpt["val_loss"], 4)}
        # wrong vocab size means its the wrong tokenizer
        if vocab != cfg.vocab_size or ids.max().item() >= cfg.vocab_size:
            row["status"] = "VOCAB MISMATCH"
        else:

            model = GPT(cfg).cuda().eval()
            model.load_state_dict(ckpt["model_state"])

            # the val windows train_lm.py used - last 10% after a context length gap
            L = cfg.context_len
            val = ids[int(0.9 * len(ids)) + L:]
            n = (len(val) - 1) // L
            x_all, y_all = val[: n * L].view(n, L), val[1: n * L + 1].view(n, L)

            total = 0.0
            with torch.no_grad():

                # average the loss over the val windows in batches
                for i in range(0, len(x_all), 128):

                    _, loss = model(x_all[i:i+128].cuda(), y_all[i:i+128].cuda())
                    total += loss.item() * len(x_all[i:i+128])

            val_loss = total / len(x_all)
            # relative difference from the saved loss
            diff = abs(val_loss - ckpt["val_loss"]) / ckpt["val_loss"]
            row.update({"recomputed_val_loss": round(val_loss, 4), "rel_diff_pct": round(diff * 100, 2),
                        "status": "OK" if diff < args.tolerance else "LOSS MISMATCH"})
            del model

        results[f"{d}/{t}"] = row
        print(f"{d:<11} {t:<15} {row}", flush=True)

    # list anything that didnt pass
    bad = [k for k, v in results.items() if v["status"] != "OK"]
    print("\nALL OK" if not bad else f"\nFAILED: {bad}")
    if any(k.endswith("/wordpiece") for k in bad):
        print("wordpiece LOSS MISMATCH with a matching vocab size = permuted ## ids -> run recover_wordpiece_ids.py")


if __name__ == "__main__":
    main()
