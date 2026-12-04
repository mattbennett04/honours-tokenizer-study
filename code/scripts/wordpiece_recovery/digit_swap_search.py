# Final-stage fix for recover_wordpiece_ids.py: local search over the ids of the "##0".."##9"
# continuation tokens. Digits are nearly interchangeable from context, so likelihood ascent can
# leave two of them swapped (on 2026-09-14 noisy_code had ##2 <-> ##5 swapped: val loss 1.8382
# before, 1.8339 after, saved 1.8330).
#
# Repeatedly applies the pairwise swap that most lowers loss on a TRAIN-region sample until no
# swap helps, then reports val-region loss vs the checkpoint's saved val_loss.
#
#   python3 scripts/wordpiece_recovery/digit_swap_search.py noisy_code \
#       trained_tokenizers/noisy_code/wordpiece.json /tmp/wp_swapped/noisy_code/wordpiece.json

import argparse
import json
import sys
from pathlib import Path

import torch

# let the script import from the src folder
SRC = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(SRC))

from tokenizers import Tokenizer
from language_model.model import GPT
from experiment_config import TRAIN_FILES as CORPUS_TRAIN_FILES


def windows(t, L):

    # non overlapping input and target windows of length L
    n = (len(t) - 1) // L
    return t[: n * L].view(n, L), t[1: n * L + 1].view(n, L)


def main():

    parser = argparse.ArgumentParser(description="Pairwise swap search over ##0-##9 wordpiece ids (GPU).")
    parser.add_argument("domain", choices=["nl", "code", "noisy_nl", "noisy_code", "mixed"])
    parser.add_argument("tokenizer_in", type=Path)
    parser.add_argument("tokenizer_out", type=Path)
    parser.add_argument("--fit-tokens", type=int, default=3_000_000)
    args = parser.parse_args()

    # Find the ids of the digit continuation tokens
    spec = json.loads(args.tokenizer_in.read_text(encoding="utf-8"))
    vocab = spec["model"]["vocab"]
    V = len(vocab)
    digits = [f"##{d}" for d in range(10) if f"##{d}" in vocab]
    digit_ids = [vocab[t] for t in digits]

    # load the trained model for this domain
    ck = torch.load(SRC / f"language_model/checkpoints/{args.domain}/wordpiece/best.pt", map_location="cuda", weights_only=False)
    model = GPT(ck["cfg"]).cuda().eval()
    model.load_state_dict(ck["model_state"])
    L = ck["cfg"].context_len

    # same 10M chars and 90/10 split as training
    with open(SRC / "corpus" / CORPUS_TRAIN_FILES[args.domain], encoding="utf-8") as f:
        ids = torch.tensor(Tokenizer.from_str(json.dumps(spec)).encode(f.read(10_000_000)).ids)

    split = int(0.9 * len(ids))
    train_ids, val_ids = ids[:min(split, args.fit_tokens)], ids[split + L:]

    # only windows containing a digit token can change loss under a digit permutation
    x, y = windows(train_ids, L)
    dmask = torch.zeros(V, dtype=torch.bool)
    dmask[digit_ids] = True
    keep = dmask[x].any(1) | dmask[y].any(1)
    xt, yt = x[keep].cuda(), y[keep].cuda()
    xv, yv = (t.cuda() for t in windows(val_ids, L))

    @torch.no_grad()
    def loss(xs, ys, remap):

        tot = 0.0
        for i in range(0, len(xs), 256):

            _, l = model(remap[xs[i:i+256]], remap[ys[i:i+256]])
            tot += l.item() * len(xs[i:i+256])

        return tot / len(xs)

    # start with no swaps
    remap = torch.arange(V, device="cuda")
    best = loss(xt, yt, remap)
    print(f"{args.domain}: {len(digits)} digit tokens, {len(xt)} train windows with digits; start train loss {best:.5f}")

    # keep taking the best swap until none helps
    while True:

        cand = None
        # try every pair of digit tokens
        for a in range(len(digit_ids)):

            for b in range(a + 1, len(digit_ids)):

                # copy with just this pair swapped
                r = remap.clone()
                r[digit_ids[a]], r[digit_ids[b]] = remap[digit_ids[b]], remap[digit_ids[a]]
                l = loss(xt, yt, r)
                # keep the swap that lowers loss the most
                if l < best - 1e-6 and (cand is None or l < cand[0]):
                    cand = (l, r, digits[a], digits[b])

        if cand is None:
            break

        best, remap = cand[0], cand[1]
        print(f"  swap {cand[2]} <-> {cand[3]}: train loss {best:.5f}")

    # Check the val loss with and without the swaps
    identity = torch.arange(V, device="cuda")
    print(f"val loss before {loss(xv, yv, identity):.4f}  after {loss(xv, yv, remap):.4f}  (saved {ck['val_loss']:.4f})")

    # save the tokenizer with the swapped ids
    remap_cpu = remap.cpu()
    spec["model"]["vocab"] = {t: int(remap_cpu[i]) for t, i in vocab.items()}
    args.tokenizer_out.parent.mkdir(parents=True, exist_ok=True)
    args.tokenizer_out.write_text(json.dumps(spec, ensure_ascii=False, indent=2), encoding="utf-8")
    print("wrote", args.tokenizer_out)


if __name__ == "__main__":
    main()
