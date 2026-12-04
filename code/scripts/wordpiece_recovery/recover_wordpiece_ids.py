# Recovers the original token -> id assignment of the "##x" continuation tokens in a rebuilt
# wordpiece tokenizer, using the trained LM checkpoint.
#
# Why this is needed: retraining the wordpiece tokenizer with the original settings gives the
# same token SET (same size; base characters in deterministic codepoint order), but HF's
# WordPiece trainer emits the "##" continuation tokens in hash-map order, which changes on
# every run - so their ids are permuted relative to what the checkpoint was trained on.
#
# Method: coordinate ascent on log-likelihood. With the current permutation applied to the
# model input, accumulate M[s, j] = sum over positions whose target is ## token s of
# log p(original id j | context), then solve the assignment maximising sum M (Hungarian
# algorithm). Repeat until the permutation stops changing. Fitting uses only the TRAIN region of
# the first 10M chars; the held-out VAL region (same split as train_lm.py) is the check against
# the checkpoint's saved val_loss.
#
# What worked on 2026-09-14:
#   - nl, noisy_nl:   default settings (identity init, 4M fit tokens)
#   - mixed:          then a second pass with --fit-tokens 0 (whole train region)
#   - code:           --emb-init (identity init got stuck), then a --fit-tokens 0 pass
#   - noisy_code:     --emb-init --fit-tokens 0, then digit_swap_search.py (##2/##5 were swapped)
# Always confirm with evaluate_lm.py against known test results where available.
#
#   python3 scripts/wordpiece_recovery/recover_wordpiece_ids.py nl noisy_nl
#   python3 scripts/wordpiece_recovery/recover_wordpiece_ids.py code --emb-init
#   python3 scripts/wordpiece_recovery/recover_wordpiece_ids.py code --fit-tokens 0

import argparse
import json
import shutil
import sys
from pathlib import Path

import torch
from scipy.optimize import linear_sum_assignment

# let the script import from the src folder
SRC = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(SRC))

from tokenizers import Tokenizer
from language_model.model import GPT, GPTConfig
from experiment_config import TRAIN_FILES as CORPUS_TRAIN_FILES

DOMAINS = ["nl", "code", "noisy_nl", "noisy_code", "mixed"]


def windows(ids, L):

    # non overlapping input and target windows of length L
    n = (len(ids) - 1) // L
    return ids[: n * L].view(n, L), ids[1: n * L + 1].view(n, L)


def recover(domain, args):

    # load the rebuilt tokenizer json
    tok_path = Path(args.tokenizer_dir) / domain / "wordpiece.json"
    spec = json.loads(tok_path.read_text(encoding="utf-8"))
    vocab = spec["model"]["vocab"]
    V = len(vocab)
    # first id of the continuation tokens
    K = min(i for t, i in vocab.items() if t.startswith("##"))
    assert all(t.startswith("##") for t, i in vocab.items() if i >= K), "## tokens are not a contiguous id block"
    C = V - K  # how many continuation tokens there are

    # Load the trained model checkpoint
    ckpt = torch.load(SRC / "language_model/checkpoints" / domain / "wordpiece" / "best.pt",
                      map_location="cuda", weights_only=False)
    cfg = ckpt["cfg"] if isinstance(ckpt["cfg"], GPTConfig) else GPTConfig(**ckpt["cfg"])
    assert cfg.vocab_size == V, f"vocab size {V} != checkpoint {cfg.vocab_size} - wrong tokenizer, not a permutation"
    model = GPT(cfg).cuda().eval()
    model.load_state_dict(ckpt["model_state"])
    L = cfg.context_len

    # tokenize the same text the model was trained on
    with open(SRC / "corpus" / CORPUS_TRAIN_FILES[domain], encoding="utf-8") as f:
        ids = torch.tensor(Tokenizer.from_str(json.dumps(spec)).encode(f.read(args.max_chars)).ids)

    # 90 10 split like in training
    split = int(0.9 * len(ids))
    fit_end = split if args.fit_tokens <= 0 else min(split, args.fit_tokens)
    train_ids, val_ids = ids[:fit_end], ids[split + L:]

    perm = torch.arange(V)  # current id -> original id; base (non-##) ids stay fixed
    if args.emb_init:

        # context-free start: "##c" should embed near base char "c" (tied input/output weights)
        W = torch.nn.functional.normalize(model.lm_head.weight.detach().float(), dim=-1)
        inv = {i: t for t, i in vocab.items()}
        base_ids = torch.tensor([vocab.get(inv[K + r][2:], 1) for r in range(C)], device="cuda")
        S = (W[base_ids] @ W[K:].T).double().cpu().numpy()
        rows, cols = linear_sum_assignment(S, maximize=True)
        perm[K + torch.from_numpy(rows)] = K + torch.from_numpy(cols)

    print(f"\n[{domain}] V={V}  ## ids=[{K},{V}) ({C} tokens)  fit tokens={len(train_ids):,}", flush=True)
    vl = None
    # keep refitting until the ids stop moving
    for it in range(args.max_iter):

        # feed the model the remapped ids
        x_all, _ = windows(perm[train_ids], L)
        _, y_cur = windows(train_ids, L)

        # log likelihood of each original id at every position whose target is a ## token
        M = torch.zeros(C, C, dtype=torch.float64, device="cuda")
        with torch.no_grad():

            # run the model in batches of 64
            for i in range(0, len(x_all), 64):

                logits, _ = model(x_all[i:i+64].cuda())
                logp = torch.log_softmax(logits.float(), dim=-1).reshape(-1, V)
                t = y_cur[i:i+64].cuda().reshape(-1)
                mask = t >= K
                M.index_add_(0, t[mask] - K, logp[mask][:, K:].double())

        # Best one to one matching of tokens to ids
        rows, cols = linear_sum_assignment(M.cpu().numpy(), maximize=True)
        new_perm = perm.clone()
        new_perm[K + torch.from_numpy(rows)] = K + torch.from_numpy(cols)
        changed = int((new_perm != perm).sum())
        perm = new_perm

        # mean loss on the val region with the new ids
        xv, yv = windows(perm[val_ids], L)
        tot = 0.0
        with torch.no_grad():

            for i in range(0, len(xv), 128):

                _, loss = model(xv[i:i+128].cuda(), yv[i:i+128].cuda())
                tot += loss.item() * len(xv[i:i+128])

        vl = tot / len(xv)

        # ids of tokens never seen as targets are arbitrary, so "changed" can stay >0 for a few rounds
        print(f"  iter {it}: {changed} ids changed  val_loss={vl:.4f}  (saved {ckpt['val_loss']:.4f})", flush=True)
        if changed == 0:
            break

    # compare the recovered loss with the saved one
    rel = abs(vl - ckpt["val_loss"]) / ckpt["val_loss"] * 100
    ok = rel < args.tolerance_pct
    result = {"saved_val_loss": round(ckpt["val_loss"], 4), "recovered_val_loss": round(vl, 4),
              "rel_diff_pct": round(rel, 3), "status": "OK" if ok else "FAILED"}
    print(f"  -> {result}", flush=True)
    if not ok:

        print("  not saved - try --emb-init and/or --fit-tokens 0", flush=True)
        return result

    # back up the old file if were about to overwrite it
    out_path = Path(args.out_dir or args.tokenizer_dir) / domain / "wordpiece.json"
    if out_path.resolve() == tok_path.resolve():

        backup = Path(args.backup_dir) / domain / "wordpiece.json"
        backup.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(tok_path, backup)
        print(f"  backed up previous tokenizer to {backup}")

    # Write the new ids into a copy of the tokenizer
    new_spec = json.loads(json.dumps(spec))
    new_spec["model"]["vocab"] = {t: int(perm[i]) for t, i in vocab.items()}
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(new_spec, ensure_ascii=False, indent=2), encoding="utf-8")

    # end-to-end: the written file must itself encode to the permuted ids
    sample = open(SRC / "corpus" / CORPUS_TRAIN_FILES[domain], encoding="utf-8").read(200_000)
    a = torch.tensor(Tokenizer.from_file(str(out_path)).encode(sample).ids)
    b = perm[torch.tensor(Tokenizer.from_str(json.dumps(spec)).encode(sample).ids)]
    assert torch.equal(a, b), "written tokenizer does not reproduce the recovered ids"
    print(f"  wrote {out_path} (end-to-end encode check passed)", flush=True)

    return result


def main():

    parser = argparse.ArgumentParser(description="Recover permuted ## ids of rebuilt wordpiece tokenizers from LM checkpoints (GPU).")
    parser.add_argument("domain", nargs="+", choices=DOMAINS)
    parser.add_argument("--tokenizer-dir", default=str(SRC / "trained_tokenizers"))
    parser.add_argument("--out-dir", default=None, help="Write recovered tokenizers here (default: overwrite in --tokenizer-dir).")
    parser.add_argument("--backup-dir", default="/tmp/wordpiece_backup", help="Backup of overwritten tokenizers.")
    parser.add_argument("--emb-init", action="store_true", help="Start from embedding similarity instead of the current ids.")
    parser.add_argument("--fit-tokens", type=int, default=4_000_000, help="Train-region tokens used for fitting (0 = whole train region).")
    parser.add_argument("--max-iter", type=int, default=15)
    parser.add_argument("--max-chars", type=int, default=10_000_000, help="Must match training (10M).")
    parser.add_argument("--tolerance-pct", type=float, default=0.5, help="Save only if val loss is within this %% of saved.")
    args = parser.parse_args()

    # run the recovery for each domain asked for
    out = {d: recover(d, args) for d in args.domain}
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
