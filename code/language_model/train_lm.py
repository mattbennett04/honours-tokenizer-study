# Train a GPT-nano LM on one (domain, tokenizer) pair.
# Checkpoint saved to language_model/checkpoints/<domain>/<tokenizer>/best.pt

import argparse
import json
import math
import sys
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

# resolve imports whether run as a module or directly
_SRC = Path(__file__).parent.parent
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from language_model.dataset import TokenizedDataset, split_train_val
from language_model.model import GPT, GPTConfig
from experiment_config import LM_TOKENIZERS as ALL_TOKENIZERS, DOMAINS, TRAIN_FILES


class HFWrapper:
    """ Gives a Hugging Face tokenizer the same encode(text) -> ids call as the others """

    def __init__(self, hf):

        self.hf = hf

    def encode(self, text):

        return self.hf.encode(text).ids


def load_tokenizer(name, domain, tokenizer_dir):
    """ Load a trained tokenizer by name and return it with its vocab size """

    tok_path = tokenizer_dir / domain

    # plain BPE from our own tokenizers folder
    if name == "bpe":

        from tokenizers.bpe import BasicTokenizer
        tok = BasicTokenizer()
        tok.load(str(tok_path / "bpe.model"))
        return tok, len(tok.vocab)

    # Byte level BPE with the GPT4 regex split
    if name == "byte_level_bpe":

        from tokenizers.byte_level_bpe import RegexTokenizer
        tok = RegexTokenizer()
        tok.load(str(tok_path / "byte_level_bpe.model"))
        return tok, len(tok.vocab)

    # unigram is loaded from its model file
    if name == "unigram":

        from tokenizers.unigram import UnigramTokenizer
        tok = UnigramTokenizer.from_file(str(tok_path / "unigram.model"))
        return tok, tok.get_vocab_size()

    # wordpiece, word_level and the ablation tokenizers are all plain hugging face json files
    if name in ("wordpiece", "word_level", "wordpiece_bytelevel", "bpe_bert", "bpe_punct"):

        from tokenizers import Tokenizer as _HFTok
        hf = _HFTok.from_file(str(tok_path / f"{name}.json"))
        return HFWrapper(hf), hf.get_vocab_size()

    raise ValueError(f"Unknown tokenizer: {name!r}")


def train(args):

    # use the gpu if theres one
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    # Paths are relative to the src folder
    src_dir = Path(__file__).parent.parent
    corpus_dir = src_dir / args.corpus_dir
    tok_dir = src_dir / args.tokenizer_dir

    # each domain and tokenizer pair gets its own checkpoint folder
    base_ckpt = Path(args.checkpoint_dir)
    if not base_ckpt.is_absolute():
        base_ckpt = src_dir / base_ckpt
    checkpoint_dir = base_ckpt / args.domain / args.tokenizer
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    print(f"\nLoading tokenizer: {args.tokenizer} / {args.domain}")
    tokenizer, vocab_size = load_tokenizer(args.tokenizer, args.domain, tok_dir)
    print(f"Vocab size: {vocab_size}")

    # --corpus-file bypasses the fixed domain -> filename lookup entirely, so
    # a GUI "Uploaded Data" node can point straight at its own corpus.txt
    if args.corpus_file:
        corpus_file = Path(args.corpus_file)
    else:
        corpus_file = corpus_dir / TRAIN_FILES[args.domain]

    if not corpus_file.exists():

        print(f"ERROR: corpus file not found: {corpus_file}", file=sys.stderr)
        sys.exit(1)

    # tokenize the corpus into fixed length windows
    dataset = TokenizedDataset(corpus_file, tokenizer, context_len=args.context_len, max_chars=args.max_chars)
    if len(dataset) == 0:

        print("ERROR: corpus too short for the given context_len.", file=sys.stderr)
        sys.exit(1)

    # 90/10 train/val split  - val set is used to pick the best checkpoint.
    # Split on contiguous, non-overlapping regions of the token sequence (not a
    # random split over individual sliding-window examples) - see split_train_val's
    # docstring for why: overlapping windows differ by only one token, so a random
    # per-window split leaks near-duplicates between train and val.
    train_ds, val_ds = split_train_val(dataset, val_fraction=0.1)
    if len(train_ds) == 0 or len(val_ds) == 0:

        print("ERROR: corpus too short for a clean train/val split at this context_len.", file=sys.stderr)
        sys.exit(1)

    # only the training batches get shuffled
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)
    print(f"Train batches: {len(train_loader)}  |  Val batches: {len(val_loader)}")

    # build the small GPT model
    cfg = GPTConfig(vocab_size=vocab_size, context_len=args.context_len, n_layer=args.n_layer,
                    n_head=args.n_head, n_embd=args.n_embd, dropout=args.dropout)
    model = GPT(cfg).to(device)
    print(f"Model parameters: {model.num_parameters():,}")

    # AdamW with weight decay
    optimiser = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.1)

    # In --early-stop mode the run may end anywhere up to --max-epochs, so the
    # cosine schedule is sized to that upper bound rather than a fixed --epochs.
    total_epochs = args.max_epochs if args.early_stop else args.epochs
    # Cosine schedule decays LR smoothly over the full training run
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimiser, T_max=total_epochs * len(train_loader))

    # keep track of the best val loss and the epoch history
    best_val_loss = float("inf")
    history = []
    run_start = time.perf_counter()
    no_improve_streak = 0

    # Main training loop
    for epoch in range(1, total_epochs + 1):

        model.train()
        train_loss_sum = 0.0
        t0 = time.perf_counter()

        n_batches = len(train_loader)
        progress_every = max(1, n_batches // 20)  # ~20 progress lines per epoch

        # one pass over the training windows
        for i, (x, y) in enumerate(train_loader, start=1):

            x, y = x.to(device), y.to(device)
            # forward pass gives the loss
            _, loss = model(x, y)
            optimiser.zero_grad(set_to_none=True)
            loss.backward()
            # Gradient clipping stops occasional large updates from destabilising training
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimiser.step()
            scheduler.step()
            train_loss_sum += loss.item()

            # print progress now and then
            if i % progress_every == 0 or i == n_batches:

                # work out speed and time left
                elapsed = time.perf_counter() - t0
                rate = i / elapsed
                eta = (n_batches - i) / rate if rate > 0 else float("inf")
                print(f"    batch {i:>7}/{n_batches}  "
                      f"loss={loss.item():.4f}  {rate:.1f} batch/s  "
                      f"elapsed={elapsed:.0f}s  eta={eta:.0f}s")

        # average training loss for this epoch
        train_loss = train_loss_sum / len(train_loader)

        # check the loss on the validation part
        model.eval()
        val_loss_sum = 0.0
        with torch.no_grad():

            for x, y in val_loader:

                x, y = x.to(device), y.to(device)
                _, loss = model(x, y)
                val_loss_sum += loss.item()

        # Average validation loss
        val_loss = val_loss_sum / len(val_loader)

        elapsed = time.perf_counter() - t0
        print(f"  Epoch {epoch:>3}/{total_epochs}  train_loss={train_loss:.4f}  val_loss={val_loss:.4f}  ({elapsed:.1f}s)")

        history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss, "epoch_time_s": round(elapsed, 1)})

        # relative improvement over the best val_loss seen before this epoch -
        # used by --early-stop to detect "improvement is slowing down", separate
        # from the strict < check below that only gates checkpointing
        if best_val_loss != float("inf"):
            rel_improvement = (best_val_loss - val_loss) / best_val_loss
        else:
            rel_improvement = 1.0

        # Only save a new checkpoint when this epoch beats the previous best
        if val_loss < best_val_loss:

            best_val_loss = val_loss
            torch.save({
                "epoch": epoch,
                "model_state": model.state_dict(),
                "cfg": cfg,
                "val_loss": val_loss,
                "tokenizer": args.tokenizer,
                "domain": args.domain,
            }, checkpoint_dir / "best.pt")

        # early stopping counts how many epochs in a row barely improved
        if args.early_stop:

            if rel_improvement < args.early_stop_min_delta:
                no_improve_streak += 1
            else:
                no_improve_streak = 0

            print(f"    rel_improvement={rel_improvement:+.4f}  "
                  f"no_improve_streak={no_improve_streak}/{args.early_stop_patience}")

            # stop once its been slow for too many epochs
            if no_improve_streak >= args.early_stop_patience:

                print(f"  Early stop: val_loss improvement has been below "
                      f"{args.early_stop_min_delta:.1%} for {no_improve_streak} epochs in a row.")
                break

    # wall clock time is saved here so lm_efficiency.py doesnt need run times copied in by hand
    # Summary of the run saved next to the checkpoint
    metrics = {
        "domain": args.domain,
        "tokenizer": args.tokenizer,
        "tokenizer_dir": args.tokenizer_dir,
        "vocab_size": vocab_size,
        "n_params": model.num_parameters(),
        "best_val_loss": best_val_loss,
        "best_val_ppl": round(math.exp(best_val_loss), 4),
        "history": history,
        "train_wall_clock_s": round(time.perf_counter() - run_start),
        "config": cfg.__dict__,
    }
    (checkpoint_dir / "train_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    print(f"\nBest val loss : {best_val_loss:.4f}  (perplexity ≈ {math.exp(best_val_loss):.2f})")
    print(f"Checkpoint    : {checkpoint_dir}/best.pt")


def main():

    # command line options
    parser = argparse.ArgumentParser(description="Train GPT-nano on one domain/tokenizer pair.")

    parser.add_argument("--domain", required=True,
                        choices=DOMAINS)
    parser.add_argument("--tokenizer", required=True,
                        choices=ALL_TOKENIZERS)
    parser.add_argument("--corpus-dir", default="corpus")
    parser.add_argument("--corpus-file", default=None,
                        help="Use this corpus file directly instead of the domain's default file.")
    parser.add_argument("--tokenizer-dir", default="trained_tokenizers")
    parser.add_argument("--checkpoint-dir", default="language_model/checkpoints")
    parser.add_argument("--epochs", type=int, default=5,
                        help="Fixed epoch count. Ignored if --early-stop is set.")
    parser.add_argument("--early-stop", action="store_true",
                        help="Train until val_loss improvement slows down instead of a fixed epoch count.")
    parser.add_argument("--early-stop-patience", type=int, default=3,
                        help="Stop after this many consecutive epochs below --early-stop-min-delta improvement.")
    parser.add_argument("--early-stop-min-delta", type=float, default=0.005,
                        help="Minimum relative val_loss improvement (e.g. 0.005 = 0.5%%) to reset the patience counter.")
    parser.add_argument("--max-epochs", type=int, default=50,
                        help="Safety cap on epochs when --early-stop is set.")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--context-len", type=int, default=256)
    parser.add_argument("--n-layer", type=int, default=4)
    parser.add_argument("--n-head", type=int, default=4)
    parser.add_argument("--n-embd", type=int, default=128)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--max-chars", type=int, default=0,
                        help="Limit corpus to this many characters before tokenizing (0 = all).")

    args = parser.parse_args()
    train(args)


if __name__ == "__main__":
    main()
