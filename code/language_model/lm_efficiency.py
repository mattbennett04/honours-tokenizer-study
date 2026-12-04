# LM efficiency metrics as a structured per-(domain, tokenizer) table:
#   - inference throughput (tokens/sec, ms/batch) and peak GPU memory, measured on each trained
#     checkpoint at the evaluation batch size
#   - characters/sec at inference: tokens/sec divided by that tokenizer's tokens-per-char on the
#     test set (from results.json) - the cost that actually matters when comparing tokenizers,
#     since a finer-grained tokenizer needs more forward positions for the same text
#   - training-step throughput and peak GPU memory, measured on a FRESHLY INITIALISED model of
#     the same config (never the checkpoint - nothing is trained or saved)
#   - recorded training wall-clock per run, from the 20-run grid log
#
# Compute cost is independent of token values, so the timed batches use random token ids of the
# right vocab size rather than re-tokenizing the corpus. Run on an otherwise idle GPU.

import argparse
import json
import sys
import time
from pathlib import Path

import torch

_SRC = Path(__file__).parent.parent
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from language_model.model import GPT, GPTConfig
from experiment_config import DOMAINS as ALL_DOMAINS, GRID_TOKENIZERS as ALL_TOKENIZERS

# Wall-clock per training run (all 20 early-stopped after 4 epochs), transcribed from the
# per-run tally in the training log. mixed/word_level isn't in the tally as finished - its
# time is from its start (18:29:20) to the grid-complete timestamp (19:59:17).
# only a fallback now since train_lm.py saves train_wall_clock_s in each train_metrics.json
TRAIN_WALL_CLOCK = {
    "nl": {"byte_level_bpe": "2:12:45", "wordpiece": "6:36:09", "unigram": "2:04:35", "word_level": "1:31:51"},
    "code": {"byte_level_bpe": "2:27:23", "wordpiece": "5:52:07", "unigram": "2:07:44", "word_level": "1:36:43"},
    "noisy_nl": {"byte_level_bpe": "2:14:57", "wordpiece": "6:36:14", "unigram": "2:07:03", "word_level": "1:31:44"},
    "noisy_code": {"byte_level_bpe": "2:28:01", "wordpiece": "5:48:32", "unigram": "2:07:06", "word_level": "1:36:47"},
    "mixed": {"byte_level_bpe": "2:23:26", "wordpiece": "6:22:50", "unigram": "2:13:13", "word_level": "1:29:57"},
}
TRAIN_EPOCHS = 4


def timed_batches(fn, n_warmup, n_timed):
    """ Run fn a few times to warm up then time n_timed runs on the GPU """

    # first few runs arent timed
    for _ in range(n_warmup):
        fn()

    # wait for the gpu to finish before starting the clock
    torch.cuda.synchronize()
    t0 = time.perf_counter()

    for _ in range(n_timed):
        fn()

    torch.cuda.synchronize()

    return time.perf_counter() - t0


def measure_inference(model, cfg, batch_size, n_warmup, n_timed):

    # Random token ids are fine since only the speed matters
    x = torch.randint(0, cfg.vocab_size, (batch_size, cfg.context_len), device="cuda")
    y = torch.randint(0, cfg.vocab_size, (batch_size, cfg.context_len), device="cuda")
    model.eval()

    # one forward pass with no gradients
    def step():

        with torch.no_grad():
            model(x, y)

    # clear memory so the peak is just from this model
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    elapsed = timed_batches(step, n_warmup, n_timed)
    # total tokens processed in the timed runs
    tokens = n_timed * batch_size * cfg.context_len

    return {
        "inference_tokens_per_s": round(tokens / elapsed),
        "inference_ms_per_batch": round(elapsed / n_timed * 1000, 3),
        "inference_peak_gpu_mb": round(torch.cuda.max_memory_allocated() / 1024**2, 1),
    }


def measure_training_step(cfg, batch_size, n_warmup, n_timed):

    # fresh random init, same optimiser settings as train_lm.py - a pure timing benchmark
    model = GPT(cfg).cuda()
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.1)
    x = torch.randint(0, cfg.vocab_size, (batch_size, cfg.context_len), device="cuda")
    y = torch.randint(0, cfg.vocab_size, (batch_size, cfg.context_len), device="cuda")

    # a full training step forward backward and update
    def step():

        _, loss = model(x, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    elapsed = timed_batches(step, n_warmup, n_timed)
    tokens = n_timed * batch_size * cfg.context_len

    result = {
        "train_tokens_per_s": round(tokens / elapsed),
        "train_ms_per_batch": round(elapsed / n_timed * 1000, 3),
        "train_peak_gpu_mb": round(torch.cuda.max_memory_allocated() / 1024**2, 1),
    }

    # free the gpu memory before the next model
    del model, opt
    torch.cuda.empty_cache()

    return result


def main():

    parser = argparse.ArgumentParser(description="Measure LM inference/training efficiency per checkpoint (GPU).")
    parser.add_argument("--domain", nargs="+", default=ALL_DOMAINS, choices=ALL_DOMAINS)
    parser.add_argument("--tokenizer", nargs="+", default=ALL_TOKENIZERS, choices=ALL_TOKENIZERS)
    parser.add_argument("--batch-size", type=int, default=128, help="Matches training/evaluation (128).")
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--batches", type=int, default=100)
    args = parser.parse_args()

    # Only makes sense on a gpu
    if not torch.cuda.is_available():

        print("ERROR: CUDA not available - efficiency numbers are only meaningful on the GPU.", file=sys.stderr)
        sys.exit(1)

    src_dir = Path(__file__).parent.parent
    ckpt_root = src_dir / "language_model" / "checkpoints"

    # tokens per char from the evaluation, for characters per second
    lm_results_path = src_dir / "language_model" / "results.json"
    lm_results = {}
    if lm_results_path.exists():
        lm_results = json.loads(lm_results_path.read_text(encoding="utf-8"))

    print(f"GPU: {torch.cuda.get_device_name(0)}  batch_size={args.batch_size}")
    results = {}

    # loop over every domain and tokenizer checkpoint
    for domain in args.domain:

        results[domain] = {}

        for tok in args.tokenizer:

            ckpt_path = ckpt_root / domain / tok / "best.pt"
            if not ckpt_path.exists():

                results[domain][tok] = {"status": "missing"}
                continue

            # load the trained model from its checkpoint
            ckpt = torch.load(ckpt_path, map_location="cuda", weights_only=False)
            cfg = ckpt["cfg"] if isinstance(ckpt["cfg"], GPTConfig) else GPTConfig(**ckpt["cfg"])
            model = GPT(cfg).cuda()
            model.load_state_dict(ckpt["model_state"])

            # basic info then the speed numbers
            r = {"status": "ok", "vocab_size": cfg.vocab_size, "n_params": model.num_parameters()}
            r.update(measure_inference(model, cfg, args.batch_size, args.warmup, args.batches))
            del model, ckpt
            r.update(measure_training_step(cfg, args.batch_size, args.warmup, args.batches))

            # turn tokens per second into characters per second
            tpc = lm_results.get(domain, {}).get(tok, {}).get("tokens_per_char")
            if tpc:

                r["tokens_per_char"] = tpc
                r["inference_chars_per_s"] = round(r["inference_tokens_per_s"] / tpc)

            # training time, from train_metrics.json if its there or the old table if not
            train_metrics_path = ckpt_path.parent / "train_metrics.json"
            train_metrics = {}
            if train_metrics_path.exists():
                train_metrics = json.loads(train_metrics_path.read_text(encoding="utf-8"))

            wall = TRAIN_WALL_CLOCK.get(domain, {}).get(tok)

            # newer runs saved their own wall clock time
            if "train_wall_clock_s" in train_metrics:

                wall_s = train_metrics["train_wall_clock_s"]
                n_epochs = len(train_metrics.get("history", [])) or TRAIN_EPOCHS
                # seconds back into h m s
                r["train_wall_clock"] = f"{wall_s // 3600}:{wall_s % 3600 // 60:02d}:{wall_s % 60:02d}"
                r["train_wall_clock_s"] = wall_s
                r["train_epochs"] = n_epochs
                r["train_s_per_epoch"] = round(wall_s / n_epochs)

            elif wall:

                # h:m:s to seconds
                h, m, s = (int(x) for x in wall.split(":"))
                wall_s = h * 3600 + m * 60 + s
                r["train_wall_clock"] = wall
                r["train_wall_clock_s"] = wall_s
                r["train_epochs"] = TRAIN_EPOCHS
                r["train_s_per_epoch"] = round(wall_s / TRAIN_EPOCHS)

            results[domain][tok] = r
            print(f"  {domain:<11} {tok:<16} inf={r['inference_tokens_per_s']:,} tok/s"
                  f"  train={r['train_tokens_per_s']:,} tok/s  peak_train_mem={r['train_peak_gpu_mb']:.0f}MB", flush=True)

    # save everything as json
    out_dir = src_dir / "language_model"
    (out_dir / "lm_efficiency.json").write_text(json.dumps({
        "gpu": torch.cuda.get_device_name(0),
        "batch_size": args.batch_size,
        "context_len": 256,
        "timed_batches": args.batches,
        "results": results,
    }, indent=2), encoding="utf-8")

    # text table
    header = (f"{'Tokenizer':<16}  {'Vocab':>6}  {'Inf tok/s':>10}  {'Inf chars/s':>11}  {'Inf GPU MB':>10}"
              f"  {'Train tok/s':>11}  {'Train GPU MB':>12}  {'Train wall':>10}  {'s/epoch':>8}")
    sep = "-" * len(header)
    lines = []

    # One block of rows per domain
    for domain, toks in results.items():

        lines += [f"\nDomain: {domain.upper()}", sep, header, sep]

        for tok, r in sorted(toks.items()):

            # missing checkpoints just show their status
            if r.get("status") != "ok":

                lines.append(f"  {tok:<14}  {r.get('status')}")
                continue

            # chars per second can be missing
            cps = r.get("inference_chars_per_s")
            lines.append(
                f"  {tok:<14}  {r['vocab_size']:>6}  {r['inference_tokens_per_s']:>10,}"
                f"  {(f'{cps:,}' if cps else 'n/a'):>11}  {r['inference_peak_gpu_mb']:>10.1f}"
                f"  {r['train_tokens_per_s']:>11,}  {r['train_peak_gpu_mb']:>12.1f}"
                f"  {r.get('train_wall_clock', 'n/a'):>10}  {r.get('train_s_per_epoch', 0):>8,}"
            )

        lines.append(sep)

    table = "\n".join(lines)
    # save the table and print it
    (out_dir / "lm_efficiency_table.txt").write_text(table, encoding="utf-8")

    print(table)
    print(f"\nResults saved to {out_dir}/lm_efficiency.json")
    print(f"Table saved to   {out_dir}/lm_efficiency_table.txt")


if __name__ == "__main__":
    main()
