# Evaluate trained checkpoints  - saves cross-entropy and perplexity to results.json
# With --per-document it also saves the summed loss of every test document, which
# lm_significance.py turns into paired bootstrap intervals and Wilcoxon tests.
# with --stride every target token is scored once with up to context_len tokens of context

import argparse
import json
import math
import re
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

# add the src folder to the path so the imports work
_SRC = Path(__file__).parent.parent
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from language_model.dataset import TokenizedDataset
from language_model.model import GPT, GPTConfig
from language_model.train_lm import load_tokenizer
from experiment_config import LM_TOKENIZERS as ALL_TOKENIZERS, DOMAINS, GRID_TOKENIZERS, TEST_FILES

# the same separator the cleaning scripts write between documents
DOC_SEPARATOR = "<|endofdoc|>"


class StridedWindows(Dataset):
    """ Windows every stride tokens where each window only scores the targets the last one didnt reach """

    # the normal evaluation slides one token at a time and scores every position of every window
    # so each target gets scored about context_len times with every context length
    # here every target counts once and has between context_len - stride and context_len tokens of context
    # each item is input, target and the first position in the window that gets scored

    def __init__(self, data, context_len, stride):

        if stride > context_len:
            raise ValueError(f"stride {stride} is longer than the context ({context_len}), so some targets would never be scored")

        # Start of the last window that still has a full context plus one target
        last = len(data) - context_len - 1
        starts = []
        if last >= 0:
            starts = list(range(0, last + 1, stride))

        # make sure the last window reaches the end of the text
        if starts and starts[-1] != last:
            starts.append(last)

        self.data = data
        self.context_len = context_len
        self.starts = starts

        # the first window scores everything, after that only what the previous window missed
        self.first_scored = [0]
        for i in range(1, len(starts)):
            self.first_scored.append(starts[i - 1] + context_len - starts[i])

    def __len__(self):

        return len(self.starts)

    def __getitem__(self, i):

        # one extra token so the targets are the inputs shifted by one
        chunk = self.data[self.starts[i]: self.starts[i] + self.context_len + 1]
        return chunk[:-1], chunk[1:], self.first_scored[i]


def split_documents(text):
    """ Split the corpus text into documents so that joining them gives back the text """

    # Each document keeps its trailing separator AND the newlines after it. The GPT-4 regex used by
    # byte-level BPE merges the separator's closing "|>" with those newlines into one chunk, so cutting
    # between them changed the tokens at every document boundary (and the per-document BPC by about 1%);
    # with the newlines kept on the left the per-document tokenization is identical to the whole-text one
    # for every tokenizer except Unigram. When the text was cut with --max-chars the last document is
    # usually incomplete; lm_significance.py drops it.
    pieces = re.split("(" + re.escape(DOC_SEPARATOR) + r"\s*)", text)

    docs = []
    # pieces alternate between document text and the separator after it
    for i in range(0, len(pieces) - 1, 2):

        docs.append(pieces[i] + pieces[i + 1])

    # Whatever is left after the last separator is its own document
    if pieces[-1]:
        docs.append(pieces[-1])

    return docs


def count_unk(tokenizer_name, domain, tok_dir, text):
    """ Returns the unk id, the number of [UNK] tokens and the characters they stand for """

    # the encode() wrappers in train_lm.py dont give offsets so the text is encoded again here
    # the byte level BPEs have no UNK so they return None, 0, 0
    tok_path = tok_dir / domain

    if tokenizer_name in ("wordpiece", "word_level", "wordpiece_bytelevel", "bpe_bert", "bpe_punct"):

        from tokenizers import Tokenizer as _HFTok
        hf = _HFTok.from_file(str(tok_path / f"{tokenizer_name}.json"))
        unk_id = hf.token_to_id("[UNK]")
        enc = hf.encode(text)

        spans = []
        # offsets tell us how many characters each unk covers
        for tid, (start, end) in zip(enc.ids, enc.offsets):

            if tid == unk_id:
                spans.append(end - start)

        return unk_id, len(spans), sum(spans)

    if tokenizer_name == "unigram":

        from tokenizers.unigram import UnigramTokenizer
        sp = UnigramTokenizer.from_file(str(tok_path / "unigram.model"))._sp
        unk_id = sp.unk_id()

        spans = []
        # Same thing for sentencepiece using the surface text of each piece
        for piece in sp.encode(text, out_type="immutable_proto").pieces:

            if piece.id == unk_id:
                spans.append(len(piece.surface))

        return unk_id, len(spans), sum(spans)

    return None, 0, 0


def evaluate_checkpoint(checkpoint_path, corpus_file, tok_dir, device, batch_size=32, max_chars=0,
                        per_document=False, stride=0, tokenizer=None):
    """ Score one checkpoint on a test file, tokenizer can replace the checkpoints own one """

    # eg the transducer built from the same merges in transducer_lm_eval.py
    # UNK counting still uses the checkpoints tokenizer name which is fine for byte level BPE
    # load the saved checkpoint
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    domain = ckpt["domain"]
    tokenizer_name = ckpt["tokenizer"]

    # cfg may be stored as a dict (older checkpoints) or as a GPTConfig object
    cfg = ckpt["cfg"]
    if not isinstance(cfg, GPTConfig):
        cfg = GPTConfig(**cfg)

    # Rebuild the model and load the trained weights
    model = GPT(cfg).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    if tokenizer is None:
        tokenizer, _ = load_tokenizer(tokenizer_name, domain, tok_dir)

    # read the test text and cut it short if max_chars is set
    text = corpus_file.read_text(encoding="utf-8")
    if max_chars > 0:
        text = text[:max_chars]

    if per_document:

        # Tokenize document by document so every token has a known document. The ids are then
        # joined into one sequence, so the windows still run across document boundaries exactly
        # as in the plain evaluation; only the tokens that straddle a separator can differ.
        docs = split_documents(text)
        doc_ids = [tokenizer.encode(doc) for doc in docs]

        ids = []
        doc_of = []
        # remember which document every token came from
        for i, d in enumerate(doc_ids):

            ids.extend(d)
            doc_of.extend([i] * len(d))

        doc_of_token = torch.tensor(doc_of, dtype=torch.long, device=device)
        dataset = TokenizedDataset(context_len=cfg.context_len, ids=torch.tensor(ids, dtype=torch.long))
        dataset.n_chars = len(text)
        dataset.n_bytes = len(text.encode("utf-8"))
        print(f"  Tokens: {len(ids):,} in {len(docs):,} documents  |  context_len: {cfg.context_len}")

        # count unks one document at a time and add them up
        doc_unk = [count_unk(tokenizer_name, domain, tok_dir, doc) for doc in docs]
        unk_id = doc_unk[0][0]
        n_unk_tokens = sum(u[1] for u in doc_unk)
        n_unk_chars = sum(u[2] for u in doc_unk)

    else:

        # Normal path tokenizes the whole text in one go
        dataset = TokenizedDataset(corpus_file, tokenizer, context_len=cfg.context_len, max_chars=max_chars)
        unk_id, n_unk_tokens, n_unk_chars = count_unk(tokenizer_name, domain, tok_dir, text)

    if len(dataset) == 0:
        return {"status": "skipped", "reason": "corpus too short"}

    # stride 0 keeps the original overlapping windows so the old results can be reproduced
    if stride > 0:
        windows = StridedWindows(dataset.data, cfg.context_len, stride)
    else:
        windows = dataset
    loader = DataLoader(windows, batch_size=batch_size, shuffle=False, num_workers=0)

    # sanity check that the offsets pass saw the same tokens the model gets scored on
    if unk_id is not None and int((dataset.data == unk_id).sum()) != n_unk_tokens:
        raise ValueError(f"UNK count mismatch for {domain}/{tokenizer_name} - offsets encoding differs from the dataset")

    # Summed (not averaged) so a smaller final batch doesn't get equal weight to a
    # full one - needed for an exact per-token cross-entropy, which bits-per-char
    # below depends on.
    total_nats = 0.0
    total_tokens = 0
    total_correct1 = 0
    total_correct5 = 0

    # same totals but only for targets that arent [UNK]
    known_nats = 0.0
    known_tokens = 0
    known_correct1 = 0

    if per_document:

        # per-document sums of the same quantities; a target position is credited to the document
        # that holds the target token, so a document's score includes context from the one before it
        n_docs = len(docs)
        doc_nats = torch.zeros(n_docs, dtype=torch.float64, device=device)
        doc_scored = torch.zeros(n_docs, dtype=torch.float64, device=device)
        doc_known_nats = torch.zeros(n_docs, dtype=torch.float64, device=device)
        doc_known_scored = torch.zeros(n_docs, dtype=torch.float64, device=device)
        window_start = 0

    # no gradients needed since its only evaluation
    with torch.no_grad():

        for batch in loader:

            if stride > 0:
                x, y, first_scored = batch
            else:
                x, y = batch

            # forward pass to get the next token scores
            x, y = x.to(device), y.to(device)
            logits, _ = model(x)
            B, T = y.shape

            # which positions count, all of them normally or only the new targets for strided windows
            # scored is flat in the same order as y.view(-1)
            if stride > 0:
                scored = (torch.arange(T, device=device).unsqueeze(0) >= first_scored.to(device).unsqueeze(1)).view(-1)
            else:
                scored = torch.ones(B * T, dtype=torch.bool, device=device)

            # loss at each position so the UNK targets can be masked out later
            token_nats = F.cross_entropy(logits.view(-1, logits.size(-1)), y.view(-1), reduction="none")
            y_flat = y.view(-1)[scored]
            token_nats = token_nats[scored]

            total_nats += token_nats.sum().item()
            total_tokens += int(scored.sum())

            if per_document:

                # the loader is sequential, so window i of this batch starts at token window_start + i
                # and its target at position j is token window_start + i + 1 + j
                # strided windows get their start from StridedWindows instead
                if stride > 0:
                    starts = torch.tensor(windows.starts[window_start: window_start + B], device=device)
                else:
                    starts = window_start + torch.arange(B, device=device)

                target_pos = starts.unsqueeze(1) + 1 + torch.arange(T, device=device).unsqueeze(0)
                target_doc = doc_of_token[target_pos.reshape(-1)[scored]]

                # add each tokens loss onto its document
                doc_nats.index_add_(0, target_doc, token_nats.double())
                doc_scored.index_add_(0, target_doc, torch.ones_like(token_nats, dtype=torch.float64))

                if unk_id is not None:
                    known_mask = y_flat != unk_id
                else:
                    known_mask = torch.ones_like(token_nats, dtype=torch.bool)

                doc_known_nats.index_add_(0, target_doc[known_mask], token_nats[known_mask].double())
                doc_known_scored.index_add_(0, target_doc[known_mask], torch.ones(int(known_mask.sum()), dtype=torch.float64, device=device))
                window_start += B

            # top 1 and top 5 accuracy
            top5 = logits.topk(5, dim=-1).indices  # (B, T, 5)
            # check if the right token is anywhere in the top 5
            hits5 = (top5 == y.unsqueeze(-1)).view(B * T, 5)[scored]
            total_correct5 += hits5.any(dim=-1).sum().item()
            total_correct1 += hits5[:, 0].sum().item()

            # Mask out the unk targets for the excl unk numbers
            if unk_id is not None:
                known = y_flat != unk_id
            else:
                known = torch.ones_like(token_nats, dtype=torch.bool)

            known_nats += token_nats[known].sum().item()
            known_tokens += known.sum().item()
            known_correct1 += hits5[:, 0][known].sum().item()

    cross_entropy = total_nats / total_tokens  # nats/token
    # perplexity is just e to the cross entropy
    perplexity = math.exp(cross_entropy)
    top1_accuracy = total_correct1 / total_tokens
    top5_accuracy = total_correct5 / total_tokens

    # bits-per-character: converts token-level cross-entropy to a per-character cost using
    # this tokenizer's actual tokens/char ratio on this text, so tokenizers with very
    # different granularity (byte-level BPE vs. wordpiece, say) become directly comparable -
    # raw cross-entropy/perplexity are per-TOKEN and aren't, since a "token" means a
    # different amount of text for each tokenizer. Same conversion used in the GPT-2 paper
    # to report bits-per-byte across tokenizations.
    tokens_per_char = len(dataset.data) / dataset.n_chars
    bits_per_char = (cross_entropy / math.log(2)) * tokens_per_char
    # Same idea per byte instead of per char
    bits_per_byte = bits_per_char * dataset.n_chars / dataset.n_bytes

    # normal BPC counts a correctly guessed UNK as a real prediction even though one UNK can be a whole word
    # this one only scores the non UNK targets and divides by the characters those tokens cover
    # read it together with unk_char_rate since a tokenizer cant win by leaving text out
    if known_tokens:
        cross_entropy_excl_unk = known_nats / known_tokens
    else:
        cross_entropy_excl_unk = float("nan")

    # characters and tokens that arent unk
    known_chars = dataset.n_chars - n_unk_chars
    known_data_tokens = len(dataset.data) - n_unk_tokens
    if known_chars:
        bits_per_char_excl_unk = (cross_entropy_excl_unk / math.log(2)) * known_data_tokens / known_chars
    else:
        bits_per_char_excl_unk = float("nan")

    # Collect all the numbers for this checkpoint
    result = {
        "status": "ok",
        "cross_entropy": round(cross_entropy, 6),
        "perplexity": round(perplexity, 4),
        "bits_per_char": round(bits_per_char, 6),
        "top1_accuracy": round(top1_accuracy, 6),
        "top5_accuracy": round(top5_accuracy, 6),
        "tokens_per_char": round(tokens_per_char, 6),
        "bits_per_byte": round(bits_per_byte, 6),
        "unk_token_rate": round(n_unk_tokens / len(dataset.data), 6),
        "unk_char_rate": round(n_unk_chars / dataset.n_chars, 6),
        "cross_entropy_excl_unk": round(cross_entropy_excl_unk, 6),
        "bits_per_char_excl_unk": round(bits_per_char_excl_unk, 6),
        "top1_accuracy_excl_unk": round(known_correct1 / known_tokens, 6) if known_tokens else None,
        "stride": stride,
        "n_batches": len(loader),
        "n_tokens": total_tokens,
        "n_chars": dataset.n_chars,
        "n_bytes": dataset.n_bytes,
        "vocab_size": cfg.vocab_size,
        "n_params": model.num_parameters(),
    }

    if per_document:

        # per document lists that lm_significance reads
        result["per_document"] = {
            "n_docs": n_docs,
            "last_doc_complete": text.rstrip().endswith(DOC_SEPARATOR),
            "n_chars": [len(doc) for doc in docs],
            "n_bytes": [len(doc.encode("utf-8")) for doc in docs],
            "n_tokens": [len(d) for d in doc_ids],
            "nats": [round(v, 4) for v in doc_nats.tolist()],
            "scored": [int(v) for v in doc_scored.tolist()],
            "known_nats": [round(v, 4) for v in doc_known_nats.tolist()],
            "known_scored": [int(v) for v in doc_known_scored.tolist()],
            "unk_tokens": [u[1] for u in doc_unk],
            "unk_chars": [u[2] for u in doc_unk],
        }

    return result


def format_table(results):

    col_w = 16
    # header row for the text table
    header = (
        f"{'Tokenizer':<{col_w}}  {'Cross-Ent':>10}  {'Perplexity':>11}  {'Bits/Char':>10}"
        f"  {'Top1 Acc':>9}  {'Top5 Acc':>9}  {'Tok/Char':>9}  {'Vocab':>6}  {'UNK%':>6}  {'BPC noUNK':>10}"
    )
    sep = "-" * len(header)

    lines = []
    for domain, tok_results in sorted(results.items()):

        lines.append(f"\nDomain: {domain.upper()}")
        lines.append(sep)
        lines.append(header)
        lines.append(sep)

        for tok_name, res in sorted(tok_results.items()):

            # missing or skipped runs just get a label instead of numbers
            if res.get("status") == "skipped":
                lines.append(f"  {tok_name:<{col_w-2}}  {'SKIPPED':>10}")
            elif res.get("status") == "missing":
                lines.append(f"  {tok_name:<{col_w-2}}  {'NO CHECKPOINT':>10}")
            else:
                lines.append(
                    f"  {tok_name:<{col_w-2}}"
                    f"  {res['cross_entropy']:>10.4f}"
                    f"  {res['perplexity']:>11.4f}"
                    f"  {res['bits_per_char']:>10.4f}"
                    f"  {res['top1_accuracy']*100:>8.2f}%"
                    f"  {res['top5_accuracy']*100:>8.2f}%"
                    f"  {res['tokens_per_char']:>9.4f}"
                    f"  {res['vocab_size']:>6}"
                    f"  {res.get('unk_token_rate', 0)*100:>5.2f}%"
                    f"  {res.get('bits_per_char_excl_unk', float('nan')):>10.4f}"
                )

        lines.append(sep)

    return "\n".join(lines)


def main():

    parser = argparse.ArgumentParser(description="Evaluate all trained LM checkpoints.")
    parser.add_argument("--domain", nargs="+", default=DOMAINS, choices=DOMAINS)
    parser.add_argument("--tokenizer", nargs="+", default=GRID_TOKENIZERS, choices=ALL_TOKENIZERS)
    parser.add_argument("--corpus-dir", default="corpus")
    parser.add_argument("--tokenizer-dir", default="trained_tokenizers")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-chars", type=int, default=0,
                        help="Limit test corpus to this many characters before tokenizing (0 = all). "
                             "byte_level_bpe's encode() is a slow pure-Python path, so evaluating the "
                             "full uncapped test set can take a very long time; capping also keeps the "
                             "comparison consistent with training, which used --max-chars 10000000.")
    parser.add_argument("--output-dir", default="language_model",
                        help="Where results.json and results_table.txt are written - point this somewhere else for test runs.")
    parser.add_argument("--per-document", action="store_true",
                        help="Also save the summed loss of every test document to <output-dir>/per_document/<domain>/<tokenizer>.json "
                             "for lm_significance.py. results.json is left alone in this mode.")
    parser.add_argument("--stride", type=int, default=0,
                        help="0 (default): score every position of the overlapping windows, as in the main results. "
                             "N > 0: windows every N tokens, each target scored once with up to context_len "
                             "tokens of context. Use a separate --output-dir so results.json is not overwritten.")
    args = parser.parse_args()

    # use the gpu if theres one
    device = "cuda" if torch.cuda.is_available() else "cpu"
    src_dir = Path(__file__).parent.parent
    ckpt_root = src_dir / "language_model" / "checkpoints"
    corpus_dir = src_dir / args.corpus_dir
    tok_dir = src_dir / args.tokenizer_dir

    results = {}

    # loop over each domain
    for domain in args.domain:

        results[domain] = {}
        corpus_file = corpus_dir / TEST_FILES[domain]

        if not corpus_file.exists():

            print(f"  SKIP {domain}: corpus file not found ({corpus_file.name})")
            continue

        print(f"\n{'='*50}")
        print(f"Evaluating domain: {domain.upper()}  ({corpus_file.name})")
        print(f"{'='*50}")

        # Evaluate every tokenizers best checkpoint on this domain
        for tok_name in args.tokenizer:

            ckpt_path = ckpt_root / domain / tok_name / "best.pt"
            if not ckpt_path.exists():

                print(f"  {tok_name:<22}  no checkpoint  - skipping")
                results[domain][tok_name] = {"status": "missing"}
                continue

            print(f"  {tok_name:<22}  evaluating ...", end="", flush=True)
            res = evaluate_checkpoint(ckpt_path, corpus_file, tok_dir, device, args.batch_size, args.max_chars,
                                      per_document=args.per_document, stride=args.stride)

            # save the per document scores in their own file
            if args.per_document and res["status"] == "ok":

                per_doc_dir = src_dir / args.output_dir / "per_document" / domain
                per_doc_dir.mkdir(parents=True, exist_ok=True)
                (per_doc_dir / f"{tok_name}.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
                # drop the big per document lists before keeping the summary
                res = {k: v for k, v in res.items() if k != "per_document"}

            results[domain][tok_name] = res

            if res["status"] == "ok":
                print(f"  ce={res['cross_entropy']:.4f}  ppl={res['perplexity']:.2f}"
                      f"  bpc={res['bits_per_char']:.4f}  bpc_excl_unk={res['bits_per_char_excl_unk']:.4f}")
            else:
                print(f"  {res.get('reason', 'error')}")

    # build and print the results table
    out_dir = src_dir / args.output_dir
    table = format_table(results)
    print(table)

    if args.per_document:

        # the per-document files already hold every summary number, and a partial run
        # (one domain, two tokenizers) must not overwrite the full results.json
        print(f"\nPer-document scores saved under {out_dir}/per_document/")
        return

    # Save the results json and the table
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    (out_dir / "results_table.txt").write_text(table, encoding="utf-8")
    print(f"\nResults saved to {out_dir}/results.json")
    print(f"Table saved to   {out_dir}/results_table.txt")


if __name__ == "__main__":
    main()
