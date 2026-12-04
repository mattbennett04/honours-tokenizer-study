# Computes intrinsic tokenizer quality metrics directly from trained tokenizers + corpus
# text - no LM checkpoint and no GPU needed.
#
# Metrics per (domain, tokenizer):
#   - compression rate, fertility (tokens/word)
#   - vocabulary utilisation, average token rank
#   - unigram entropy, bigram entropy, Renyi efficiency (alpha=2)
#   - OOV/UNK rate (where the tokenizer has an identifiable UNK token)
#   - detokenisation fidelity: round-trip exact-match rate, character error rate
#   - bytes/token, UTF-8 completeness, character split rate (TokEval section 3.4)
#   - encode/decode throughput

import argparse
import json
import math
import re
import sys
import time
from collections import Counter
from pathlib import Path

# add the src folder to the path so the imports below work
_SRC = Path(__file__).resolve().parent.parent
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from experiment_config import DOMAINS, GRID_TOKENIZERS as TOKENIZERS  # plain bpe dropped, matches language_model/ scope

# reuse the same test files evaluate_lm.py scores against, so results line up
from experiment_config import TEST_FILES as CORPUS_TEST_FILES

SPECIAL_TOKENS = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"]
# Matches sentencepiece byte fallback pieces
_SP_BYTE_PIECE = re.compile(r"^<0x([0-9A-Fa-f]{2})>$")


class _TokenizerHandle:
    """ Same encode, decode and vocab_size for every tokenizer since each library loads differently """

    def __init__(self, encode_fn, decode_fn, vocab_size, unk_id, token_bytes_fn, byte_lossless=False):

        self.encode = encode_fn
        self.decode = decode_fn
        self.vocab_size = vocab_size
        self.unk_id = unk_id  # None if this tokenizer has no identifiable UNK (byte-level ones don't need one)
        # raw UTF-8 bytes a single token id stands for, or None for special tokens like [UNK]
        # that don't correspond to any span of text - used by the UTF-8 completeness metric
        self.token_bytes = token_bytes_fn
        # True when concatenating every token's bytes reproduces the input bytes exactly,
        # which is what lets character split rate be measured from token byte boundaries
        self.byte_lossless = byte_lossless


def _bytes_to_unicode():
    """ GPT-2s byte to printable character table which the Hugging Face ByteLevel pre-tokenizer uses """

    # printable bytes keep their own character
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0

    # the bytes that arent printable get mapped past 256
    for b in range(256):

        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1

    return dict(zip(bs, map(chr, cs)))


def load_tokenizer_handle(name, domain, tokenizer_dir):

    # Each domain has its own folder of trained tokenizers
    tok_path = tokenizer_dir / domain

    # plain BPE can be trained in the GUI so the live run has to be able to load it
    if name == "bpe":

        from tokenizers.bpe import BasicTokenizer
        tok = BasicTokenizer()
        tok.load(str(tok_path / "bpe.model"))
        return _TokenizerHandle(tok.encode, tok.decode, len(tok.vocab), unk_id=None,
                                token_bytes_fn=lambda i: tok.vocab.get(i), byte_lossless=True)

    if name == "byte_level_bpe":

        from tokenizers.byte_level_bpe import RegexTokenizer
        tok = RegexTokenizer()
        tok.load(str(tok_path / "byte_level_bpe.model"))
        # byte-level fallback means every byte is representable - no UNK concept
        return _TokenizerHandle(tok.encode, tok.decode, len(tok.vocab), unk_id=None,
                                token_bytes_fn=lambda i: tok.vocab.get(i), byte_lossless=True)

    if name == "unigram":

        from tokenizers.unigram import UnigramTokenizer
        tok = UnigramTokenizer.from_file(str(tok_path / "unigram.model"))
        # SentencePiece's unigram model always has an <unk> piece, conventionally id 0
        unk_id = tok.piece_to_id("<unk>")

        # work out the raw bytes for one sentencepiece piece
        def sp_bytes(i):

            if tok._sp.is_unknown(i) or tok._sp.is_control(i):
                return None

            piece = tok.id_to_piece(i)
            m = _SP_BYTE_PIECE.match(piece)  # byte-fallback pieces, if the model has any
            if m and tok._sp.is_byte(i):
                return bytes([int(m.group(1), 16)])

            # Swap the word start marker back to a space
            return piece.replace("▁", " ").encode("utf-8")

        return _TokenizerHandle(tok.encode, tok.decode, tok.get_vocab_size(), unk_id, sp_bytes)

    if name not in ("wordpiece", "word_level", "bpe_bert", "wordpiece_bytelevel", "bpe_punct"):
        raise ValueError(f"Unknown tokenizer: {name!r}")

    # the rest are all hugging face json files
    from tokenizers import Tokenizer as _HFTok
    hf = _HFTok.from_file(str(tok_path / f"{name}.json"))
    # hugging face gives back an encoding object so just keep the ids
    encode = lambda t: hf.encode(t).ids
    unk_id = hf.token_to_id("[UNK]")
    # ids of the special tokens so they can be skipped
    specials = {hf.token_to_id(t) for t in SPECIAL_TOKENS}

    if name == "wordpiece":

        # pieces inside a word start with ##
        def wp_bytes(i):

            if i in specials:
                return None

            piece = hf.id_to_token(i)
            return (piece[2:] if piece.startswith("##") else piece).encode("utf-8")

        return _TokenizerHandle(encode, lambda ids: hf.decode(ids), hf.get_vocab_size(), unk_id, wp_bytes)

    if name == "word_level":

        # Whole words so the bytes are just the token unless its unk
        def wl_bytes(i):

            return None if i == unk_id else hf.id_to_token(i).encode("utf-8")

        return _TokenizerHandle(encode, lambda ids: hf.decode(ids), hf.get_vocab_size(), unk_id, wl_bytes)

    if name == "bpe_bert":

        # BPE over BERT normalised punctuation split words where </w> marks the end of a word
        def bb_bytes(i):

            if i in specials:
                return None

            piece = hf.id_to_token(i)
            return (piece[:-4] if piece.endswith("</w>") else piece).encode("utf-8")

        return _TokenizerHandle(encode, lambda ids: hf.decode(ids), hf.get_vocab_size(), unk_id, bb_bytes)

    if name in ("wordpiece_bytelevel", "bpe_punct"):

        # both write each token as bytes in GPT-2s byte to character alphabet
        # so joining the bytes gives back the exact text, hf.decode would add spaces between words
        # wordpiece_bytelevel marks a piece inside a pre-token with ▁ and has an UNK, bpe_punct has neither
        to_byte = {ch: b for b, ch in _bytes_to_unicode().items()}

        if name == "wordpiece_bytelevel":

            def tok_bytes(i):

                if i == unk_id:
                    return None

                piece = hf.id_to_token(i)
                # drop the inside word marker before turning chars back into bytes
                piece = piece[1:] if piece.startswith("▁") else piece
                return bytes(to_byte[c] for c in piece)

        else:

            unk_id = None

            def tok_bytes(i):

                if i in specials:
                    return None

                return bytes(to_byte[c] for c in hf.id_to_token(i))

        # decode by joining the raw bytes of every token
        def byte_decode(ids):

            return b"".join(tok_bytes(i) or b"" for i in ids).decode("utf-8", errors="replace")

        return _TokenizerHandle(encode, byte_decode, hf.get_vocab_size(), unk_id, tok_bytes, byte_lossless=True)

    raise ValueError(f"Unknown tokenizer: {name!r}")


def _shannon_entropy_bits(counts):
    """ Shannon entropy in bits of a frequency distribution """

    total = sum(counts.values())
    if total == 0:
        return 0.0

    # Add up minus p log p for every token
    entropy = 0.0
    for n in counts.values():

        p = n / total
        entropy -= p * math.log2(p)

    return entropy


def _renyi_efficiency(counts, vocab_size, alpha=2.0):
    """ Renyi efficiency at order alpha normalised by log2 of the vocab size """

    # alpha 1 gives back shannon entropy
    # TokEval's single strongest predictor of downstream language-model fit
    total = sum(counts.values())
    if total == 0 or vocab_size <= 1:
        return 0.0

    # special case for alpha 1 since the normal formula would divide by zero
    if abs(alpha - 1.0) < 1e-9:
        h = _shannon_entropy_bits(counts)
    else:
        sum_p_alpha = sum((n / total) ** alpha for n in counts.values())
        h = math.log2(sum_p_alpha) / (1 - alpha)

    return h / math.log2(vocab_size)


def _bigram_entropy(ids):
    """ Weighted mean of the normalised entropy of the next token given the one before """

    # each context is normalised by log2 of how many different tokens follow it
    # (see TokEval section 3.1). Low values mean highly
    # predictable sequences - a common symptom of a tokenizer not suited to this text.
    if len(ids) < 2:
        return 0.0

    # count what follows each token
    successors = {}
    for t, t_next in zip(ids, ids[1:]):

        successors.setdefault(t, Counter())[t_next] += 1

    # weight each tokens entropy by how often it shows up
    weighted_sum = 0.0
    total_bigrams = 0
    for t, next_counts in successors.items():

        n_t = sum(next_counts.values())
        distinct_successors = len(next_counts)

        if distinct_successors <= 1:
            local_entropy_norm = 0.0  # a single possible successor is perfectly predictable
        else:
            local_entropy_norm = _shannon_entropy_bits(next_counts) / math.log2(distinct_successors)

        weighted_sum += n_t * local_entropy_norm
        total_bigrams += n_t

    return weighted_sum / total_bigrams if total_bigrams else 0.0


def _levenshtein(a, b):
    """ Normal edit distance with only two rows in memory """

    # Make b the shorter one so the rows stay small
    if len(a) < len(b):
        a, b = b, a

    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):

        # build the next row from the previous one
        curr = [i] + [0] * len(b)
        for j, cb in enumerate(b, 1):

            cost = 0 if ca == cb else 1
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)

        prev = curr

    return prev[-1]


def evaluate_tokenizer(handle, text):

    # byte count is needed for bytes per token and throughput
    n_bytes = len(text.encode("utf-8"))

    # throughput is timed over the whole sample in one call, same way evaluate_lm.py and
    # train_lm.py encode their corpora
    t0 = time.perf_counter()
    ids = handle.encode(text)
    encode_s = time.perf_counter() - t0
    t0 = time.perf_counter()
    handle.decode(ids)
    decode_s = time.perf_counter() - t0

    # Basic counts used by most of the metrics
    n_tokens = len(ids)
    n_chars = len(text)
    n_words = len(text.split())

    # how often each token id appears
    counts = Counter(ids)

    # average token rank: rank 1 = most frequent token in this corpus, averaged over occurrences
    rank_of = {}
    for r, (tid, _) in enumerate(counts.most_common()):

        rank_of[tid] = r + 1

    avg_rank = sum(rank_of[t] for t in ids) / n_tokens if n_tokens else 0.0

    # oov rate stays None if theres no unk token
    oov_rate = None
    if handle.unk_id is not None and n_tokens:
        oov_rate = round(counts.get(handle.unk_id, 0) / n_tokens, 6)

    # round trip on 200 evenly spaced windows of 200 characters
    # cheap correctness check as much as a metric since it catches silent tokenizer bugs
    sample_len = 200
    if len(text) <= sample_len:
        windows = [text] if text else []
    else:
        # Spread the windows evenly across the text
        step = max(1, (len(text) - sample_len) // 200)
        windows = [text[i:i + sample_len] for i in range(0, len(text) - sample_len, step)][:200]

    # count perfect round trips and add up the char error rate
    exact_matches = 0
    total_cer = 0.0
    for w in windows:

        reconstructed = handle.decode(handle.encode(w))
        if reconstructed == w:
            exact_matches += 1
        if len(w) > 0:
            total_cer += _levenshtein(w, reconstructed) / len(w)

    if windows:
        detok = {"exact_match_rate": round(exact_matches / len(windows), 4),
                 "mean_char_error_rate": round(total_cer / len(windows), 6), "n_samples": len(windows)}
    else:
        detok = {"exact_match_rate": None, "mean_char_error_rate": None, "n_samples": 0}

    # share of token occurrences whose bytes are a complete UTF-8 sequence on their own (TokEval 3.4)
    # special tokens with no text like [UNK] are left out
    complete = 0
    total = 0
    for tid, n in counts.items():

        b = handle.token_bytes(tid)
        if b is None:
            continue

        total += n
        # if the bytes decode on their own the token is a complete character
        try:
            b.decode("utf-8")
            complete += n
        except UnicodeDecodeError:
            pass

    utf8_complete = round(complete / total, 6) if total else None

    # share of characters whose bytes are split between tokens (TokEval 3.4)
    # with 100% UTF-8 completeness nothing can be split, otherwise it needs a byte lossless tokenizer
    # Count the characters that take more than one byte
    n_multibyte = sum(1 for ch in text if ord(ch) > 0x7F)

    if utf8_complete == 1.0:
        split_stats = {"char_split_rate": 0.0, "multibyte_char_split_rate": 0.0, "n_multibyte_chars": n_multibyte}

    elif not handle.byte_lossless:
        split_stats = {"char_split_rate": None, "multibyte_char_split_rate": None, "n_multibyte_chars": n_multibyte}

    else:

        # where each token ends in the byte string
        boundaries = set()
        offset = 0
        for tid in ids:

            offset += len(handle.token_bytes(tid))
            boundaries.add(offset)

        if offset != len(text.encode("utf-8")):
            raise ValueError("token bytes don't concatenate back to the input - not byte-lossless")

        # a character is split if a token boundary falls inside its bytes
        split = 0
        pos = 0
        for ch in text:

            width = len(ch.encode("utf-8"))
            if width > 1 and any((pos + k) in boundaries for k in range(1, width)):
                split += 1
            pos += width

        split_stats = {
            "char_split_rate": round(split / len(text), 6) if text else 0.0,
            "multibyte_char_split_rate": round(split / n_multibyte, 6) if n_multibyte else 0.0,
            "n_multibyte_chars": n_multibyte,
        }

    # put every metric into one dict for the json file
    return {
        "n_chars": n_chars,
        "n_bytes": n_bytes,
        "n_tokens": n_tokens,
        "n_words": n_words,
        "vocab_size": handle.vocab_size,
        "compression_rate": round(n_chars / n_tokens, 4) if n_tokens else 0.0,
        "bytes_per_token": round(n_bytes / n_tokens, 4) if n_tokens else 0.0,
        "fertility_tokens_per_word": round(n_tokens / n_words, 4) if n_words else 0.0,
        "vocab_utilisation": round(len(counts) / handle.vocab_size, 6) if handle.vocab_size else 0.0,
        "avg_token_rank": round(avg_rank, 2),
        "unigram_entropy_bits": round(_shannon_entropy_bits(counts), 4),
        "bigram_entropy_normalised": round(_bigram_entropy(ids), 4),
        "renyi_efficiency_alpha2": round(_renyi_efficiency(counts, handle.vocab_size, alpha=2.0), 4),
        "oov_rate": oov_rate,
        **{f"detok_{k}": v for k, v in detok.items()},
        "utf8_completeness": utf8_complete,
        **split_stats,
        "encode_mb_per_s": round(n_bytes / 1e6 / encode_s, 4) if encode_s > 0 else None,
        "encode_chars_per_s": round(n_chars / encode_s) if encode_s > 0 else None,
        "decode_mb_per_s": round(n_bytes / 1e6 / decode_s, 4) if decode_s > 0 else None,
        "decode_tokens_per_s": round(n_tokens / decode_s) if decode_s > 0 else None,
    }


def main():

    # Command line options for picking domains and tokenizers
    parser = argparse.ArgumentParser(description="Compute intrinsic tokenizer quality metrics (CPU-only).")
    parser.add_argument("--domain", nargs="+", default=DOMAINS, choices=DOMAINS)
    parser.add_argument("--tokenizer", nargs="+", default=TOKENIZERS, choices=TOKENIZERS)
    parser.add_argument("--corpus-dir", default="corpus")
    parser.add_argument("--tokenizer-dir", default="trained_tokenizers")
    parser.add_argument("--max-chars", type=int, default=2_000_000,
                        help="Cap corpus sample size for speed (0 = use the full test file).")
    args = parser.parse_args()

    # paths are relative to the src folder
    src_dir = Path(__file__).resolve().parent.parent
    corpus_dir = src_dir / args.corpus_dir
    tok_dir = src_dir / args.tokenizer_dir

    # loop over each domain
    results = {}
    for domain in args.domain:

        results[domain] = {}
        corpus_file = corpus_dir / CORPUS_TEST_FILES[domain]
        if not corpus_file.exists():

            print(f"  SKIP {domain}: corpus file not found ({corpus_file.name})")
            continue

        # Only keep the first max_chars characters so it runs quicker
        text = corpus_file.read_text(encoding="utf-8")
        if args.max_chars > 0:
            text = text[:args.max_chars]

        print(f"\nDomain: {domain.upper()}  ({corpus_file.name}, {len(text):,} chars)")

        # score every tokenizer on this domain
        for tok_name in args.tokenizer:

            if not (tok_dir / domain).exists():

                print(f"  {tok_name:<16}  no trained tokenizer - skipping")
                results[domain][tok_name] = {"status": "missing"}
                continue

            try:
                handle = load_tokenizer_handle(tok_name, domain, tok_dir)
                metrics = evaluate_tokenizer(handle, text)
                metrics["status"] = "ok"
                results[domain][tok_name] = metrics
                print(f"  {tok_name:<16}  compression={metrics['compression_rate']:.3f}"
                      f"  fertility={metrics['fertility_tokens_per_word']:.3f}"
                      f"  renyi_eff={metrics['renyi_efficiency_alpha2']:.4f}")
            except Exception as exc:
                print(f"  {tok_name:<16}  ERROR: {exc}", file=sys.stderr)
                results[domain][tok_name] = {"status": "error", "error": str(exc)}

    # Save the raw results as json
    out_dir = src_dir / "language_model"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "tokenizer_eval.json").write_text(json.dumps(results, indent=2), encoding="utf-8")

    # text table with two blocks per domain, the quality metrics then fidelity and speed
    pct = lambda value, digits=2: f"{value*100:.{digits}f}" if value is not None else "n/a"
    col_w = 16
    header = (
        f"{'Tokenizer':<{col_w}}  {'CompRate':>8}  {'Fertility':>9}  {'VocabUtil':>9}"
        f"  {'UniEnt':>7}  {'BiEnt':>6}  {'RenyiEff':>8}  {'OOV%':>6}  {'RTMatch%':>8}  {'CER':>7}"
    )
    # second block per domain: encoding fidelity (TokEval 3.4) + speed
    header2 = (
        f"{'Tokenizer':<{col_w}}  {'Bytes/Tok':>9}  {'UTF8Comp%':>9}  {'CharSplit%':>10}"
        f"  {'MBCharSplit%':>12}  {'Enc MB/s':>9}  {'Dec MB/s':>9}"
    )
    sep = "-" * len(header)
    lines = []

    # build the table rows for each domain
    for domain, tok_results in sorted(results.items()):

        lines += [f"\nDomain: {domain.upper()}", sep, header, sep]

        for tok_name, res in sorted(tok_results.items()):

            # tokenizers that failed or are missing just show their status
            if res.get("status") != "ok":

                lines.append(f"  {tok_name:<{col_w-2}}  {res.get('status', 'error'):>8}")
                continue

            lines.append(
                f"  {tok_name:<{col_w-2}}"
                f"  {res['compression_rate']:>8.3f}"
                f"  {res['fertility_tokens_per_word']:>9.3f}"
                f"  {res['vocab_utilisation']:>9.4f}"
                f"  {res['unigram_entropy_bits']:>7.3f}"
                f"  {res['bigram_entropy_normalised']:>6.3f}"
                f"  {res['renyi_efficiency_alpha2']:>8.4f}"
                f"  {pct(res['oov_rate']):>6}"
                f"  {res['detok_exact_match_rate']*100:>7.2f}"
                f"  {res['detok_mean_char_error_rate']:>7.4f}"
            )

        lines += [sep, header2, sep]

        # Second block goes over the same tokenizers again
        for tok_name, res in sorted(tok_results.items()):

            if res.get("status") != "ok":
                continue

            lines.append(
                f"  {tok_name:<{col_w-2}}"
                f"  {res['bytes_per_token']:>9.3f}"
                f"  {pct(res['utf8_completeness']):>9}"
                f"  {pct(res['char_split_rate'], 4):>10}"
                f"  {pct(res['multibyte_char_split_rate']):>12}"
                f"  {res['encode_mb_per_s']:>9.3f}"
                f"  {res['decode_mb_per_s']:>9.3f}"
            )

        lines.append(sep)

    # write the table out and print it
    table = "\n".join(lines)
    (out_dir / "tokenizer_eval_table.txt").write_text(table, encoding="utf-8")

    print(table)
    print(f"\nResults saved to {out_dir}/tokenizer_eval.json")
    print(f"Table saved to   {out_dir}/tokenizer_eval_table.txt")


if __name__ == "__main__":
    main()
