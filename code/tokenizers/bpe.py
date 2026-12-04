# Source: karpathy/minbpe, minbpe/basic.py
# https://github.com/karpathy/minbpe/blob/master/minbpe/basic.py
#
# Pure Python equivalent of bpe.rs
# Algorithmically follows the GPT tokenizer:
# https://github.com/openai/gpt-2/blob/master/src/encoder.py
#
# Does not handle the regular expression splitting pattern.
# Does not handle any special tokens.
#
# Training uses HuggingFace's Rust BPE backend for speed.
# Each byte 0-255 is mapped to a private-use Unicode character (U+E000..U+E0FF)
# so HF's string-based trainer operates at byte level. The resulting merge rules
# are converted back to integer pairs so encode() works unchanged.

import json
import os
import tempfile

from ._tokenizer_base import Tokenizer, get_stats, merge

# Map each byte value to a unique private-use Unicode char and back
_BYTE_TO_CHAR = [chr(0xE000 + i) for i in range(256)]
_CHAR_TO_BYTE = {chr(0xE000 + i): i for i in range(256)}


class BasicTokenizer(Tokenizer):

    def __init__(self):
        super().__init__()

    def train(self, text, vocab_size, verbose=False):
        assert vocab_size >= 256

        try:
            from tokenizers import Tokenizer as _HFTok
            from tokenizers.models import BPE as _HFBPE
            from tokenizers.trainers import BpeTrainer as _BpeTrainer
        except ImportError:
            raise ImportError("pip install tokenizers  (HuggingFace Rust backend required for training)")

        # Encode the full text as private-use chars so HF sees byte-level units
        mapped = "".join(_BYTE_TO_CHAR[b] for b in text.encode("utf-8"))

        # Train with HF Rust BPE  - much faster than the pure Python loop
        # Split into chunks of ~512 chars so HF processes smaller documents.
        # Chunk size is large enough that merge boundaries are unaffected in practice.
        _CHUNK = 512
        chunks = [mapped[i:i + _CHUNK] for i in range(0, len(mapped), _CHUNK)]

        hf_tok = _HFTok(_HFBPE())
        trainer = _BpeTrainer(
            vocab_size=vocab_size,
            initial_alphabet=_BYTE_TO_CHAR,  # guarantees all 256 bytes in vocab
            special_tokens=[],
            min_frequency=0,
            show_progress=verbose,
        )
        hf_tok.train_from_iterator(chunks, trainer)

        # Extract merge rules via JSON  - the only public API for ordered merges
        tmp = tempfile.mktemp(suffix=".json")
        try:
            hf_tok.save(tmp)
            with open(tmp, encoding="utf-8") as f:
                hf_data = json.load(f)
        finally:
            if os.path.exists(tmp):
                os.unlink(tmp)

        # Convert HF string merges to minbpe integer merges
        # vocab: int -> bytes, merges: (int, int) -> int
        vocab = {i: bytes([i]) for i in range(256)}
        byte_seq_to_id = {bytes([i]): i for i in range(256)}
        merges = {}
        idx = 256

        for merge_entry in hf_data["model"]["merges"]:
            left_str, right_str = merge_entry  # stored as [str, str] pairs
            left_bytes = bytes(_CHAR_TO_BYTE[c] for c in left_str if c in _CHAR_TO_BYTE)
            right_bytes = bytes(_CHAR_TO_BYTE[c] for c in right_str if c in _CHAR_TO_BYTE)
            left_id = byte_seq_to_id.get(left_bytes)
            right_id = byte_seq_to_id.get(right_bytes)

            if left_id is not None and right_id is not None:
                merged = left_bytes + right_bytes
                merges[(left_id, right_id)] = idx
                vocab[idx] = merged
                byte_seq_to_id[merged] = idx
                idx += 1

        # save class variables
        self.merges = merges # used in encode()
        self.vocab = vocab  # used in decode()

    def decode(self, ids):
        # given ids (list of integers), return Python string
        text_bytes = b"".join(self.vocab[idx] for idx in ids)
        text = text_bytes.decode("utf-8", errors="replace")
        return text

    def encode(self, text):
        # given a string text, return the token ids
        text_bytes = text.encode("utf-8") # raw bytes
        ids = list(text_bytes) # list of integers in range 0..255
        while len(ids) >= 2:
            # find the pair with the lowest merge index
            stats = get_stats(ids)
            pair = min(stats, key=lambda p: self.merges.get(p, float("inf")))
            # subtle: if there are no more merges available, the key will
            # result in an inf for every single pair, and the min will be
            # just the first pair in the list, arbitrarily
            # we can detect this terminating case by a membership check
            if pair not in self.merges:
                break # nothing else can be merged anymore
            # otherwise let's merge the best pair (lowest merge index)
            idx = self.merges[pair]
            ids = merge(ids, pair, idx)
        return ids
