# Source: google/sentencepiece
# https://github.com/google/sentencepiece
#
# Python equivalent of unigram.rs
# Probabilistic tokenization using the Unigram Language Model.
# Backend: SentencePiece (C++ via Python bindings).
#
# pip install sentencepiece

from typing import List, Optional
import os
import sentencepiece as spm


class UnigramTokenizer:
    """Unigram Language Model tokenizer (SentencePiece-style).

    Wraps the Google SentencePiece Unigram implementation  - the same
    algorithm as unigram.rs (HuggingFace's Unigram is derived from this).

    Supports sampling during encoding, which is useful for data augmentation
    and evaluating tokenization robustness.
    """

    def __init__(self, model_path: Optional[str] = None):
        self._sp = spm.SentencePieceProcessor()
        self._model_path = model_path
        if model_path is not None:
            self._sp.load(model_path)

    def train(
        self,
        input: str,
        model_prefix: str = "unigram",
        vocab_size: int = 8000,
        character_coverage: float = 0.9995,
    ):
        """Train a Unigram model on a text file.

        Args:
            input: Path to training text file.
            model_prefix: Prefix for output .model and .vocab files.
            vocab_size: Target vocabulary size.
            character_coverage: Fraction of characters to cover (0.9995 for
                Latin scripts, 0.9999 for CJK).
        """
        spm.SentencePieceTrainer.train(
            input=input,
            model_prefix=model_prefix,
            vocab_size=vocab_size,
            model_type="unigram",
            character_coverage=character_coverage,
        )
        self._model_path = model_prefix + ".model"
        self._sp.load(self._model_path)

    def encode(self, text: str, sample: bool = False, alpha: float = 0.1) -> List[int]:
        """Encode text to token ids.

        Args:
            text: Input string.
            sample: If True, use sampling (probabilistic tokenization).
                    Useful for data augmentation and thesis RQ4 evaluation.
            alpha: Smoothing parameter for sampling (only used when sample=True).
        """
        if sample:
            return self._sp.sample_encode_as_ids(text, -1, alpha)
        return self._sp.encode_as_ids(text)

    def encode_as_pieces(self, text: str, sample: bool = False, alpha: float = 0.1) -> List[str]:
        """Encode text to token strings (subword pieces) """
        if sample:
            return self._sp.sample_encode_as_pieces(text, -1, alpha)
        return self._sp.encode_as_pieces(text)

    def decode(self, ids: List[int]) -> str:
        return self._sp.decode_ids(ids)

    def decode_pieces(self, pieces: List[str]) -> str:
        return self._sp.decode_pieces(pieces)

    def get_vocab_size(self) -> int:
        return self._sp.get_piece_size()

    def id_to_piece(self, id: int) -> str:
        return self._sp.id_to_piece(id)

    def piece_to_id(self, piece: str) -> int:
        return self._sp.piece_to_id(piece)

    @staticmethod
    def from_file(model_path: str) -> "UnigramTokenizer":
        return UnigramTokenizer(model_path=model_path)
