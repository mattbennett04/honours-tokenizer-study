# Source: huggingface/tokenizers, tokenizers/src/models/wordlevel/mod.rs
# https://github.com/huggingface/tokenizers/blob/main/tokenizers/src/models/wordlevel/mod.rs
#
# Python equivalent of word_level.rs
# Simple whitespace-split word lookup tokenizer (baseline).
# Backend: HuggingFace tokenizers (Rust via PyO3).
#
# pip install tokenizers

from typing import Dict, Iterator, List, Optional, Union

from tokenizers import Tokenizer, trainers
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace


class WordLevelTokenizer:
    """Word-level tokenizer  - simple word lookup, no subword splitting.

    Wraps the HuggingFace tokenizers WordLevel model, which is the Python
    interface to the same Rust implementation in word_level.rs.

    Use this as the baseline comparison in evaluation: it maps each whitespace-
    split word directly to an id, producing [UNK] for out-of-vocabulary words.
    """

    def __init__(
        self,
        vocab: Optional[Union[str, Dict[str, int]]] = None,
        unk_token: str = "[UNK]",
    ):
        if vocab is not None:
            self._tokenizer = Tokenizer(WordLevel(vocab=vocab, unk_token=unk_token))
        else:
            self._tokenizer = Tokenizer(WordLevel(unk_token=unk_token))

        self._tokenizer.pre_tokenizer = Whitespace()
        self._unk_token = unk_token

    def train(
        self,
        files: Union[str, List[str]],
        vocab_size: int = 30000,
        min_frequency: int = 1,
        special_tokens: List[str] = ["[UNK]"],
        show_progress: bool = True,
    ):
        trainer = trainers.WordLevelTrainer(
            vocab_size=vocab_size,
            min_frequency=min_frequency,
            special_tokens=special_tokens,
            show_progress=show_progress,
        )
        if isinstance(files, str):
            files = [files]
        self._tokenizer.train(files, trainer=trainer)

    def train_from_iterator(
        self,
        iterator: Union[Iterator[str], Iterator[Iterator[str]]],
        vocab_size: int = 30000,
        min_frequency: int = 1,
        special_tokens: List[str] = ["[UNK]"],
        show_progress: bool = True,
        length: Optional[int] = None,
    ):
        trainer = trainers.WordLevelTrainer(
            vocab_size=vocab_size,
            min_frequency=min_frequency,
            special_tokens=special_tokens,
            show_progress=show_progress,
        )
        self._tokenizer.train_from_iterator(iterator, trainer=trainer, length=length)

    def encode(self, text: str) -> List[int]:
        return self._tokenizer.encode(text).ids

    def decode(self, ids: List[int]) -> str:
        return self._tokenizer.decode(ids)

    def get_vocab(self) -> Dict[str, int]:
        return self._tokenizer.get_vocab()

    def save(self, path: str):
        self._tokenizer.save(path)

    @staticmethod
    def from_file(vocab_path: str, unk_token: str = "[UNK]") -> "WordLevelTokenizer":
        tokenizer = Tokenizer.from_file(vocab_path)
        obj = WordLevelTokenizer.__new__(WordLevelTokenizer)
        obj._tokenizer = tokenizer
        obj._unk_token = unk_token
        return obj
