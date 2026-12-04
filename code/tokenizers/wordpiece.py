# Source: huggingface/tokenizers, bindings/python/py_src/tokenizers/implementations/bert_wordpiece.py
# https://github.com/huggingface/tokenizers/blob/main/bindings/python/py_src/tokenizers/implementations/bert_wordpiece.py
#
# Python equivalent of wordpiece.rs
# Greedy longest-match tokenization (BERT-style).
# Backend: HuggingFace tokenizers (Rust via PyO3).
#
# pip install tokenizers

from typing import Dict, Iterator, List, Optional, Union

from tokenizers import AddedToken, Tokenizer, decoders, trainers
from tokenizers.models import WordPiece
from tokenizers.normalizers import BertNormalizer
from tokenizers.pre_tokenizers import BertPreTokenizer
from tokenizers.processors import BertProcessing


class WordPieceTokenizer:
    """WordPiece tokenizer (BERT-style).

    Wraps the HuggingFace tokenizers WordPiece model, which is the Python
    interface to the same Rust implementation in wordpiece.rs.
    """

    def __init__(
        self,
        vocab: Optional[Union[str, Dict[str, int]]] = None,
        unk_token: str = "[UNK]",
        sep_token: str = "[SEP]",
        cls_token: str = "[CLS]",
        pad_token: str = "[PAD]",
        mask_token: str = "[MASK]",
        lowercase: bool = True,
        wordpieces_prefix: str = "##",
    ):
        if vocab is not None:
            self._tokenizer = Tokenizer(WordPiece(vocab, unk_token=unk_token))
        else:
            self._tokenizer = Tokenizer(WordPiece(unk_token=unk_token))

        for tok in [unk_token, sep_token, cls_token, pad_token, mask_token]:
            if self._tokenizer.token_to_id(tok) is not None:
                self._tokenizer.add_special_tokens([tok])

        self._tokenizer.normalizer = BertNormalizer(lowercase=lowercase)
        self._tokenizer.pre_tokenizer = BertPreTokenizer()

        if vocab is not None:
            sep_id = self._tokenizer.token_to_id(sep_token)
            cls_id = self._tokenizer.token_to_id(cls_token)
            if sep_id is None:
                raise TypeError("sep_token not found in vocabulary")
            if cls_id is None:
                raise TypeError("cls_token not found in vocabulary")
            self._tokenizer.post_processor = BertProcessing(
                (sep_token, sep_id), (cls_token, cls_id)
            )

        self._tokenizer.decoder = decoders.WordPiece(prefix=wordpieces_prefix)
        self._wordpieces_prefix = wordpieces_prefix

    """ limit_alphabet restores the upstream bert_wordpiece.py default (1000). Without it the trainer puts
    every distinct character in the corpus into the vocab before learning any subwords - Wikipedia + code
    has 6-8k distinct characters, which used up the whole 8000 vocab and left a character-level tokenizer
    with only the 5 special tokens as multi-character entries. Characters outside the kept alphabet
    become [UNK]. """
    def train(
        self,
        files: Union[str, List[str]],
        vocab_size: int = 30000,
        min_frequency: int = 2,
        special_tokens: List[str] = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"],
        show_progress: bool = True,
        limit_alphabet: int = 1000,
        initial_alphabet: List[str] = [],
    ):
        trainer = trainers.WordPieceTrainer(
            vocab_size=vocab_size,
            min_frequency=min_frequency,
            special_tokens=special_tokens,
            show_progress=show_progress,
            continuing_subword_prefix=self._wordpieces_prefix,
            limit_alphabet=limit_alphabet,
            initial_alphabet=initial_alphabet,
        )
        if isinstance(files, str):
            files = [files]
        self._tokenizer.train(files, trainer=trainer)

    def train_from_iterator(
        self,
        iterator: Union[Iterator[str], Iterator[Iterator[str]]],
        vocab_size: int = 30000,
        min_frequency: int = 2,
        special_tokens: List[str] = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"],
        show_progress: bool = True,
        limit_alphabet: int = 1000,
        initial_alphabet: List[str] = [],
        length: Optional[int] = None,
    ):
        trainer = trainers.WordPieceTrainer(
            vocab_size=vocab_size,
            min_frequency=min_frequency,
            special_tokens=special_tokens,
            show_progress=show_progress,
            continuing_subword_prefix=self._wordpieces_prefix,
            limit_alphabet=limit_alphabet,
            initial_alphabet=initial_alphabet,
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
    def from_file(vocab: str, **kwargs) -> "WordPieceTokenizer":
        vocab_dict = WordPiece.read_file(vocab)
        return WordPieceTokenizer(vocab_dict, **kwargs)
