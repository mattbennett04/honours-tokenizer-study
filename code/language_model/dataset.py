# Tokenizes a corpus file and slices it into fixed-length context windows for training.

import torch
from torch.utils.data import Dataset
from pathlib import Path


class TokenizedDataset(Dataset):
    """ Each sample is the input ids and the target ids shifted one position along """

    # can be built from a corpus file which gets tokenized here
    # or from an already tokenized ids tensor which split_train_val uses

    def __init__(self, corpus_path=None, tokenizer=None, context_len=256, max_chars=0, ids=None):

        self.context_len = context_len

        # Already tokenized so just keep the ids
        if ids is not None:

            self.data = ids
            self.n_chars = None  # unknown for a split built from a token slice
            self.n_bytes = None
            return

        corpus_path = Path(corpus_path)
        text = corpus_path.read_text(encoding="utf-8")
        # cut the text short for quick test runs
        if max_chars > 0:
            text = text[:max_chars]

        print(f"  Tokenizing {corpus_path.name} ...")
        ids = tokenizer.encode(text)
        print(f"  Tokens: {len(ids):,}  |  context_len: {context_len}")

        self.data = torch.tensor(ids, dtype=torch.long)

        # kept so callers (evaluate_lm.py) can compute tokens-per-char / bits-per-char
        # without re-reading and re-tokenizing the corpus themselves
        self.n_chars = len(text)
        # bytes as well so evaluate_lm.py can report bits per byte too
        self.n_bytes = len(text.encode("utf-8"))

    def __len__(self):

        # each window needs context_len tokens plus one more for the target
        return max(0, len(self.data) - self.context_len)

    def __getitem__(self, idx):

        # Grab one extra token so the targets can be shifted by one
        chunk = self.data[idx : idx + self.context_len + 1]
        return chunk[:-1], chunk[1:]


def split_train_val(dataset, val_fraction=0.1):
    """ Split the token sequence into a train part and a val part with a gap between them """

    # random_split() over overlapping windows would leak: a window at index i and
    # one at index i+1 share all but one token, so a random per-window split
    # scatters near-duplicates across train and val, making val_loss artificially
    # low. Cutting the raw token sequence first - with a context_len gap at the
    # boundary so no window straddles both sides - keeps train and val genuinely
    # disjoint.
    context_len = dataset.context_len
    # work out where the train part ends
    split_point = int((1 - val_fraction) * len(dataset.data))

    train_ids = dataset.data[:split_point]
    val_ids = dataset.data[split_point + context_len:]  # gap avoids any straddling window

    return TokenizedDataset(context_len=context_len, ids=train_ids), TokenizedDataset(context_len=context_len, ids=val_ids)
