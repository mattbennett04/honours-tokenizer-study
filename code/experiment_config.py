""" Shared experiment settings used by every training and evaluation script """

# change things here once instead of in every script
# eg switching the noisy domains to the _high files
DOMAINS = ["nl", "code", "noisy_nl", "noisy_code", "mixed"]

# the tokenizers in the LM grid
# plain bpe was dropped from the grid but the GUI can still train and evaluate it so it stays loadable
GRID_TOKENIZERS = ["byte_level_bpe", "wordpiece", "unigram", "word_level"]

# pre-tokenisation ablation tokenizers, each swaps one part of a grid pipeline
# wordpiece_bytelevel is WordPiece with the lossless byte-level set-up
# bpe_bert is BPE with the BERT set-up that lowercases and splits on punctuation
# bpe_punct is byte-level BPE that also splits off punctuation but keeps case and whitespace
ABLATION_TOKENIZERS = ["wordpiece_bytelevel", "bpe_bert", "bpe_punct"]
ABLATION_DOMAINS = ["nl", "code"]

# train_tokenizers.py trains these by default
ALL_TOKENIZERS = ["bpe"] + GRID_TOKENIZERS

# everything a language model can be trained and evaluated with
LM_TOKENIZERS = ALL_TOKENIZERS + ABLATION_TOKENIZERS

# domain names dont always match the file names since the noisy domains use the medium noise level
TRAIN_FILES = {
    "nl": "nl_train.txt",
    "code": "code_train.txt",
    "noisy_nl": "nl_train_medium.txt",
    "noisy_code": "code_train_medium.txt",
    "mixed": "mixed_60_40_train.txt",
}

# test files follow the same naming as the train ones
TEST_FILES = {
    "nl": "nl_test.txt",
    "code": "code_test.txt",
    "noisy_nl": "nl_test_medium.txt",
    "noisy_code": "code_test_medium.txt",
    "mixed": "mixed_60_40_test.txt",
}

# clean domain, noisy domain and label for every clean vs noisy comparison
NOISE_PAIRS = [
    ("nl", "noisy_nl", "NL: clean vs noisy"),
    ("code", "noisy_code", "Code: clean vs noisy"),
]

# Labels in sentence case like the report text
DOMAIN_LABELS = {
    "nl": "NL",
    "code": "Code",
    "noisy_nl": "Noisy NL",
    "noisy_code": "Noisy code",
    "mixed": "Mixed",
}

# Nice names for each tokenizer in the plots and tables
TOKENIZER_LABELS = {
    "bpe": "BPE",
    "byte_level_bpe": "Byte-level BPE",
    "wordpiece": "WordPiece",
    "unigram": "Unigram",
    "word_level": "Word-level",
    "wordpiece_bytelevel": "WordPiece (byte-level pre-tok.)",
    "bpe_bert": "BPE (BERT pre-tok.)",
    "bpe_punct": "Byte-level BPE (punct. split)",
}
