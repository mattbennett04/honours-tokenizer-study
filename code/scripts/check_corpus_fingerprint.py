# Checks that corpus/ holds the same test data the committed results were computed on.
#
# tokenizer_eval.py records, for each domain, the exact byte count of the first 2M characters of the
# test file and how many tokens each tokenizer produced for them. Re-encoding the same text with the
# unigram and word_level tokenizers (neither has been retrained) must give identical numbers, so any
# difference means corpus/ is a different copy of the data. Run this before training or evaluating
# anything on a machine whose data you haven't checked.

import json
import sys
from pathlib import Path

# Path to the src folder so the imports work
SRC = Path(__file__).resolve().parent.parent
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from experiment_config import TEST_FILES
from evaluation.tokenizer_eval import load_tokenizer_handle

SAMPLE_CHARS = 2_000_000  # tokenizer_eval.py's default --max-chars
CHECK_TOKENIZERS = ["unigram", "word_level"]


def main():

    # load the numbers that were saved when the results were made
    recorded = json.loads((SRC / "language_model" / "tokenizer_eval.json").read_text(encoding="utf-8"))
    all_match = True

    # Go through each test file
    for domain, filename in TEST_FILES.items():

        path = SRC / "corpus" / filename
        # cant check a file thats not there
        if not path.exists():

            print(f"  {domain:<11} MISSING  {path}")
            all_match = False
            continue

        # only read the same amount of text as the eval did
        with path.open(encoding="utf-8") as f:
            text = f.read(SAMPLE_CHARS)

        n_bytes = len(text.encode("utf-8"))  # size in utf8 bytes

        # same bytes and same token count as when the results were made
        for tok_name in CHECK_TOKENIZERS:

            expected = recorded[domain][tok_name]
            n_tokens = len(load_tokenizer_handle(tok_name, domain, SRC / "trained_tokenizers").encode(text))
            match = n_bytes == expected["n_bytes"] and n_tokens == expected["n_tokens"]
            all_match &= match
            print(f"  {domain:<11} {tok_name:<11} bytes {n_bytes:>9} vs {expected['n_bytes']:>9}"
                  f"   tokens {n_tokens:>8} vs {expected['n_tokens']:>8}   {'OK' if match else 'DIFFERENT'}")

    # Fail the script if any domain is different
    if all_match:
        print("\nCorpus matches the data the committed results were computed on.")
    else:
        print("\nCorpus does NOT match the data the committed results were computed on - see DATA.md.")
        sys.exit(1)


if __name__ == "__main__":
    main()
