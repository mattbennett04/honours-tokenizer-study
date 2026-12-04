# Small correctness tests for the automata-based tokenizer, run before transducer_eval.py so a broken
# transducer is caught on a few hundred bytes instead of after a long evaluation run.
#
# Run from code/:
#     python3 scripts/test_transducer.py        (or: python3 -m pytest scripts/test_transducer.py)
#
# What is checked:
#   1. losslessness - the transducer's output tokens always join back into the exact input bytes
#   2. every output token is in the BPE vocabulary
#   3. exact agreement with BPE on the small training/test files that ship with the transducer code
#   4. the worked examples in Berglund, Martens and van der Merwe (Example 1, and the two strings of
#      Example 7 whose tokenizations only differ after the shared prefix)
#   5. the case where greedy longest-match and BPE's merge order disagree, which the transducer now
#      has to get right
#   6. the flattened array runtime gives the same token ids as the dict runtime
#   7. states built on the first pass are reused, so a second pass builds nothing new

import sys
from pathlib import Path

# let the script import from the src folder
_SRC = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_SRC))
# and the folder with the transducer code
sys.path.insert(0, str(_SRC / "tokenizers" / "transducer"))

from transducer import (build_subsequential_transducer, run_transducer,
                        create_basic_tokenizer_from_byte_rules, extract_merges_as_bytes)
from automata.transducer_eval import build_dfa, to_array_transducer, run_array_transducer

# test inputs that come with the transducer code
TRANSDUCER_DIR = _SRC / "tokenizers" / "transducer"
TRAIN_TEXT = (TRANSDUCER_DIR / "text_for_training.txt").read_text(encoding="utf-8")
TEST_TEXTS = [(TRANSDUCER_DIR / "text_to_tokenize.txt").read_text(encoding="utf-8")] + [
    p.read_text(encoding="utf-8") for p in sorted((TRANSDUCER_DIR / "inputs_transducer").glob("*.txt"))
]
# a few extra inputs that stress the byte fallback: non-ASCII, code symbols, whitespace runs
TEST_TEXTS += ["naïve café – 東京", "def f(x):\n    return x**2  # square", "   \n\t\t  ", ""]


def _train_small_bpe(vocab_size=400):
    """ A real BPE trained on the bundled training text, small enough to train in a few seconds """

    # minbpe lives inside the transducer folder
    sys.path.insert(0, str(TRANSDUCER_DIR / "minbpe"))
    from minbpe import BasicTokenizer
    tok = BasicTokenizer()
    tok.train(TRAIN_TEXT, vocab_size)

    return tok


def _transducer_for(rules):

    # the token DFA first then the transducer on top of it like in the paper
    dfa, _ = build_dfa(rules)

    return build_subsequential_transducer(dfa)


def test_lossless_and_in_vocab():

    tok = _train_small_bpe()
    # build the transducer from the BPE merges
    transducer = _transducer_for(extract_merges_as_bytes(tok))
    vocab = set(tok.vocab.values())
    for text in TEST_TEXTS:

        # Check the output joins back to the input and every token is known
        data = text.encode("utf-8")
        out = run_transducer(transducer, data)
        assert b"".join(out) == data, f"transducer lost bytes on {text[:30]!r}"
        assert all(token in vocab for token in out), f"token outside the vocabulary on {text[:30]!r}"


def test_exact_agreement_with_bpe():

    tok = _train_small_bpe()
    transducer = _transducer_for(extract_merges_as_bytes(tok))
    total = 0
    for text in TEST_TEXTS:

        # every word on its own and then the whole text in one go
        for piece in [w for w in text.split(" ") if w] + [text]:

            total += 1
            bpe_out = [tok.vocab[i] for i in tok.encode(piece)]
            assert run_transducer(transducer, piece.encode("utf-8")) == bpe_out, f"differs from BPE on {piece[:30]!r}"

    print(f"  identical to BPE on all {total} inputs")


def test_paper_example_1():

    # Example 1 of the paper, D = [a a, a b, b c, ab c, bc ab] on aaaaacbcabc
    rules = [(b"a", b"a"), (b"a", b"b"), (b"b", b"c"), (b"ab", b"c"), (b"bc", b"ab")]
    want = [b"aa", b"aa", b"a", b"c", b"bc", b"abc"]
    bpe = create_basic_tokenizer_from_byte_rules(rules)
    transducer = _transducer_for(rules)

    assert [bpe.vocab[i] for i in bpe.encode("aaaaacbcabc")] == want
    assert run_transducer(transducer, b"aaaaacbcabc") == want


def test_paper_example_7():

    # Example 7, D = [a b, ab a], the two strings share abab but not its tokenization
    rules = [(b"a", b"b"), (b"ab", b"a")]
    transducer = _transducer_for(rules)

    assert run_transducer(transducer, b"ababa") == [b"ab", b"aba"]
    assert run_transducer(transducer, b"ababb") == [b"ab", b"ab", b"b"]


def test_merge_order_case():
    """ Merges learned in the order b+c then a+b """

    # On "abc", BPE applies b+c first and gives [a, bc]; greedy longest-match would see that "ab" is the
    # longest vocabulary prefix and give [ab, c], the transducer has to follow BPE
    rules = [(b"b", b"c"), (b"a", b"b")]
    bpe = create_basic_tokenizer_from_byte_rules(rules)
    transducer = _transducer_for(rules)

    bpe_out = [bpe.vocab[i] for i in bpe.encode("abc")]
    out = run_transducer(transducer, b"abc")
    print(f"  'abc': BPE {bpe_out}  transducer {out}")
    assert bpe_out == [b"a", b"bc"]
    assert out == [b"a", b"bc"]


def test_array_runtime_matches_dict():

    tok = _train_small_bpe()
    transducer = _transducer_for(extract_merges_as_bytes(tok))

    # first id for each byte string
    bytes_to_id = {}
    # sorted so the lowest id wins
    for idx, token_bytes in sorted(tok.vocab.items()):
        bytes_to_id.setdefault(token_bytes, idx)

    array_t, _ = to_array_transducer(transducer, bytes_to_id)
    for text in TEST_TEXTS:

        data = text.encode("utf-8")
        # Both runtimes should give the same ids
        assert run_array_transducer(array_t, data) == [bytes_to_id[t] for t in run_transducer(transducer, data)]


def test_states_are_reused():

    tok = _train_small_bpe()
    transducer = _transducer_for(extract_merges_as_bytes(tok))
    first = [run_transducer(transducer, t.encode("utf-8")) for t in TEST_TEXTS]
    built = transducer.num_states()

    # the second pass only follows transitions that already exist
    second = [run_transducer(transducer, t.encode("utf-8")) for t in TEST_TEXTS]
    assert second == first
    assert transducer.num_states() == built


if __name__ == "__main__":

    # run every test and count failures
    tests = [test_lossless_and_in_vocab, test_exact_agreement_with_bpe, test_paper_example_1,
             test_paper_example_7, test_merge_order_case, test_array_runtime_matches_dict, test_states_are_reused]
    failed = 0
    for test in tests:

        try:
            test()
            print(f"PASS  {test.__name__}")
        except AssertionError as err:
            failed += 1
            print(f"FAIL  {test.__name__}: {err}")

    sys.exit(1 if failed else 0)
