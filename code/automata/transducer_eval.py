""" Evaluates the automata-based tokenizer (RQ4) against the byte-level BPE it is built from """

# For each domain, the merge rules of trained_tokenizers/<domain>/byte_level_bpe.model are turned into
# the token DFA of Berglund et al. (mergeAlg.merge_all) and that DFA into their subsequential tokenizing
# transducer (tokenizers/transducer/transducer.py). Both tokenizers then encode the same test text.
# CPU-only, needs only the trained tokenizers and the test corpus.
#
# Metrics per domain:
#   - construction: the merge-by-merge token DFA (states, transitions, build time, memory) and the
#     transducer. The transducer is built one state at a time the first time the text reaches it,
#     so its size is the number of states the test text needed
#   - equivalence: share of pre-tokenized chunks and of documents where the transducer gives exactly
#     the same token ids as byte-level BPE, and the ratio of total token counts. The construction is
#     exact so this should be 100 percent, and it is checked rather than assumed
#   - losslessness: whether the transducer's output bytes join back into the input bytes
#   - speed: encoding throughput (MB/s) on the same text, median over --repeats runs, for
#       * byte-level BPE (minbpe, pure Python)
#       * the transducer with dict rows, on its first pass (building its states) and once built
#       * the same transducer with its rows as lists of integers (cheaper lookups)
#       * tiktoken built from the same merge ranks - exact BPE with a Rust encoder
#       * the other grid tokenizers (WordPiece, Unigram, Word-Level) as reference points
#
# The byte-level tokenizers get the same GPT-4 regex pre-split, because byte-level BPE never merges
# across chunk boundaries and the transducer tokenizes one chunk at a time. The split is timed
# separately so the transducer's own speed can be read without it.

import argparse
import json
import statistics
import sys
import time
import tracemalloc
from datetime import datetime, timezone
from pathlib import Path

import regex

# find the src folder and the transducer code
_SRC = Path(__file__).resolve().parent.parent
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))
sys.path.insert(0, str(_SRC / "tokenizers" / "transducer"))

from DFA_class import BPE_DFA
from mergeAlg import merge_all, remove_unreachable
from transducer import build_subsequential_transducer, run_transducer

from experiment_config import DOMAINS, TEST_FILES, DOMAIN_LABELS, TOKENIZER_LABELS
from tokenizers.byte_level_bpe import RegexTokenizer

SEPARATOR = "<|endofdoc|>"
# the other grid tokenizers timed next to the transducer
REFERENCE_TOKENIZERS = ["wordpiece", "unigram", "word_level"]

SPEED_COLUMNS = [("byte_level_bpe", "BPE(py)"), ("transducer_first_pass", "Tr(1st)"), ("transducer_dict", "Tr(dict)"), ("transducer_array", "Tr(array)"),
                 ("tiktoken_same_merges", "tiktoken"), ("wordpiece", "WordPiece"), ("unigram", "Unigram"),
                 ("word_level", "WordLvl")]


def load_byte_level_bpe(tokenizer_dir, domain):

    # Load the saved byte level bpe model
    tok = RegexTokenizer()
    tok.load(str(tokenizer_dir / domain / "byte_level_bpe.model"))

    # load() reads the split pattern but doesnt recompile it so do it here
    if tok.pattern:
        tok.compiled_pattern = regex.compile(tok.pattern)

    return tok


def extract_byte_rules(tok):
    """ The merges as byte pairs in the order they were learned """

    # merges are stored as (id, id) -> new id so sorting by the new id gives the training order
    ordered = sorted(tok.merges.items(), key=lambda item: item[1])

    return [(tok.vocab[left], tok.vocab[right]) for (left, right), _ in ordered]


def make_bytes_to_id(tok):
    """ Map every vocab entry back to its id, the first id wins if two decode to the same bytes """

    bytes_to_id = {}
    for idx, token_bytes in sorted(tok.vocab.items()):

        bytes_to_id.setdefault(token_bytes, idx)

    return bytes_to_id


def build_dfa(byte_rules):
    """ Build the merge by merge DFA starting from one accepting state that loops on every byte """

    alphabet = [bytes([i]) for i in range(256)]
    dfa = BPE_DFA(
        alphabet=alphabet,
        states=["q0"],
        transitions={"q0": {symbol: "q0" for symbol in alphabet}},
        start_state="q0",
        accepting_states=["q0"],
    )

    # time the merges and track memory
    tracemalloc.start()
    start = time.perf_counter()
    merge_all(dfa, byte_rules)
    # the states nothing points to anymore are dropped since the transducer never visits them
    remove_unreachable(dfa)
    seconds = time.perf_counter() - start
    retained, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    # Size and cost of the dfa
    stats = {
        "states": len(dfa.states),
        "transitions": sum(len(d) for d in dfa.transitions.values()),
        "build_seconds": round(seconds, 3),
        "build_peak_mb": round(peak / 1024 ** 2, 2),
        "retained_mb": round(retained / 1024 ** 2, 2),
    }

    return dfa, stats


def build_transducer(dfa):
    """ Set up the transducer for this DFA and record the time and memory it takes """

    # only the start state exists after this, the rest is built as the text needs it
    tracemalloc.start()
    start = time.perf_counter()
    transducer = build_subsequential_transducer(dfa)
    seconds = time.perf_counter() - start
    retained, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    stats = {
        "setup_seconds": round(seconds, 3),
        "setup_peak_mb": round(peak / 1024 ** 2, 2),
        "setup_kept_mb": round(retained / 1024 ** 2, 2),
    }

    return transducer, stats


def transducer_size(transducer):
    """ How many states and transitions have been built so far and how many output a token """

    n_emitting = 0
    for row in transducer.rows:

        for _, output in row.values():

            if output:
                n_emitting += 1

    n_transitions = transducer.num_transitions()

    return {
        "states": transducer.num_states(),
        "transitions": n_transitions,
        "emitting_transitions": n_emitting,
        "emitting_density": round(n_emitting / n_transitions, 6) if n_transitions else 0,
    }


def to_array_transducer(transducer, bytes_to_id):
    """ The same transducer with each row as two lists indexed by byte value """

    # one list has the next state and the other the token ids to output
    # same states and outputs so the timing difference is only the data structure
    # a row is filled from the dict version the first time a state is reached
    array_t = {"transducer": transducer, "bytes_to_id": bytes_to_id, "next_state": [[None] * 256],
               "outputs": [[None] * 256], "final_output": [tuple(bytes_to_id[t] for t in transducer.final[0])]}

    return array_t, {}


def _array_edge(array_t, q, b):
    """ Copy one transition over from the dict version, building it there first if needed """

    transducer = array_t["transducer"]
    to_id = array_t["bytes_to_id"]
    edge = transducer.rows[q].get(b)
    if edge is None:
        edge = transducer._build_transition(q, b)

    # make room for any state the dict version has built since
    while len(array_t["next_state"]) < transducer.num_states():

        array_t["next_state"].append([None] * 256)
        array_t["outputs"].append([None] * 256)
        array_t["final_output"].append(tuple(to_id[t] for t in transducer.final[len(array_t["final_output"])]))

    array_t["next_state"][q][b] = edge[0]
    array_t["outputs"][q][b] = tuple(to_id[t] for t in edge[1])


def run_array_transducer(array_t, data):

    next_state = array_t["next_state"]
    outputs = array_t["outputs"]
    q = 0
    ids = []

    # one lookup per byte
    for b in data:

        nq = next_state[q][b]
        # copy the transition over the first time its used
        if nq is None:
            _array_edge(array_t, q, b)
            nq = next_state[q][b]

        emit = outputs[q][b]  # tokens to output for this byte
        if emit:
            ids.extend(emit)
        q = nq  # move to the next state

    # flush whatever is left at the end
    ids.extend(array_t["final_output"][q])

    return ids


def build_tiktoken(tok, bytes_to_id):
    """ tiktoken with the same merge ranks so its the same BPE but with a Rust encoder """

    # tiktoken merges the lowest ranked pair whose joined bytes are in the vocab
    # with each rank set to the minbpe id thats the same BPE
    # returns None if tiktoken is missing or doesnt accept the vocab
    try:
        import tiktoken
    except ImportError:
        print("    tiktoken not installed - skipping", file=sys.stderr)
        return None

    # tiktoken needs every byte string to have its own id
    if len(bytes_to_id) != len(tok.vocab):

        print("    duplicate byte strings in the vocabulary - skipping tiktoken", file=sys.stderr)
        return None

    try:
        return tiktoken.Encoding(name="byte_level_bpe_eval", pat_str=tok.pattern,
                                 mergeable_ranks=dict(bytes_to_id), special_tokens={})
    except Exception as err:
        print(f"    tiktoken could not load the vocabulary ({err}) - skipping", file=sys.stderr)
        return None


def encode_with_transducer(transducer, chunks, bytes_to_id):

    ids = []
    # Run each chunk through the transducer and turn the tokens into ids
    for chunk in chunks:

        for token in run_transducer(transducer, chunk.encode("utf-8")):

            ids.append(bytes_to_id[token])

    return ids


def encode_with_array_transducer(array_t, chunks):

    ids = []
    for chunk in chunks:

        ids.extend(run_array_transducer(array_t, chunk.encode("utf-8")))

    return ids


def encode_with_bpe(tok, chunks):
    """ Same loop as encode_ordinary but on chunks that are already split """

    # so the byte level tokenizers are timed on exactly the same work
    ids = []
    for chunk in chunks:

        ids.extend(tok._encode_chunk(chunk.encode("utf-8")))

    return ids


def compare_outputs(tok, transducer, array_t, bytes_to_id, docs, tik):
    """ Check how often the transducer gives the same tokens as BPE """

    # counters for chunks docs and tokens
    n_chunks = 0
    n_chunks_same = 0
    n_docs = 0
    n_docs_same = 0
    bpe_tokens = 0
    transducer_tokens = 0
    lossless = True
    array_matches_dict = True
    tik_docs_same = 0

    for doc in docs:

        doc_same = True
        doc_bpe_ids = []

        # go through every pre tokenized chunk
        for chunk in tok.compiled_pattern.findall(doc):

            chunk_bytes = chunk.encode("utf-8")
            bpe_ids = tok._encode_chunk(chunk_bytes)
            out = run_transducer(transducer, chunk_bytes)

            # the output has to join back into the input
            if b"".join(out) != chunk_bytes:
                lossless = False

            # Turn the transducer tokens into ids and check the array version agrees
            t_ids = [bytes_to_id[token] for token in out]
            if run_array_transducer(array_t, chunk_bytes) != t_ids:
                array_matches_dict = False

            doc_bpe_ids.extend(bpe_ids)
            n_chunks += 1
            bpe_tokens += len(bpe_ids)
            transducer_tokens += len(t_ids)

            # see if this chunk matched bpe exactly
            if t_ids == bpe_ids:
                n_chunks_same += 1
            else:
                doc_same = False

        # a doc only counts if every chunk in it matched
        n_docs += 1
        n_docs_same += doc_same

        # tiktoken does its own split so it gets compared on whole documents
        if tik is not None and tik.encode_ordinary(doc) == doc_bpe_ids:
            tik_docs_same += 1

    # Work out the percentages and ratios
    return {
        "docs": n_docs,
        "chunks": n_chunks,
        "pct_chunks_identical": round(100 * n_chunks_same / n_chunks, 4) if n_chunks else None,
        "pct_docs_identical": round(100 * n_docs_same / n_docs, 2) if n_docs else None,
        "bpe_tokens": bpe_tokens,
        "transducer_tokens": transducer_tokens,
        "token_count_ratio": round(transducer_tokens / bpe_tokens, 6) if bpe_tokens else None,
        "lossless": lossless,
        "array_matches_dict": array_matches_dict,
        "tiktoken_pct_docs_identical_to_bpe": round(100 * tik_docs_same / n_docs, 2) if (tik and n_docs) else None,
    }


def time_median(fn, repeats):

    times = []
    # run the function a few times and keep the median
    for _ in range(repeats):

        start = time.perf_counter()
        fn()
        times.append(time.perf_counter() - start)

    return statistics.median(times)


def measure_speed(tok, transducer, array_t, bytes_to_id, tik, references, text, repeats, cold_seconds):
    """ Encoding speed of every encoder on the same text """

    # mb_per_s includes the regex split which is what a user would see
    # encode_only leaves the split out for the three that share it
    # tiktoken and the reference tokenizers split the text themselves so only their full speed is there
    # size of the text in megabytes
    n_mb = len(text.encode("utf-8")) / 1024 ** 2
    chunks = tok.compiled_pattern.findall(text)

    # Time the regex split on its own
    split_s = time_median(lambda: tok.compiled_pattern.findall(text), repeats)
    shared = {
        "byte_level_bpe": time_median(lambda: encode_with_bpe(tok, chunks), repeats),
        "transducer_dict": time_median(lambda: encode_with_transducer(transducer, chunks, bytes_to_id), repeats),
        "transducer_array": time_median(lambda: encode_with_array_transducer(array_t, chunks), repeats),
    }

    # encoders that do their own split
    own_split = {}
    if tik is not None:
        own_split["tiktoken_same_merges"] = time_median(lambda: tik.encode_ordinary(text), repeats)
    for name, handle in references.items():

        own_split[name] = time_median(lambda: handle.encode(text), repeats)

    speeds = {"text_mb": round(n_mb, 3), "repeats": repeats, "regex_split_seconds": round(split_s, 3)}

    # add the split time back on for the full speed
    for name, seconds in shared.items():

        speeds[name] = {"seconds": round(seconds + split_s, 3),
                        "mb_per_s": round(n_mb / (seconds + split_s), 4),
                        "encode_only_mb_per_s": round(n_mb / seconds, 4)}

    for name, seconds in own_split.items():

        speeds[name] = {"seconds": round(seconds, 3), "mb_per_s": round(n_mb / seconds, 4)}

    # the first pass over the text that also built the transducer states
    speeds["transducer_first_pass"] = {"seconds": round(cold_seconds + split_s, 3),
                                       "mb_per_s": round(n_mb / (cold_seconds + split_s), 4),
                                       "encode_only_mb_per_s": round(n_mb / cold_seconds, 4)}

    # How many times faster the transducer is than bpe
    speeds["speedup_first_pass_vs_bpe"] = round(shared["byte_level_bpe"] / cold_seconds, 2)
    speeds["speedup_dict_vs_bpe"] = round(shared["byte_level_bpe"] / shared["transducer_dict"], 2)
    speeds["speedup_array_vs_bpe"] = round(shared["byte_level_bpe"] / shared["transducer_array"], 2)

    return speeds


def main():

    parser = argparse.ArgumentParser(description="Compare the automata-based tokenizer with byte-level BPE (CPU-only).")
    parser.add_argument("--domain", nargs="+", default=DOMAINS, choices=DOMAINS)
    parser.add_argument("--corpus-dir", default="corpus")
    parser.add_argument("--tokenizer-dir", default="trained_tokenizers")
    parser.add_argument("--output-dir", default="language_model")
    parser.add_argument("--max-chars", type=int, default=2_000_000,
                        help="Characters of each test file used for the speed test (same cut as tokenizer_eval.py).")
    parser.add_argument("--max-docs", type=int, default=500,
                        help="Documents compared token by token in the equivalence check.")
    parser.add_argument("--repeats", type=int, default=3,
                        help="Timing runs per tokenizer; the median is reported.")
    parser.add_argument("--no-references", action="store_true",
                        help="Skip timing WordPiece, Unigram and Word-Level.")
    args = parser.parse_args()

    # paths are from the src folder
    corpus_dir = _SRC / args.corpus_dir
    tok_dir = _SRC / args.tokenizer_dir
    out_dir = _SRC / args.output_dir

    results = {}
    # Run everything once per domain
    for domain in args.domain:

        model_path = tok_dir / domain / "byte_level_bpe.model"
        test_path = corpus_dir / TEST_FILES[domain]
        # skip the domain if the model or test file is missing
        if not model_path.exists() or not test_path.exists():

            print(f"  SKIP {domain}: {model_path.name if not model_path.exists() else test_path.name} not found")
            continue

        print(f"\n=== {DOMAIN_LABELS[domain]} ===")
        # load bpe and get its merges and vocab lookup
        tok = load_byte_level_bpe(tok_dir, domain)
        byte_rules = extract_byte_rules(tok)
        bytes_to_id = make_bytes_to_id(tok)
        print(f"  Merges: {len(byte_rules):,}")

        # the token DFA of Berglund et al built merge by merge
        print("  Building merge-by-merge token DFA ...")
        dfa, dfa_stats = build_dfa(byte_rules)
        print(f"    states={dfa_stats['states']:,}  transitions={dfa_stats['transitions']:,}  "
              f"{dfa_stats['build_seconds']:.1f} s  {dfa_stats['build_peak_mb']:.1f} MB peak")

        transducer, t_stats = build_transducer(dfa)

        # Make the list version of the same transducer
        array_t, _ = to_array_transducer(transducer, bytes_to_id)

        tik = build_tiktoken(tok, bytes_to_id)  # None if tiktoken cant be used

        # the other tokenizers for the speed comparison
        references = {}
        if not args.no_references:

            from evaluation.tokenizer_eval import load_tokenizer_handle
            for name in REFERENCE_TOKENIZERS:

                try:
                    references[name] = load_tokenizer_handle(name, domain, tok_dir)
                except Exception as err:
                    print(f"    could not load {name} ({err}) - skipping", file=sys.stderr)

        # cut the test text and split it into documents
        text = test_path.read_text(encoding="utf-8")[:args.max_chars]
        docs = [d.strip() for d in text.split(SEPARATOR) if d.strip()][:args.max_docs]

        # first pass over the text builds the transducer states it needs, timed and memory traced
        chunks = tok.compiled_pattern.findall(text)
        tracemalloc.start()
        start = time.perf_counter()
        encode_with_transducer(transducer, chunks, bytes_to_id)
        cold_seconds = time.perf_counter() - start
        kept, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        t_stats.update(transducer_size(transducer))
        t_stats["first_pass_seconds"] = round(cold_seconds, 3)
        t_stats["first_pass_peak_mb"] = round(peak / 1024 ** 2, 2)
        t_stats["first_pass_kept_mb"] = round(kept / 1024 ** 2, 2)
        print(f"  Transducer states built for the text: {t_stats['states']:,}  ({cold_seconds:.1f} s first pass, "
              f"{t_stats['first_pass_kept_mb']:.0f} MB kept)")

        # Check the transducer gives the same tokens as bpe
        print(f"  Comparing token ids on {len(docs):,} documents ...")
        equivalence = compare_outputs(tok, transducer, array_t, bytes_to_id, docs, tik)
        print(f"    chunks identical={equivalence['pct_chunks_identical']:.2f}%  "
              f"docs identical={equivalence['pct_docs_identical']:.1f}%  "
              f"token ratio={equivalence['token_count_ratio']:.4f}  lossless={equivalence['lossless']}  "
              f"array==dict={equivalence['array_matches_dict']}  "
              f"tiktoken==BPE docs={equivalence['tiktoken_pct_docs_identical_to_bpe']}%")

        # time every tokenizer on the same text
        print(f"  Timing on {len(text):,} characters ({args.repeats} runs each) ...")
        speed = measure_speed(tok, transducer, array_t, bytes_to_id, tik, references, text, args.repeats, cold_seconds)
        summary = "  ".join(f"{TOKENIZER_LABELS.get(k, k)}={speed[k]['mb_per_s']:.2f}" for k, _ in SPEED_COLUMNS if k in speed)
        print(f"    MB/s: {summary}")

        # keep everything for this domain
        results[domain] = {
            "merges": len(byte_rules),
            "vocab_size": len(tok.vocab),
            "dfa": dfa_stats,
            "transducer": t_stats,
            "equivalence": equivalence,
            "speed": speed,
        }

    # Stop if nothing was run
    if not results:

        print("No domains evaluated.", file=sys.stderr)
        sys.exit(1)

    # save the full results as json
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {"timestamp": datetime.now(timezone.utc).isoformat(), "args": vars(args), "results": results}
    (out_dir / "transducer_eval.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    # text table, construction and agreement first then speed
    lines = []
    rule = "-" * 112
    lines.append("Token DFA, transducer and agreement with byte-level BPE")
    lines.append(rule)
    lines.append(f"{'Domain':<12}{'DFA st':>8}{'DFA trans':>12}{'DFA s':>7}{'DFA MB':>8}{'Tr st':>9}{'1st s':>7}"
                 f"{'Tr MB':>7}{'Chunks=%':>10}{'Docs=%':>8}{'Tok ratio':>11}{'Lossless':>10}")
    lines.append(rule)

    # One row per domain
    for domain, res in results.items():

        d = res["dfa"]
        t = res["transducer"]
        e = res["equivalence"]
        lines.append(
            f"{DOMAIN_LABELS.get(domain, domain):<12}{d['states']:>8,}{d['transitions']:>12,}{d['build_seconds']:>7.1f}"
            f"{d['retained_mb']:>8.0f}{t['states']:>9,}{t['first_pass_seconds']:>7.1f}{t['first_pass_kept_mb']:>7.0f}"
            f"{e['pct_chunks_identical']:>10.2f}{e['pct_docs_identical']:>8.1f}{e['token_count_ratio']:>11.4f}"
            f"{str(e['lossless']):>10}"
        )

    lines.append(rule)
    lines.append("")
    lines.append("Encoding speed (MB/s, including pre-tokenization)")
    lines.append(rule)
    lines.append(f"{'Domain':<12}" + "".join(f"{label:>11}" for _, label in SPEED_COLUMNS)
                 + f"{'Tr/BPE':>9}{'Arr/BPE':>9}")
    lines.append(rule)

    # speed row for each domain
    for domain, res in results.items():

        s = res["speed"]
        cells = "".join(f"{s[key]['mb_per_s']:>11.3f}" if key in s else f"{'n/a':>11}" for key, _ in SPEED_COLUMNS)
        lines.append(f"{DOMAIN_LABELS.get(domain, domain):<12}{cells}"
                     f"{s['speedup_dict_vs_bpe']:>8.1f}x{s['speedup_array_vs_bpe']:>8.1f}x")

    lines.append(rule)
    # join the lines and save the table
    table = "\n".join(lines)
    (out_dir / "transducer_eval_table.txt").write_text(table + "\n", encoding="utf-8")

    print("\n" + table)
    print(f"\nSaved {out_dir / 'transducer_eval.json'} and transducer_eval_table.txt")


if __name__ == "__main__":
    main()
