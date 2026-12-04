# Builds the token DFA of Berglund et al. from a trained BPE model and sets up the transducer on it.

import argparse
import json
import sys
import time
import tracemalloc
from datetime import datetime, timezone
from pathlib import Path

# Let Python find the transducer modules
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tokenizers" / "transducer"))

from DFA_class import BPE_DFA
from mergeAlg import merge_all, remove_unreachable
from transducer import build_subsequential_transducer

# Let Python find the tokenizer implementation.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tokenizers.bpe import BasicTokenizer


def build_transducer(byte_rules):

    # Start with a trivial DFA that accepts every byte stream unchanged
    alphabet = [bytes([i]) for i in range(256)]

    dfa = BPE_DFA(
        alphabet=alphabet,
        states=["q0"],
        transitions={"q0": {symbol: "q0" for symbol in alphabet}},
        start_state="q0",
        accepting_states=["q0"],
    )

    # Apply each merge rule in order to build the full BPE automaton
    merge_all(dfa, byte_rules)
    remove_unreachable(dfa)

    # the transducer builds its own states later as text goes through it
    return dfa, build_subsequential_transducer(dfa)


def main():

    parser = argparse.ArgumentParser(description="Build a subsequential transducer from a trained BPE model.")
    parser.add_argument("model", type=Path,
                        help="Path to the BPE .model file, e.g. trained_tokenizers/nl/bpe.model.")
    args = parser.parse_args()

    # relative paths are from the repo root
    model_path = args.model
    if not model_path.is_absolute():
        model_path = Path(__file__).resolve().parent.parent / model_path

    if not model_path.exists():

        print(f"ERROR: model file not found: {model_path}", file=sys.stderr)
        sys.exit(1)

    print(f"Loading BPE model: {model_path}")
    # Load the merges and vocab from the model file
    tokenizer = BasicTokenizer()
    tokenizer.load(str(model_path))

    # Convert merge pairs from vocab IDs back to raw byte sequences
    byte_rules = [(tokenizer.vocab[left], tokenizer.vocab[right]) for left, right in tokenizer.merges]

    print(f"  Merges    : {len(byte_rules):,}")
    print(f"  Vocab size: {len(tokenizer.vocab):,}")

    print(f"\nBuilding the token DFA from {len(byte_rules):,} merge rules...")

    # time the build and track the peak memory
    tracemalloc.start()
    start = time.perf_counter()
    dfa, transducer = build_transducer(byte_rules)
    build_time_ms = round((time.perf_counter() - start) * 1000, 2)
    _, build_peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    # convert bytes to megabytes
    build_memory_mb = round(build_peak / 1024 ** 2, 3)
    state_count = len(dfa.states)

    # the size of the token DFA, the transducer itself only has its start state at this point
    transition_count = sum(len(d) for d in dfa.transitions.values())

    # print a summary
    print(f"  DFA states          : {state_count:,}")
    print(f"  Transitions (total) : {transition_count:,}")
    print(f"  Build time          : {build_time_ms:.1f} ms")
    print(f"  Build mem           : {build_memory_mb:.3f} MB")

    # add the transducer metrics to trained_tokenizers/metrics.json
    metrics_path = model_path.parent.parent / "metrics.json"
    existing = {}
    if metrics_path.exists():
        existing = json.loads(metrics_path.read_text(encoding="utf-8"))

    domain = model_path.parent.name  # nl or code
    # Store this domains results under build_transducer
    existing.setdefault("build_transducer", {})
    existing["build_transducer"][domain] = {
        "model": str(model_path),
        "merges": len(byte_rules),
        "vocab_size": len(tokenizer.vocab),
        "states": state_count,
        "transition_count": transition_count,
        "build_time_ms": build_time_ms,
        "build_memory_mb": build_memory_mb,
    }
    existing["build_transducer"]["timestamp"] = datetime.now(timezone.utc).isoformat()

    # write the updated metrics back
    metrics_path.write_text(json.dumps(existing, indent=2), encoding="utf-8")
    print(f"\nMetrics saved to {metrics_path}")


if __name__ == "__main__":
    main()
