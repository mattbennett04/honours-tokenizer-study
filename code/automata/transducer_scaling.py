""" How the automata-based tokenizer scales with the number of merges and the input, against byte-level BPE """

# Complements transducer_eval.py, which compares the full-size tokenizers at one setting. CPU-only.
#
# Four experiments per domain, all on the domain's trained byte_level_bpe.model:
#   1. vocabulary size - the token DFA and the transducer are built from the first k merges for several
#      k, recording the DFA's states, transitions, build time and memory, how many transducer states a
#      fixed text sample needs, how long that first pass takes, and encoding speed on the sample once
#      the states exist (BPE and tiktoken are cut to the same k merges so all of them use the same
#      vocabulary)
#   2. merge-by-merge DFA - mergeAlg's construction is run one merge at a time over the whole merge
#      list, recording every --dfa-step merges the states it has made, the states still reachable from
#      the start, the transitions, memory and elapsed time
#   3. chunk length - one chunk of letters of length L (as the GPT-4 split produces for a long word or
#      identifier) is encoded for L from 8 to 4096 bytes. BPE's merge loop rescans the chunk after every
#      merge, so its time should grow faster than L; the transducer does one lookup per byte
#   4. input size - encoding time for growing prefixes of the test text, to check the transducer's time
#      is linear in the input. Also records how chunk lengths are distributed in real text
#
# Results go to language_model/transducer_scaling.json (+ _table.txt) and plots/transducer/.

import argparse
import gc
import json
import os
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import regex

# Add src and the transducer folder to the path so the imports work
_SRC = Path(__file__).resolve().parent.parent
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))
sys.path.insert(0, str(_SRC / "tokenizers" / "transducer"))

from DFA_class import BPE_DFA
from mergeAlg import _single_merge
import tracemalloc
from transducer import run_transducer

from experiment_config import TEST_FILES, DOMAIN_LABELS
from tokenizers.byte_level_bpe import RegexTokenizer
from automata.transducer_eval import (load_byte_level_bpe, extract_byte_rules, make_bytes_to_id, build_dfa,
                             build_transducer, transducer_size, to_array_transducer, run_array_transducer,
                             build_tiktoken, encode_with_bpe, encode_with_transducer, encode_with_array_transducer)

# plots are optional so it still runs without matplotlib
try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ImportError:
    plt = None

# document separator in the corpus files that gets stripped out
SEPARATOR = "<|endofdoc|>"

# same colours as plot_results.py, the two transducers are both blue since they are the same automaton
# Each series has a label then a colour then a marker
SERIES = {
    "byte_level_bpe": ("Byte-level BPE (Python)", "#DE8F05", "o"),
    "tiktoken": ("tiktoken, same merges (Rust)", "#949494", "s"),
    "transducer_dict": ("Transducer (dict)", "#56B4E9", "^"),
    "transducer_array": ("Transducer (array)", "#0173B2", "v"),
    "dfa": ("DFA, reachable states", "#CC78BC", "D"),
    "dfa_unpruned": ("DFA, all states made", "#E6B8DC", "x"),
}

if plt:
    # report font and sizes
    from reporting import report_style
    report_style.apply()


def time_median(fn, repeats):

    # run it a few times and keep the median so one slow run doesnt count
    times = []
    for _ in range(repeats):

        start = time.perf_counter()
        fn()
        times.append(time.perf_counter() - start)

    return statistics.median(times)


def truncated_bpe(full, n_merges):
    """ A byte-level BPE that only knows the first n_merges merges """

    # so it has the same vocabulary as a transducer built from byte_rules[:n_merges]
    tok = RegexTokenizer(pattern=full.pattern)
    # merge ids start at 256 so this keeps only the first n_merges
    tok.merges = {pair: idx for pair, idx in full.merges.items() if idx < 256 + n_merges}
    tok.vocab = tok._build_vocab()

    return tok


# ---------------------------------------------------------------------------
# 1. vocabulary size
# ---------------------------------------------------------------------------

def vocab_scaling(full_tok, byte_rules, merge_counts, sample_text, repeats):

    rows = []
    # Size of the sample in MB for the speed numbers
    n_mb = len(sample_text.encode("utf-8")) / 1024 ** 2

    for k in merge_counts:

        print(f"    {k:>5} merges ...", end="", flush=True)
        # build the token DFA and the transducer from just the first k merges
        dfa, d_stats = build_dfa(byte_rules[:k])
        transducer, _ = build_transducer(dfa)

        tok = truncated_bpe(full_tok, k)
        bytes_to_id = make_bytes_to_id(tok)
        array_t, _ = to_array_transducer(transducer, bytes_to_id)
        tik = build_tiktoken(tok, bytes_to_id)
        chunks = tok.compiled_pattern.findall(sample_text)

        # the first pass builds the transducer states the sample needs
        tracemalloc.start()
        start = time.perf_counter()
        encode_with_transducer(transducer, chunks, bytes_to_id)
        first_pass = time.perf_counter() - start
        kept, _ = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        size = transducer_size(transducer)

        # then time all of them on the same chunks
        speeds = {
            "byte_level_bpe": n_mb / time_median(lambda: encode_with_bpe(tok, chunks), repeats),
            "transducer_dict": n_mb / time_median(lambda: encode_with_transducer(transducer, chunks, bytes_to_id), repeats),
            "transducer_array": n_mb / time_median(lambda: encode_with_array_transducer(array_t, chunks), repeats),
        }

        if tik is not None:
            # tiktoken splits the text itself so its figure is a slight underestimate next to the other three
            speeds["tiktoken"] = n_mb / time_median(lambda: tik.encode_ordinary(sample_text), repeats)

        # everything recorded for this many merges
        row = {
            "merges": k,
            "vocab_size": 256 + k,
            "vocab_bytes": sum(len(t) for t in dfa.alphabet),
            "dfa_states": d_stats["states"],
            "dfa_transitions": d_stats["transitions"],
            "dfa_build_seconds": d_stats["build_seconds"],
            "dfa_retained_mb": d_stats["retained_mb"],
            "states": size["states"],
            "transitions": size["transitions"],
            "emitting_density": size["emitting_density"],
            "first_pass_seconds": round(first_pass, 3),
            "retained_mb": round(kept / 1024 ** 2, 2),
            "encode_mb_per_s": {name: round(v, 4) for name, v in speeds.items()},
        }
        rows.append(row)
        print(f" dfa={row['dfa_states']:,} states {row['dfa_build_seconds']:.1f}s  transducer={row['states']:,} states  "
              f"array={speeds['transducer_array']:.2f} MB/s  bpe={speeds['byte_level_bpe']:.2f} MB/s")

        del dfa, transducer, array_t
        gc.collect()

    return rows


# ---------------------------------------------------------------------------
# 2. merge-by-merge DFA
# ---------------------------------------------------------------------------

def rss_mb():
    """ Resident memory of this process from /proc on Linux """

    # tracemalloc was used here first but it slowed the DFA down a lot
    # and the first full run got killed at 18 GB before its first checkpoint
    try:
        with open("/proc/self/statm") as f:
            # Second number in statm is resident pages so turn it into MB
            return int(f.read().split()[1]) * (os.sysconf("SC_PAGE_SIZE") / 1024 ** 2)
    except (OSError, ValueError):
        # fallback for when proc isnt there
        import resource
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


def count_reachable(dfa):
    """ How many states can still be reached from the start state """

    # _single_merge never deletes a state, after a merge points the u edges at the fresh copy
    # the old s2 can be left with nothing pointing at it
    transitions = dfa.transitions
    reachable = {dfa.start_state}
    stack = [dfa.start_state]

    # walk the DFA from the start state
    while stack:

        for dest in transitions.get(stack.pop(), {}).values():

            if dest not in reachable:
                reachable.add(dest)
                stack.append(dest)

    return len(reachable)


def dfa_scaling(byte_rules, step, max_merges, time_limit, memory_limit_mb):

    # Start with one state that loops on every byte
    alphabet = [bytes([i]) for i in range(256)]
    base_mb = rss_mb()
    dfa = BPE_DFA(alphabet=alphabet, states=["q0"], transitions={"q0": {s: "q0" for s in alphabet}},
                  start_state="q0", accepting_states=["q0"])

    rows = []
    stopped = "completed"
    start = time.perf_counter()
    merge_seconds = 0.0

    # apply one merge at a time
    for i, rule in enumerate(byte_rules[:max_merges]):

        t0 = time.perf_counter()
        _single_merge(dfa, rule)
        merge_seconds += time.perf_counter() - t0

        done = i + 1
        elapsed = time.perf_counter() - start

        # check memory after every merge in case it grows quickly
        used_mb = rss_mb() - base_mb
        # record a row every step merges and at the very last merge
        at_checkpoint = done % step == 0 or done == min(max_merges, len(byte_rules))
        over_memory = used_mb > memory_limit_mb

        if at_checkpoint or over_memory or elapsed > time_limit:

            rows.append({
                "merges": done,
                "states": len(dfa.states),
                "reachable_states": count_reachable(dfa),
                "transitions": sum(len(d) for d in dfa.transitions.values()),
                "seconds": round(merge_seconds, 3),
                "retained_mb": round(used_mb, 1),
            })
            print(f"    {done:>5} merges: states={rows[-1]['states']:,}  reachable={rows[-1]['reachable_states']:,}  "
                  f"transitions={rows[-1]['transitions']:,}  {merge_seconds:.1f}s  {used_mb:.0f}MB")

        if over_memory:

            stopped = f"memory limit ({memory_limit_mb:.0f} MB) after {done} merges"
            break

        if elapsed > time_limit:

            stopped = f"time limit ({time_limit:.0f}s) after {done} merges"
            break

    del dfa
    # if it ran out of merges to do it hit the max merges setting
    if stopped == "completed" and max_merges < len(byte_rules):
        stopped = f"max merges ({max_merges})"

    print(f"    stopped: {stopped}")

    return {"stopped": stopped, "checkpoints": rows}


# ---------------------------------------------------------------------------
# 3. chunk length
# ---------------------------------------------------------------------------

def chunk_length_scaling(tok, transducer, array_t, bytes_to_id, tik, text, lengths, repeats):

    rows = []

    # real letters from the corpus with everything else taken out so the whole thing is one chunk
    # like a very long word or identifier
    base = "".join(regex.findall(r"\p{L}+", text[: max(lengths) * 20]))[:max(lengths)]

    for L in lengths:

        # cut the long chunk down to length L
        chunk = base[:L]
        data = chunk.encode("utf-8")
        times = {
            "byte_level_bpe": time_median(lambda: tok._encode_chunk(data), repeats),
            "transducer_dict": time_median(lambda: [bytes_to_id[t] for t in run_transducer(transducer, data)], repeats),
            "transducer_array": time_median(lambda: run_array_transducer(array_t, data), repeats),
        }

        if tik is not None:
            times["tiktoken"] = time_median(lambda: tik.encode_ordinary(chunk), repeats)

        # save the raw times and the time per byte
        rows.append({"chars": len(chunk), "bytes": len(data),
                     "seconds": {k: v for k, v in times.items()},
                     "us_per_byte": {k: round(1e6 * v / len(data), 4) for k, v in times.items()}})
        print(f"    L={len(data):>5}  " + "  ".join(f"{k}={1e6 * v / len(data):.2f}us/B" for k, v in times.items()))

    return rows


# ---------------------------------------------------------------------------
# 4. input size
# ---------------------------------------------------------------------------

def input_size_scaling(tok, transducer, array_t, bytes_to_id, tik, text, sizes, repeats):

    rows = []
    for n in sizes:

        # Take the first n characters as the sample
        sample = text[:n]
        chunks = tok.compiled_pattern.findall(sample)
        times = {
            "byte_level_bpe": time_median(lambda: encode_with_bpe(tok, chunks), repeats),
            "transducer_dict": time_median(lambda: encode_with_transducer(transducer, chunks, bytes_to_id), repeats),
            "transducer_array": time_median(lambda: encode_with_array_transducer(array_t, chunks), repeats),
        }

        if tik is not None:
            times["tiktoken"] = time_median(lambda: tik.encode_ordinary(sample), repeats)

        rows.append({"chars": len(sample), "bytes": len(sample.encode("utf-8")),
                     "seconds": {k: round(v, 4) for k, v in times.items()}})
        print(f"    {len(sample):>9,} chars  " + "  ".join(f"{k}={v:.2f}s" for k, v in times.items()))

    # how long the chunks are in real text since long ones are where BPE gets slow
    lengths = sorted(len(c.encode("utf-8")) for c in tok.compiled_pattern.findall(text[:max(sizes)]))

    # percentile of the sorted chunk lengths
    def pct(p):

        return lengths[min(len(lengths) - 1, int(p / 100 * len(lengths)))]

    dist = {"chunks": len(lengths), "mean_bytes": round(sum(lengths) / len(lengths), 2),
            "p50": pct(50), "p90": pct(90), "p99": pct(99), "p99_9": pct(99.9), "max": lengths[-1],
            "pct_over_64_bytes": round(100 * sum(1 for x in lengths if x > 64) / len(lengths), 4)}

    return {"sizes": rows, "chunk_length_distribution": dist}


# ---------------------------------------------------------------------------
# plots and table
# ---------------------------------------------------------------------------

def save(fig, path):

    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path.with_suffix(".png"))
    # pdf copy for the report like plot_results.py
    fig.savefig(path.with_suffix(".pdf"))
    plt.close(fig)

    print(f"  saved → {path.with_suffix('.pdf')}")


def plot_all(results, plots_dir):

    if plt is None:

        print("matplotlib not installed - skipping plots", file=sys.stderr)
        return

    domains = list(results)

    # size and cost of the automata against the number of merges
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))

    for d_i, domain in enumerate(domains):

        # Solid line for the first domain and dashed for the second
        style = "-" if d_i == 0 else "--"
        rows = results[domain]["vocab_scaling"]
        merges = [r["merges"] for r in rows]
        name, color, marker = SERIES["transducer_dict"]
        dname, dcolor, dmarker = SERIES["dfa"]

        axes[0].plot(merges, [r["states"] for r in rows], style, color=color, marker=marker,
                     label=f"Transducer states for the sample, {DOMAIN_LABELS[domain]}")
        axes[0].plot(merges, [r["dfa_states"] for r in rows], style, color=dcolor, marker=dmarker,
                     label=f"DFA, {DOMAIN_LABELS[domain]}")
        axes[1].plot(merges, [r["dfa_build_seconds"] for r in rows], style, color=dcolor, marker=dmarker,
                     label=f"DFA build, {DOMAIN_LABELS[domain]}")
        axes[1].plot(merges, [r["first_pass_seconds"] for r in rows], style, color=color, marker=marker,
                     label=f"Transducer first pass, {DOMAIN_LABELS[domain]}")
        axes[2].plot(merges, [r["dfa_retained_mb"] for r in rows], style, color=dcolor, marker=dmarker,
                     label=f"DFA, {DOMAIN_LABELS[domain]}")
        axes[2].plot(merges, [r["retained_mb"] for r in rows], style, color=color, marker=marker,
                     label=f"Transducer, {DOMAIN_LABELS[domain]}")

    axes[0].set_title("States")
    axes[0].set_ylabel("Number of states")
    axes[1].set_title("Build time")
    axes[1].set_ylabel("Seconds")
    axes[2].set_title("Memory kept")
    axes[2].set_ylabel("MB")

    for ax in axes:

        ax.set_xlabel("Number of merges")
        ax.set_yscale("log")
        ax.legend(fontsize=7)

    save(fig, plots_dir / "transducer_size_scaling")

    # time per byte against chunk length on log log axes so linear time is a flat line
    fig, axes = plt.subplots(1, len(domains), figsize=(6 * len(domains), 4), squeeze=False)

    for ax, domain in zip(axes[0], domains):

        rows = results[domain]["chunk_length"]
        for key, (name, color, marker) in SERIES.items():

            # skip the dfa and anything that wasnt timed
            if key.startswith("dfa") or key not in rows[0]["us_per_byte"]:
                continue

            ax.plot([r["bytes"] for r in rows], [r["us_per_byte"][key] for r in rows], color=color,
                    marker=marker, label=name)

        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.set_xlabel("Chunk length (bytes)")
        ax.set_ylabel(r"Encoding time per byte ($\mu$s)")
        ax.set_title(DOMAIN_LABELS[domain])
        ax.legend(fontsize=8)

    save(fig, plots_dir / "transducer_chunk_length")

    # speed against vocabulary size and total time against input size
    fig, axes = plt.subplots(1, 2, figsize=(report_style.TEXTWIDTH, 2.4))

    for d_i, domain in enumerate(domains):

        style = "-" if d_i == 0 else "--"
        rows = results[domain]["vocab_scaling"]

        for key, (name, color, marker) in SERIES.items():

            if key.startswith("dfa") or key not in rows[-1]["encode_mb_per_s"]:
                continue

            axes[0].plot([r["merges"] for r in rows], [r["encode_mb_per_s"].get(key) for r in rows], style,
                         color=color, marker=marker, label=f"{name}, {DOMAIN_LABELS[domain]}")

        # right panel is total time for each input size
        sizes = results[domain]["input_size"]["sizes"]
        for key, (name, color, marker) in SERIES.items():

            if key.startswith("dfa") or key not in sizes[0]["seconds"]:
                continue

            axes[1].plot([s["chars"] for s in sizes], [s["seconds"][key] for s in sizes], style, color=color,
                         marker=marker, label=f"{name}, {DOMAIN_LABELS[domain]}")

    axes[0].set_xlabel("Number of merges")
    axes[0].set_ylabel("MB/s")
    axes[0].set_yscale("log")
    axes[0].set_title("Encoding speed against vocabulary size")
    axes[1].set_xscale("log")
    axes[1].set_yscale("log")
    axes[1].set_xlabel("Input size (characters)")
    axes[1].set_ylabel("Seconds")
    axes[1].set_title("Encoding time against input size")

    for ax in axes:
        ax.legend(fontsize=7)

    save(fig, plots_dir / "transducer_speed_scaling")


def plot_report_figure(results, plots_dir):
    """ The transducer figure in the report with states, memory and time per byte, NL solid and code dashed """

    if plt is None:
        return

    fig, axes = plt.subplots(1, 3, figsize=(report_style.TEXTWIDTH, 2.3))

    # nl is drawn solid and code dashed
    for domain, style in (("nl", "-"), ("code", "--")):

        if domain not in results:
            continue

        res = results[domain]
        rows = res["vocab_scaling"]
        merges = [r["merges"] for r in rows]
        tr_color = SERIES["transducer_array"][1]
        dfa_color = SERIES["dfa"][1]
        cps = (res.get("dfa_scaling") or {}).get("checkpoints") or []

        # a states, the DFA merge by merge and the transducer states the sample needed
        axes[0].plot(merges, [r["states"] for r in rows], style, color=tr_color, marker="o")
        if cps:
            axes[0].plot([c["merges"] for c in cps], [c["reachable_states"] for c in cps], style, color=dfa_color)
            axes[0].plot([c["merges"] for c in cps], [c["states"] for c in cps], style,
                         color=SERIES["dfa_unpruned"][1])

        # b memory kept by the DFA and by the transducer states
        axes[1].plot(merges, [r["dfa_retained_mb"] for r in rows], style, color=dfa_color, marker="o")
        axes[1].plot(merges, [r["retained_mb"] for r in rows], style, color=tr_color, marker="o")

        # c time per byte
        chunk = res["chunk_length"]
        for key in ("byte_level_bpe", "tiktoken", "transducer_array"):

            if key in chunk[0]["us_per_byte"]:
                axes[2].plot([r["bytes"] for r in chunk], [r["us_per_byte"][key] for r in chunk], style,
                             color=SERIES[key][1], marker="o")

    axes[0].set_title("(a) States")
    axes[0].set_xlabel("Merges")
    axes[0].set_yscale("log")
    axes[1].set_title("(b) Memory kept (MB)")
    axes[1].set_xlabel("Merges")
    axes[1].set_yscale("log")
    axes[2].set_title(r"(c) Time per byte ($\mu$s)")
    axes[2].set_xlabel("Chunk length (bytes)")
    axes[2].set_xscale("log", base=2)
    axes[2].set_yscale("log")

    for ax in axes:
        ax.grid(True, which="major", axis="both")

    # one legend under the figure
    from matplotlib.lines import Line2D
    keys = ["byte_level_bpe", "tiktoken", "transducer_array", "dfa", "dfa_unpruned"]

    handles = []
    for k in keys:

        # only the transducer and bpe lines get a marker
        handles.append(Line2D([], [], color=SERIES[k][1], marker="o" if not k.startswith("dfa") else None,
                              label=SERIES[k][0]))

    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.02), ncol=3, frameon=False)
    fig.tight_layout()
    report_style.save(fig, plots_dir / "transducer_report")


def format_table(results):

    lines = []
    for domain, res in results.items():

        # Vocabulary table first
        lines.append(f"=== {DOMAIN_LABELS[domain]} ===")
        lines.append("Vocabulary scaling (token DFA and transducer built from the first k merges)")
        lines.append(f"{'Merges':>7}{'DFA st':>8}{'DFA trans':>12}{'DFA s':>8}{'DFA MB':>8}{'Tr st':>9}{'1st s':>7}"
                     f"{'Tr MB':>7}{'BPE':>8}{'Dict':>8}{'Array':>8}{'tiktoken':>10}  (MB/s)")

        for r in res["vocab_scaling"]:

            s = r["encode_mb_per_s"]
            lines.append(f"{r['merges']:>7,}{r['dfa_states']:>8,}{r['dfa_transitions']:>12,}{r['dfa_build_seconds']:>8.1f}"
                         f"{r['dfa_retained_mb']:>8.0f}{r['states']:>9,}{r['first_pass_seconds']:>7.2f}"
                         f"{r['retained_mb']:>7.0f}{s['byte_level_bpe']:>8.2f}{s['transducer_dict']:>8.2f}"
                         f"{s['transducer_array']:>8.2f}{s.get('tiktoken', float('nan')):>10.2f}")

        if res.get("full_transducer"):

            lines.append("Full subsequential transducer (every state built)")
            lines.append(f"{'Merges':>7}{'DFA st':>8}{'States':>10}{'Trans':>12}{'Seconds':>9}")
            for r in res["full_transducer"]:

                lines.append(f"{r['merges']:>7,}{r['dfa_states']:>8,}{r['states']:>10,}{r['transitions']:>12,}{r['seconds']:>9.1f}")

        dfa = res.get("dfa_scaling")
        if dfa:

            lines.append(f"Merge-by-merge DFA ({dfa['stopped']})")
            lines.append(f"{'Merges':>7}{'States':>10}{'Reachable':>11}{'Trans':>12}{'Seconds':>10}{'Kept MB':>9}")

            for c in dfa["checkpoints"]:

                lines.append(f"{c['merges']:>7,}{c['states']:>10,}{c['reachable_states']:>11,}{c['transitions']:>12,}"
                             f"{c['seconds']:>10.1f}{c['retained_mb']:>9.0f}")

        # then the chunk length timings
        lines.append("Chunk length (microseconds per byte)")
        keys = list(res["chunk_length"][0]["us_per_byte"])
        lines.append(f"{'Bytes':>7}" + "".join(f"{k:>18}" for k in keys))

        for r in res["chunk_length"]:

            lines.append(f"{r['bytes']:>7}" + "".join(f"{r['us_per_byte'][k]:>18.3f}" for k in keys))

        # Summary of how long the chunks are in real text
        dist = res["input_size"]["chunk_length_distribution"]
        lines.append(f"Chunk lengths in real text: {dist['chunks']:,} chunks, mean {dist['mean_bytes']} B, "
                     f"p99 {dist['p99']} B, p99.9 {dist['p99_9']} B, max {dist['max']} B, "
                     f"{dist['pct_over_64_bytes']}% over 64 B")
        lines.append("")

    return "\n".join(lines)


def main():

    parser = argparse.ArgumentParser(description="Scalability of the automata-based tokenizer (CPU-only).")
    parser.add_argument("--domain", nargs="+", default=["nl", "code"], choices=list(TEST_FILES))
    parser.add_argument("--corpus-dir", default="corpus")
    parser.add_argument("--tokenizer-dir", default="trained_tokenizers")
    parser.add_argument("--output-dir", default="language_model")
    parser.add_argument("--plots-dir", default="plots/transducer")
    parser.add_argument("--merge-counts", type=int, nargs="+", default=[250, 500, 1000, 2000, 4000],
                        help="Merge prefixes for the vocabulary experiment; the full merge list is always added.")
    parser.add_argument("--sample-chars", type=int, default=200_000,
                        help="Text used to time encoding at each vocabulary size.")
    parser.add_argument("--chunk-lengths", type=int, nargs="+",
                        default=[8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096])
    parser.add_argument("--input-sizes", type=int, nargs="+",
                        default=[10_000, 50_000, 200_000, 1_000_000, 2_000_000])
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--full-merges", type=int, nargs="+", default=[50, 100, 200, 500],
                        help="Merge counts at which the whole subsequential transducer is built to measure its size.")
    parser.add_argument("--skip-dfa", action="store_true", help="Skip the merge-by-merge DFA experiment.")
    parser.add_argument("--dfa-step", type=int, default=100, help="Record the DFA every this many merges.")
    parser.add_argument("--dfa-max-merges", type=int, default=100_000, help="Defaults to the whole merge list.")
    parser.add_argument("--dfa-time-limit", type=float, default=1800,
                        help="Stop the DFA experiment after this many seconds per domain.")
    parser.add_argument("--dfa-memory-limit-gb", type=float, default=8,
                        help="Stop the DFA experiment once it uses this much memory.")
    args = parser.parse_args()

    # all the folders are relative to the src folder
    corpus_dir = _SRC / args.corpus_dir
    tok_dir = _SRC / args.tokenizer_dir
    out_dir = _SRC / args.output_dir
    plots_dir = _SRC / args.plots_dir

    results = {}
    for domain in args.domain:

        # Skip the domain if its tokenizer or test file is missing
        model_path = tok_dir / domain / "byte_level_bpe.model"
        test_path = corpus_dir / TEST_FILES[domain]
        if not model_path.exists() or not test_path.exists():

            print(f"  SKIP {domain}: model or test file not found")
            continue

        print(f"\n=== {DOMAIN_LABELS[domain]} ===")
        tok = load_byte_level_bpe(tok_dir, domain)
        byte_rules = extract_byte_rules(tok)

        # only read as much text as the biggest experiment needs
        text = test_path.read_text(encoding="utf-8")[:max(max(args.input_sizes), args.sample_chars)]
        text = text.replace(SEPARATOR, "")

        # the merge counts to try plus the full merge list
        merge_counts = sorted({k for k in args.merge_counts if k < len(byte_rules)} | {len(byte_rules)})

        print("  1. Vocabulary size")
        vocab_rows = vocab_scaling(tok, byte_rules, merge_counts, text[:args.sample_chars], args.repeats)

        # the whole transducer for small merge counts, it grows too fast to build for all of them
        print("  1b. Full subsequential transducer")
        full_rows = []
        for k in args.full_merges:

            small_dfa, _ = build_dfa(byte_rules[:k])
            small = build_transducer(small_dfa)[0]
            start = time.perf_counter()
            small.build_all()
            full_rows.append({"merges": k, "dfa_states": len(small_dfa.states), "states": small.num_states(),
                              "transitions": small.num_transitions(),
                              "seconds": round(time.perf_counter() - start, 2)})
            print(f"    {k:>5} merges: dfa={len(small_dfa.states):,} states  full transducer={small.num_states():,} states  "
                  f"{full_rows[-1]['seconds']:.1f}s")
            del small, small_dfa
            gc.collect()

        dfa = None
        if not args.skip_dfa:

            print("  2. Merge-by-merge DFA")
            dfa = dfa_scaling(byte_rules, args.dfa_step, args.dfa_max_merges, args.dfa_time_limit,
                              args.dfa_memory_limit_gb * 1024)
            # free the memory from the dfa before the next run
            gc.collect()

        # experiments 3 and 4 use the full size tokenizers
        bytes_to_id = make_bytes_to_id(tok)
        full_dfa, _ = build_dfa(byte_rules)
        transducer, _ = build_transducer(full_dfa)
        array_t, _ = to_array_transducer(transducer, bytes_to_id)
        tik = build_tiktoken(tok, bytes_to_id)

        print("  3. Chunk length")
        chunk_rows = chunk_length_scaling(tok, transducer, array_t, bytes_to_id, tik, text,
                                          args.chunk_lengths, args.repeats)
        print("  4. Input size")
        input_rows = input_size_scaling(tok, transducer, array_t, bytes_to_id, tik, text,
                                        args.input_sizes, args.repeats)

        results[domain] = {"merges": len(byte_rules), "vocab_scaling": vocab_rows, "full_transducer": full_rows,
                           "dfa_scaling": dfa,
                           "chunk_length": chunk_rows, "input_size": input_rows}

    if not results:

        print("No domains evaluated.", file=sys.stderr)
        sys.exit(1)

    # save the results and the args to json
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {"timestamp": datetime.now(timezone.utc).isoformat(), "args": vars(args), "results": results}
    (out_dir / "transducer_scaling.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    # Plain text table version of the results
    table = format_table(results)
    (out_dir / "transducer_scaling_table.txt").write_text(table + "\n", encoding="utf-8")
    print("\n" + table)

    plot_all(results, plots_dir)
    plot_report_figure(results, plots_dir)
    print(f"\nSaved {out_dir / 'transducer_scaling.json'}, transducer_scaling_table.txt and plots in {plots_dir}")


if __name__ == "__main__":
    main()
