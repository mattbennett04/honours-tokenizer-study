# Paired tests over test documents for the language model results. Reads the per-document scores
# written by `evaluate_lm.py --per-document` and needs no GPU.
#
# Two questions are answered, both by pairing the same test documents across tokenizers:
#   1. Is the difference in bits per character between two tokenizers larger than the
#      document-to-document variation of the test set?  (paired bootstrap + Wilcoxon)
#   2. Is one tokenizer's clean-to-noisy degradation different from another's?  (the same,
#      on the per-document degradation, i.e. a difference of differences)
# The intervals cover test-set variance only. Each model was trained once, so they say
# nothing about variation between training runs.

import argparse
import json
import math
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

# add the src folder to the path so experiment_config imports
_SRC = Path(__file__).parent.parent
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from experiment_config import DOMAINS, NOISE_PAIRS, TOKENIZER_LABELS

LM_DIR = _SRC / "language_model"
# used to turn nats into bits
LN2 = math.log(2)

# word_level is left out: its BPC depends on the text it drops, so a difference against it is not meaningful
SUBWORD = ["byte_level_bpe", "wordpiece", "unigram"]

# (tokenizer A, tokenizer B, what the pair isolates) for the 2x2 ablation, nl and code only
# the last two split the BERT set-up into punctuation splitting and the lossy parts
# they get skipped while the bpe_punct models arent scored
ABLATION_PAIRS = [
    ("byte_level_bpe", "wordpiece_bytelevel", "algorithm, byte-level set-up"),
    ("bpe_bert", "wordpiece", "algorithm, BERT set-up"),
    ("byte_level_bpe", "bpe_bert", "set-up, BPE"),
    ("wordpiece_bytelevel", "wordpiece", "set-up, WordPiece"),
    ("byte_level_bpe", "bpe_punct", "punctuation split, BPE"),
    ("bpe_punct", "bpe_bert", "lowercase + drop whitespace, BPE"),
]


def load_docs(per_doc_dir, domain, tokenizer):
    """ Per document arrays for one model or None if that model wasnt scored """

    path = per_doc_dir / domain / f"{tokenizer}.json"
    if not path.exists():
        return None

    summary = json.loads(path.read_text(encoding="utf-8"))
    pd = summary["per_document"]

    # drop the last document when --max-chars cut it short
    keep = pd["n_docs"] if pd["last_doc_complete"] else pd["n_docs"] - 1

    # turn each list of per doc values into a numpy array
    arrays = {}
    for k in ("n_chars", "n_tokens", "nats", "scored", "known_nats", "known_scored", "unk_chars", "unk_tokens"):

        arrays[k] = np.asarray(pd[k][:keep], dtype=np.float64)

    # a document can have no scored position only if the whole sequence is shorter than the context
    assert (arrays["scored"] > 0).all(), f"{path}: document with no scored positions"

    # the run's own BPC over all documents, used to check that the per-document sums add up
    arrays["run_bpc"] = summary["bits_per_char"]
    # Totals over every document even the cut one
    arrays["all_docs"] = {k: np.asarray(pd[k], dtype=np.float64) for k in ("n_chars", "n_tokens", "nats", "scored")}

    return arrays


def first_docs(d, n):
    """ Keep the first n documents but leave the summary entries alone """

    out = {}
    # only the arrays get sliced
    for k, v in d.items():

        out[k] = v[:n] if isinstance(v, np.ndarray) else v

    return out


def bpc_aggregate(d, idx):
    """ BPC over the documents in idx the same way evaluate_lm.py does it for the whole text """

    # mean nats per scored position times tokens per character in bits
    nats = d["nats"][idx].sum()
    scored = d["scored"][idx].sum()

    return (nats / scored) * (d["n_tokens"][idx].sum() / d["n_chars"][idx].sum()) / LN2


def bpc_per_doc(d):

    # Same sum as above but for each document on its own
    return (d["nats"] / d["scored"]) * (d["n_tokens"] / d["n_chars"]) / LN2


def paired_difference(stat_a, stat_b, per_doc_a, per_doc_b, boot_idx):
    """ Difference A - B with its bootstrap interval and a Wilcoxon test on the per document values """

    # stat_x(idx) gives the aggregate for a resample and per_doc_x has the per document values
    # all documents at once gives the actual difference
    all_idx = np.arange(len(per_doc_a))
    diff = stat_a(all_idx) - stat_b(all_idx)

    # the difference on every bootstrap resample
    boots = np.array([stat_a(idx) - stat_b(idx) for idx in boot_idx])
    # middle 95 percent of the bootstrap differences
    lo, hi = np.percentile(boots, [2.5, 97.5])
    lo, hi = float(lo), float(hi)

    # Per doc differences used for the wilcoxon test
    per_doc_diff = per_doc_a - per_doc_b

    # two-sided bootstrap p: how often the resampled difference falls on the other side of zero
    p_boot = 2 * min((boots <= 0).mean(), (boots >= 0).mean())

    try:
        p_wilcoxon = float(wilcoxon(per_doc_diff).pvalue)
    except ValueError:  # every difference is zero
        p_wilcoxon = 1.0

    return {
        "difference": round(float(diff), 5),
        "ci95": [round(lo, 5), round(hi, 5)],
        "ci_excludes_zero": bool(lo > 0 or hi < 0),
        "p_bootstrap": round(float(min(p_boot, 1.0)), 4),
        "p_wilcoxon": round(p_wilcoxon, 6),
        "mean_per_doc_difference": round(float(per_doc_diff.mean()), 5),
        "share_docs_a_lower": round(float((per_doc_diff < 0).mean()), 4),
        "n_docs": int(len(per_doc_a)),
    }


def compare_bpc(per_doc_dir, domain, a, b, n_boot, seed):

    da = load_docs(per_doc_dir, domain, a)
    db = load_docs(per_doc_dir, domain, b)
    if da is None or db is None:
        return None

    # use the documents both models have
    n = min(len(da["nats"]), len(db["nats"]))

    # both tokenizers saw the same characters, so the documents line up by position
    if not np.array_equal(da["n_chars"][:n], db["n_chars"][:n]):
        raise ValueError(f"{domain}: {a} and {b} were scored on different documents")

    da = first_docs(da, n)
    db = first_docs(db, n)

    # resampled document indices
    boot_idx = np.random.default_rng(seed).integers(0, n, size=(n_boot, n))

    # compare the two tokenizers on the same resamples
    res = paired_difference(lambda i: bpc_aggregate(da, i), lambda i: bpc_aggregate(db, i),
                            bpc_per_doc(da), bpc_per_doc(db), boot_idx)
    # add the details of the pair to the result
    res.update({"domain": domain, "a": a, "b": b, "bpc_a": round(bpc_aggregate(da, np.arange(n)), 5),
                "bpc_b": round(bpc_aggregate(db, np.arange(n)), 5)})

    return res


def degradation(clean, noisy, idx):
    """ Percent change in BPC from the clean to the noisy text like in robustness_delta.py """

    c = bpc_aggregate(clean, idx)
    nz = bpc_aggregate(noisy, idx)

    return (nz - c) / c * 100


def compare_noise(per_doc_dir, clean_dom, noisy_dom, tokenizers, n_boot, seed):
    """ Degradation for each tokenizer and the difference of degradations between pairs """

    data = {}
    # load clean and noisy scores for every tokenizer
    for t in tokenizers:

        c = load_docs(per_doc_dir, clean_dom, t)
        nz = load_docs(per_doc_dir, noisy_dom, t)
        if c is None or nz is None:
            continue

        # the noisy file holds the same documents in the same order, but noise changes their length, so
        # the 10M-character cap can end a different number of documents in; keep the ones both have
        n = min(len(c["nats"]), len(nz["nats"]))
        data[t] = (first_docs(c, n), first_docs(nz, n))

    # need at least two tokenizers to compare
    if len(data) < 2:
        return None

    # cut every tokenizer to the same number of documents
    n = min(len(c["nats"]) for c, _ in data.values())
    for t in list(data):

        c, nz = data[t]
        data[t] = (first_docs(c, n), first_docs(nz, n))

    # same resamples for every tokenizer so theyre paired
    boot_idx = np.random.default_rng(seed).integers(0, n, size=(n_boot, n))
    all_idx = np.arange(n)

    per_tok = {}
    # Work out the degradation and its interval for each tokenizer
    for t, (c, nz) in data.items():

        boots = np.array([degradation(c, nz, idx) for idx in boot_idx])
        # percent change for each document on its own
        per_doc = (bpc_per_doc(nz) - bpc_per_doc(c)) / bpc_per_doc(c) * 100
        lo, hi = np.percentile(boots, [2.5, 97.5])
        lo, hi = float(lo), float(hi)

        per_tok[t] = {"degradation_%": round(float(degradation(c, nz, all_idx)), 4), "ci95": [round(lo, 4), round(hi, 4)],
                      "ci_excludes_zero": bool(lo > 0 or hi < 0), "median_per_doc_%": round(float(np.median(per_doc)), 4),
                      "share_docs_worse": round(float((per_doc > 0).mean()), 4)}

    # compare the degradations of each pair of tokenizers
    pairs = []
    for a, b in combinations([t for t in tokenizers if t in data], 2):

        ca, na = data[a]
        cb, nb = data[b]
        res = paired_difference(lambda i: degradation(ca, na, i), lambda i: degradation(cb, nb, i),
                                (bpc_per_doc(na) - bpc_per_doc(ca)) / bpc_per_doc(ca) * 100,
                                (bpc_per_doc(nb) - bpc_per_doc(cb)) / bpc_per_doc(cb) * 100, boot_idx)
        res.update({"a": a, "b": b})
        pairs.append(res)

    return {"clean": clean_dom, "noisy": noisy_dom, "n_docs": int(n), "per_tokenizer": per_tok, "pairs": pairs}


def check_against_results(per_doc_dir, results_path):
    """ Check the per document sums against the runs own BPC and against results.json """

    # The per-document sums must add up to the run's own BPC (an exact identity, so any gap is a bug).
    # Against results.json only Unigram should differ by a few tenths of a percent, because SentencePiece
    # treats the start of each document slightly differently; a large gap means a different --max-chars.
    results = {}
    # results json is optional
    if results_path.exists():
        results = json.loads(results_path.read_text(encoding="utf-8"))

    out = {}
    for domain in DOMAINS:

        if not (per_doc_dir / domain).exists():
            continue

        # recompute the BPC for every scored model
        for path in sorted((per_doc_dir / domain).glob("*.json")):

            t = path.stem
            d = load_docs(per_doc_dir, domain, t)
            all_docs = d["all_docs"]
            recomputed = bpc_aggregate(all_docs, np.arange(len(all_docs["nats"])))

            # compare against the BPC the run saved itself
            entry = {"run_bpc": d["run_bpc"], "per_document_sum": round(recomputed, 5),
                     "gap_vs_run_%": round((recomputed - d["run_bpc"]) / d["run_bpc"] * 100, 4)}

            # and against results json if this model is in there
            r = results.get(domain, {}).get(t)
            if r and r.get("status") == "ok":

                entry["results_json"] = r["bits_per_char"]
                entry["gap_vs_results_%"] = round((recomputed - r["bits_per_char"]) / r["bits_per_char"] * 100, 3)

            out[f"{domain}/{t}"] = entry

    return out


def format_report(out):

    # use the nicer tokenizer names in the table
    label = lambda t: TOKENIZER_LABELS.get(t, t)

    lines = []
    lines.append("Paired tests over test documents (A - B; 95% bootstrap interval; Wilcoxon signed-rank on per-document values)")
    lines.append("")
    lines.append(f"{'Domain':<11} {'A':<22} {'B':<22} {'dBPC':>8} {'CI low':>8} {'CI high':>8} {'p boot':>7} {'p Wilc':>9} {'A<B docs':>9} {'docs':>6}")

    # One row per pair of tokenizers
    for r in out["bpc_differences"]:

        lines.append(f"{r['domain']:<11} {label(r['a']):<22} {label(r['b']):<22} {r['difference']:>+8.4f} {r['ci95'][0]:>+8.4f} {r['ci95'][1]:>+8.4f}"
                     f" {r['p_bootstrap']:>7.4f} {r['p_wilcoxon']:>9.2e} {r['share_docs_a_lower']*100:>8.1f}% {r['n_docs']:>6}")

    if out["ablation_differences"]:

        lines.append("")
        lines.append("Ablation (what the pair isolates in brackets)")
        for r in out["ablation_differences"]:

            lines.append(f"{r['domain']:<11} {label(r['a']):<22} {label(r['b']):<22} {r['difference']:>+8.4f} {r['ci95'][0]:>+8.4f} {r['ci95'][1]:>+8.4f}"
                         f" {r['p_bootstrap']:>7.4f} {r['p_wilcoxon']:>9.2e} {r['share_docs_a_lower']*100:>8.1f}% {r['n_docs']:>6}   [{r['isolates']}]")

    # Degradation table for each clean and noisy pair
    for nz in out["noise"]:

        lines.append("")
        lines.append(f"Clean-to-noisy degradation (%), {nz['clean']} -> {nz['noisy']}, {nz['n_docs']} paired documents")
        for t, r in nz["per_tokenizer"].items():

            lines.append(f"  {label(t):<22} {r['degradation_%']:>+7.3f}%  CI [{r['ci95'][0]:+.3f}, {r['ci95'][1]:+.3f}]  worse on {r['share_docs_worse']*100:.1f}% of docs")

        lines.append("  Difference of degradations (percentage points):")
        for r in nz["pairs"]:

            lines.append(f"  {label(r['a']):<22} - {label(r['b']):<22} {r['difference']:>+7.3f}  CI [{r['ci95'][0]:+.3f}, {r['ci95'][1]:+.3f}]"
                         f"  p boot {r['p_bootstrap']:.4f}  p Wilcoxon {r['p_wilcoxon']:.2e}")

    # Sanity check summary at the bottom
    if out["check_against_results"]:

        checks = out["check_against_results"].values()
        lines.append("")
        lines.append(f"Per-document sums against each run's own BPC: largest gap {max(abs(v['gap_vs_run_%']) for v in checks):.4f}% "
                     f"over {len(checks)} models (should be ~0)")

        vs_results = [abs(v["gap_vs_results_%"]) for v in checks if "gap_vs_results_%" in v]
        if vs_results:
            lines.append(f"Against results.json: largest gap {max(vs_results):.3f}% over {len(vs_results)} models "
                         f"(only Unigram should differ, by a few tenths of a percent; a large gap means a different --max-chars)")

    return "\n".join(lines)


def main():

    # command line options
    parser = argparse.ArgumentParser(description="Paired bootstrap and Wilcoxon tests over test documents for the LM results.")
    parser.add_argument("--per-doc-dir", default=str(LM_DIR / "per_document"), help="Where evaluate_lm.py --per-document wrote its files.")
    parser.add_argument("--results", default=str(LM_DIR / "results.json"), help="results.json to check the recomputed BPC against.")
    parser.add_argument("--output-dir", default=str(LM_DIR))
    parser.add_argument("--n-boot", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    per_doc_dir = Path(args.per_doc_dir)

    # everything gets collected in here and saved as json
    out = {"n_boot": args.n_boot, "seed": args.seed, "bpc_differences": [], "ablation_differences": [], "noise": []}

    # every pair of subword tokenizers in every domain
    for domain in DOMAINS:

        for a, b in combinations(SUBWORD, 2):

            r = compare_bpc(per_doc_dir, domain, a, b, args.n_boot, args.seed)
            if r:
                out["bpc_differences"].append(r)

    # the ablation pairs
    for domain in ("nl", "code"):

        for a, b, isolates in ABLATION_PAIRS:

            r = compare_bpc(per_doc_dir, domain, a, b, args.n_boot, args.seed)
            if r:
                r["isolates"] = isolates
                out["ablation_differences"].append(r)

    # clean vs noisy
    for clean_dom, noisy_dom, _ in NOISE_PAIRS:

        r = compare_noise(per_doc_dir, clean_dom, noisy_dom, SUBWORD, args.n_boot, args.seed)
        if r:
            out["noise"].append(r)

    # make sure the per doc sums match the saved results
    out["check_against_results"] = check_against_results(per_doc_dir, Path(args.results))

    # Nothing to report if evaluate_lm wasnt run with per document
    if not out["bpc_differences"] and not out["noise"]:

        print(f"No per-document files found under {per_doc_dir}. Run: make per-document-lm")
        return

    # save the json and the text table
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "lm_significance.json").write_text(json.dumps(out, indent=2), encoding="utf-8")

    report = format_report(out)
    (out_dir / "lm_significance_table.txt").write_text(report, encoding="utf-8")

    print(report)
    print(f"\nSaved to {out_dir}/lm_significance.json and lm_significance_table.txt")


if __name__ == "__main__":
    main()
