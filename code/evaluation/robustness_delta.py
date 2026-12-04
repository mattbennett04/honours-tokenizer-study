# Computes robustness metrics (clean → noisy performance drop) for either the classifier
# or the language model. Both are pure post-processing over already-computed results -
# no retraining, no GPU.

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

# Each tuple is (clean domain, noisy domain, display label)
from experiment_config import NOISE_PAIRS as PAIRS

# Which metrics to compare per source, and which direction counts as "better".
# degradation_% is always defined so that positive = the noisy domain performed worse,
# regardless of whether the underlying metric is higher-is-better or lower-is-better.
METRIC_SPECS = {
    "classifier": [
        ("accuracy", "higher_better"),
        ("f1", "higher_better"),
    ],
    "lm": [
        ("cross_entropy", "lower_better"),
        ("perplexity", "lower_better"),
        ("bits_per_char", "lower_better"),
        ("bits_per_char_excl_unk", "lower_better"),
        ("top1_accuracy", "higher_better"),
        ("top5_accuracy", "higher_better"),
    ],
}


def compute_robustness(domains, metric_specs):
    """ Percent degradation on every metric for each clean and noisy pair and each tokenizer """

    results = {}

    # loop over each clean and noisy domain pair
    for clean_domain, noisy_domain, label in PAIRS:

        clean_data = domains.get(clean_domain, {})
        noisy_data = domains.get(noisy_domain, {})

        if not clean_data or not noisy_data:

            print(f"  SKIP {label}: domain data missing", file=sys.stderr)
            continue

        results[label] = {}
        # only tokenizers that have results on both sides
        tokenizers = set(clean_data.keys()) & set(noisy_data.keys())

        for tok in sorted(tokenizers):

            c = clean_data[tok]
            n = noisy_data[tok]
            # LM results have an explicit status field; classifier results don't carry one
            # at all (every entry present is implicitly a completed run) - default to "ok"
            # so classifier mode isn't skipped entirely.
            if c.get("status", "ok") != "ok" or n.get("status", "ok") != "ok":
                continue  # skip checkpoints that weren't successfully evaluated on both sides

            entry = {}
            # work out the change for each metric
            for metric, direction in metric_specs:

                if metric not in c or metric not in n:
                    continue  # e.g. bits_per_char not yet populated - skip rather than error

                entry[f"clean_{metric}"] = c[metric]
                entry[f"noisy_{metric}"] = n[metric]

                # % change from clean to noisy, signed so positive always means it got worse
                if c[metric] == 0:  # avoid dividing by zero
                    change = 0.0
                elif direction == "higher_better":
                    change = round((c[metric] - n[metric]) / c[metric] * 100, 4)
                else:  # lower_better - an increase from clean to noisy is the degradation
                    change = round((n[metric] - c[metric]) / c[metric] * 100, 4)

                entry[f"{metric}_degradation_%"] = change

            if entry:
                results[label][tok] = entry

    return results


def main():

    parser = argparse.ArgumentParser(description="Compute clean-vs-noisy robustness deltas.")
    parser.add_argument(
        "--source", choices=["classifier", "lm"], default="classifier",
        help="Which results to compute deltas from: the classifier (trained_tokenizers/metrics.json) "
             "or the language model (language_model/results.json).",
    )
    parser.add_argument("--metrics-path", type=Path, default=None,
                        help="Override the default path for the chosen --source.")
    args = parser.parse_args()

    script_dir = Path(__file__).resolve().parent.parent
    metric_specs = METRIC_SPECS[args.source]

    # Pick the default results file for this source
    if args.source == "classifier":
        default_path = Path("trained_tokenizers/metrics.json")
    else:
        default_path = Path("language_model/results.json")

    metrics_path = args.metrics_path or default_path
    if not metrics_path.is_absolute():
        metrics_path = script_dir / metrics_path

    if not metrics_path.exists():

        print(f"ERROR: metrics file not found: {metrics_path}", file=sys.stderr)
        sys.exit(1)

    # load the results file
    existing = json.loads(metrics_path.read_text(encoding="utf-8"))

    if args.source == "classifier":

        domains = existing.get("classifier", {}).get("nl_vs_code", {}).get("domains", {})
        if not domains:

            print("ERROR: no classifier domain results found in metrics.json.", file=sys.stderr)
            print("Run train_classifier.py first.", file=sys.stderr)
            sys.exit(1)

    else:
        # language_model/results.json is already {domain: {tokenizer: {...}}} at the top level
        domains = existing

    print(f"Computing robustness deltas (source: {args.source})...")
    results = compute_robustness(domains, metric_specs)

    print(f"\n{'='*84}")
    print(f"ROBUSTNESS ({args.source})  - % degradation clean -> noisy (positive = worse)")
    print(f"{'='*84}")

    # print a table for each pair
    metric_names = [m for m, _ in metric_specs]
    for label, tok_results in results.items():

        print(f"\n  {label}")
        if not tok_results:

            print("    (no tokenizers with matching metrics on both sides)")
            continue

        # only show metrics that actually have values
        present = [m for m in metric_names if any(f"{m}_degradation_%" in v for v in tok_results.values())]
        header = f"  {'Tokenizer':<18}" + "".join(f"  {m + ' Δ%':>18}" for m in present)
        print(header)
        print(f"  {'-' * len(header)}")

        # One row per tokenizer
        for tok, m in tok_results.items():

            row = f"  {tok:<18}"
            for metric in present:

                key = f"{metric}_degradation_%"
                row += f"  {m[key]:>+17.2f}%" if key in m else f"  {'n/a':>18}"

            print(row)

    # classifier deltas go back into metrics json
    if args.source == "classifier":

        existing["robustness_delta"] = {
            "description": "% degradation between clean and noisy domains (positive = worse)",
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "pairs": results,
        }
        metrics_path.write_text(json.dumps(existing, indent=2), encoding="utf-8")
        print(f"\nSaved to {metrics_path}")

    else:

        # don't write the delta back into results.json itself - evaluate_lm.py owns that file
        # and would clobber this on its next run, so save alongside it instead
        out_path = metrics_path.parent / "robustness_delta_lm.json"
        out_path.write_text(json.dumps({
            "description": "% degradation between clean and noisy LM checkpoints (positive = worse)",
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "pairs": results,
        }, indent=2), encoding="utf-8")
        print(f"\nSaved to {out_path}")


if __name__ == "__main__":
    main()
