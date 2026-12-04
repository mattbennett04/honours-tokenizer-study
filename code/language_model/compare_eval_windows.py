""" Compare the normal overlapping window BPC with the strided BPC and check if the ranking changes """

# the normal evaluation scores every position of every overlapping window
# so each target is scored about context_len times with every context length
# the strided one scores each target once with up to context_len tokens of context
# run evaluate_lm.py --stride N --output-dir <dir> first
# writes <strided-dir>/eval_windows_comparison.json and _table.txt

import argparse
import json
import sys
from pathlib import Path

_SRC = Path(__file__).resolve().parent.parent
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))


def ranking(domain_results, key):
    """ Tokenizers sorted from best to worst on key """

    # keep only the tokenizers that ran fine
    ok = {}
    for t, r in domain_results.items():

        if r.get("status") == "ok":
            ok[t] = r[key]

    return sorted(ok, key=ok.get)  # lowest score first


def main():

    # Both results paths can be changed from the command line
    parser = argparse.ArgumentParser(description="Overlapping-window BPC against strided BPC.")
    parser.add_argument("--overlapping", default="language_model/results.json")
    parser.add_argument("--strided", default="language_model/strided/results.json")
    args = parser.parse_args()

    # load both sets of results
    overlapping = json.loads((_SRC / args.overlapping).read_text(encoding="utf-8"))
    strided_path = _SRC / args.strided
    strided = json.loads(strided_path.read_text(encoding="utf-8"))

    comparison = {}
    lines = []

    # Go through each domain in the strided results
    for domain in strided:

        if domain not in overlapping:  # skip domains that werent run the normal way
            continue

        # start the table for this domain
        comparison[domain] = {"tokenizers": {}}
        lines.append(f"\n{domain.upper()}")
        lines.append(f"  {'Tokenizer':<16}{'Overlap BPC':>12}{'Strided BPC':>12}{'Change':>9}"
                     f"{'Overlap noUNK':>15}{'Strided noUNK':>15}")

        # BPC of each tokenizer both ways
        for tok, s in strided[domain].items():

            o = overlapping[domain].get(tok, {})
            if s.get("status") != "ok" or o.get("status") != "ok":
                continue

            # percent change going from overlapping to strided
            change = 100 * (s["bits_per_char"] / o["bits_per_char"] - 1)
            comparison[domain]["tokenizers"][tok] = {
                "overlapping_bpc": o["bits_per_char"], "strided_bpc": s["bits_per_char"],
                "change_pct": round(change, 3),
                "overlapping_bpc_excl_unk": o["bits_per_char_excl_unk"],
                "strided_bpc_excl_unk": s["bits_per_char_excl_unk"],
            }
            lines.append(f"  {tok:<16}{o['bits_per_char']:>12.4f}{s['bits_per_char']:>12.4f}{change:>+8.2f}%"
                         f"{o['bits_per_char_excl_unk']:>15.4f}{s['bits_per_char_excl_unk']:>15.4f}")

        # check the ranking with and without the UNK targets
        for key in ("bits_per_char", "bits_per_char_excl_unk"):

            r_o = ranking(overlapping[domain], key)
            r_s = ranking(strided[domain], key)

            # only compare tokenizers that are in both
            r_o = [t for t in r_o if t in r_s]
            r_s = [t for t in r_s if t in r_o]

            comparison[domain][f"ranking_{key}"] = {"overlapping": r_o, "strided": r_s, "same": r_o == r_s}
            lines.append(f"  ranking by {key}: {'same' if r_o == r_s else 'DIFFERENT'}"
                         f"  overlapping={r_o}  strided={r_s}")

    # See if every ranking stayed the same
    all_same = True
    for c in comparison.values():

        for key in ("bits_per_char", "bits_per_char_excl_unk"):

            if not c[f"ranking_{key}"]["same"]:
                all_same = False

    lines.append(f"\nRanking unchanged in every domain: {all_same}")
    table = "\n".join(lines)

    # save the json and the table next to the strided results
    out = strided_path.parent
    (out / "eval_windows_comparison.json").write_text(json.dumps({"all_rankings_same": all_same,
                                                                  "domains": comparison}, indent=2), encoding="utf-8")
    (out / "eval_windows_comparison_table.txt").write_text(table + "\n", encoding="utf-8")

    print(table)


if __name__ == "__main__":
    main()
