# Generates all language model result plots and saves them to plots/lm/.

import json
import sys
from pathlib import Path

import matplotlib
# Agg means it can save plots without opening a window
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

# add the src folder to the path so the shared modules import
SRC = Path(__file__).parent.parent
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from experiment_config import DOMAIN_LABELS, GRID_TOKENIZERS, NOISE_PAIRS, TOKENIZER_LABELS as TOK_LABELS
from reporting import report_style
from reporting.report_style import TEXTWIDTH as TW

LM_DIR = SRC / "language_model"
CKPT_ROOT = LM_DIR / "checkpoints"
OUT_DIR = SRC / "plots" / "lm"
OUT_DIR.mkdir(parents=True, exist_ok=True)
# plots for the tokenizer only evaluations go in their own folder
TOK_OUT_DIR = SRC / "plots" / "tokenizer_eval"

# main results from the evaluate_lm script
results = json.loads((LM_DIR / "results.json").read_text())

DOMAINS = ["nl", "noisy_nl", "code", "noisy_code", "mixed"]
# two line names so five clusters of bars fit at the text width
SHORT_DOMAIN = {"nl": "NL", "noisy_nl": "Noisy\nNL", "code": "Code", "noisy_code": "Noisy\ncode", "mixed": "Mixed"}
# only the LM grid since plain bpe has no checkpoints
TOKENIZERS = GRID_TOKENIZERS

# 4-color categorical palette (CVD-safe, seaborn colorblind values)
# unigram used to be orange too which was hard to tell apart from byte level BPE so its blue now
CAT_COLORS = {
    "byte_level_bpe": "#DE8F05",
    "wordpiece": "#029E73",
    "unigram": "#0173B2",
    "word_level": "#CC78BC",
}

# report font and sizes from report_style.py, figures are drawn at the width they get printed at
report_style.apply()


def load_json(name):
    """ Load one of the result files in language_model/ or None if it hasnt been run """

    path = LM_DIR / name
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))

    return None


def save(fig, name, out_dir=OUT_DIR):

    # make the output folder if its not there yet
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / name
    fig.savefig(path)
    # pdf copy for the report since it wants vector figures
    fig.savefig(path.with_suffix(".pdf"))
    plt.close(fig)

    print(f"  saved → {path}")


def ink_for(im, value):
    """ White or black label depending on how dark the cell is """

    # picking it from the value put white text on the light yellow middle of the colour map
    r, g, b, _ = im.cmap(im.norm(value))
    # Standard formula for how bright a colour looks
    luminance = 0.2126 * r + 0.7152 * g + 0.0722 * b

    return "white" if luminance < 0.5 else "#111"


def results_matrix(metric):
    """ Domain x tokenizer matrix of one metric from results.json with NaN where its missing """

    matrix = np.full((len(DOMAINS), len(TOKENIZERS)), np.nan)

    # fill in each cell from the results
    for r, dom in enumerate(DOMAINS):

        for c, tok in enumerate(TOKENIZERS):

            value = results.get(dom, {}).get(tok, {}).get(metric)
            if value is not None:
                matrix[r, c] = value

    return matrix


def bpb_matrix():
    """ Bits per byte for every domain and tokenizer """

    # use bits_per_byte straight from the results if its there
    matrix = results_matrix("bits_per_byte")
    if not np.isnan(matrix).all():
        return matrix

    # old results.json without bits_per_byte so convert the BPC with the chars to bytes ratio
    tok_eval = load_json("tokenizer_eval.json") or {}
    bpc = results_matrix("bits_per_char")

    for r, dom in enumerate(DOMAINS):

        # Find any tokenizer entry for this domain that has the byte count
        sizes = next((v for v in tok_eval.get(dom, {}).values() if v.get("n_bytes")), None)
        if sizes:
            matrix[r, :] = bpc[r, :] * sizes["n_chars"] / sizes["n_bytes"]

    return matrix


def grouped_bars(ax, groups, group_labels, value_of, ylabel, fmt=None, tick_fontsize=8):
    """ One cluster of bars per group with one bar per tokenizer """

    # value_of(group, tokenizer) gives the bar height or None to leave a gap
    # split the cluster width between the tokenizers
    n_tok = len(TOKENIZERS)
    bar_w = 0.8 / n_tok
    x = np.arange(len(groups))

    for i, tok in enumerate(TOKENIZERS):

        # missing values get a zero height bar
        values = [value_of(g, tok) for g in groups]
        heights = [v if v is not None else 0 for v in values]
        # Shift each tokenizer so its bars sit side by side
        offset = (i - n_tok / 2 + 0.5) * bar_w

        # white edges give the small gap between bars
        bars = ax.bar(x + offset, heights, width=bar_w, color=CAT_COLORS[tok], label=TOK_LABELS[tok],
                      edgecolor="white", linewidth=1.0)

        # write the value on top of each bar
        if fmt:

            for bar, v in zip(bars, values):

                if v is not None:
                    ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(), fmt(v),
                            ha="center", va="bottom", fontsize=5.5, color="#333")

    ax.set_xticks(x)
    ax.set_xticklabels(group_labels, fontsize=tick_fontsize)
    ax.set_ylabel(ylabel)
    ax.axhline(0, color="#999", linewidth=0.8)


def figure_legend(fig, ax):
    """ One legend row under the whole figure since inside the axis it covered the tallest bars """

    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.02), ncol=len(labels),
               fontsize=8, frameon=False)


def heatmap(matrix, filename, label, digits=3, missing_text="N/A"):
    """ Domain x tokenizer heatmap with the value written in each cell """

    # only the real values so the colour range ignores the gaps
    valid = matrix[~np.isnan(matrix)]
    if valid.size == 0:

        print(f"  SKIP {filename}: metric not in results.json  - re-run evaluate_lm.py")
        return

    fig, ax = plt.subplots(figsize=(TW * 0.8, 2.7))

    # Green = low (better), red = high (worse)
    im = ax.imshow(matrix, cmap="RdYlGn_r", aspect="auto",
                   vmin=valid.min() * 0.95, vmax=valid.max() * 1.02)

    # tokenizers along the bottom and domains down the side
    ax.set_xticks(range(len(TOKENIZERS)))
    ax.set_xticklabels([TOK_LABELS[t] for t in TOKENIZERS], rotation=20, ha="right", fontsize=8)
    ax.set_yticks(range(len(DOMAINS)))
    ax.set_yticklabels([DOMAIN_LABELS[d] for d in DOMAINS], fontsize=8)

    # write the number in each cell
    for r in range(len(DOMAINS)):

        for c in range(len(TOKENIZERS)):

            val = matrix[r, c]
            if np.isnan(val):

                ax.text(c, r, missing_text, ha="center", va="center", fontsize=7, color="#888")
                continue

            ax.text(c, r, f"{val:.{digits}f}", ha="center", va="center", fontsize=7, color=ink_for(im, val))

    # colour bar on the side to show the scale
    cbar = fig.colorbar(im, ax=ax, shrink=0.8, pad=0.02)
    cbar.set_label(label, fontsize=9)
    cbar.ax.tick_params(labelsize=8)

    # no title since the caption in the report says what it shows
    ax.grid(False)
    fig.tight_layout()
    save(fig, filename)


def plot_heatmap():

    # Build the perplexity matrix from the results
    matrix = np.zeros((len(DOMAINS), len(TOKENIZERS)))
    for r, dom in enumerate(DOMAINS):

        for c, tok in enumerate(TOKENIZERS):

            matrix[r, c] = results[dom][tok]["perplexity"]

    fig, ax = plt.subplots(figsize=(TW * 0.8, 2.7))

    # sequential: light = low PPL (good), dark red = high PPL (bad)
    im = ax.imshow(matrix, cmap="RdYlGn_r", aspect="auto",
                   vmin=matrix.min() * 0.95, vmax=matrix.max() * 1.02)

    ax.set_xticks(range(len(TOKENIZERS)))
    ax.set_xticklabels([TOK_LABELS[t] for t in TOKENIZERS], rotation=20, ha="right", fontsize=8)
    ax.set_yticks(range(len(DOMAINS)))
    ax.set_yticklabels([DOMAIN_LABELS[d] for d in DOMAINS], fontsize=8)

    # annotate each cell
    for r in range(len(DOMAINS)):

        for c in range(len(TOKENIZERS)):

            val = matrix[r, c]
            # pick ink color for contrast
            ax.text(c, r, f"{val:.1f}", ha="center", va="center", fontsize=7, color=ink_for(im, val))

    cbar = fig.colorbar(im, ax=ax, shrink=0.8, pad=0.02)
    cbar.set_label("Test Perplexity", fontsize=9)
    cbar.ax.tick_params(labelsize=8)

    ax.grid(False)
    fig.tight_layout()
    save(fig, "heatmap_perplexity.png")


def plot_grouped_bars():

    fig, ax = plt.subplots(figsize=(TW, 2.4))

    # same bar layout idea as grouped_bars but without the labels
    n_tok = len(TOKENIZERS)
    bar_w = 0.75 / n_tok
    x = np.arange(len(DOMAINS))

    for i, tok in enumerate(TOKENIZERS):

        ppls = [results[dom][tok]["perplexity"] for dom in DOMAINS]
        offset = (i - n_tok / 2 + 0.5) * bar_w
        ax.bar(x + offset, ppls, width=bar_w * 0.92, color=CAT_COLORS[tok], label=TOK_LABELS[tok], linewidth=0)

    ax.set_xticks(x)
    ax.set_xticklabels([DOMAIN_LABELS[d] for d in DOMAINS])
    ax.set_ylabel("Test Perplexity")
    ax.set_title("Test Perplexity by Domain and Tokenizer", fontsize=9, pad=8)
    ax.legend(loc="upper right", fontsize=8.5, framealpha=0.9)
    # bit of space above the tallest bar
    ax.set_ylim(0, ax.get_ylim()[1] * 1.08)
    fig.tight_layout()
    save(fig, "grouped_bars_by_domain.png")


def plot_tokenizer_ranking():

    # average perplexity of each tokenizer over all domains
    avgs = {}
    for tok in TOKENIZERS:

        avgs[tok] = np.mean([results[dom][tok]["perplexity"] for dom in DOMAINS])

    sorted_toks = sorted(avgs, key=avgs.get, reverse=True)  # worst first (top of h-bar)
    vals = [avgs[t] for t in sorted_toks]

    fig, ax = plt.subplots(figsize=(TW * 0.6, 2.0))

    # sequential single hue: higher avg PPL = darker bar (worse)
    norm = plt.Normalize(min(vals) * 0.9, max(vals) * 1.05)
    cmap = matplotlib.colormaps["Blues"]
    colors = [cmap(norm(v)) for v in vals]

    bars = ax.barh([TOK_LABELS[t] for t in sorted_toks], vals, color=colors, linewidth=0, height=0.55)

    # Write the value at the end of each bar
    for bar, val in zip(bars, vals):

        ax.text(val + 1.5, bar.get_y() + bar.get_height() / 2, f"{val:.1f}", va="center", fontsize=9)

    ax.set_xlabel("Mean Test Perplexity (all domains)")
    ax.set_title("Tokenizer Ranking  - Average Test Perplexity", fontsize=9, pad=8)
    ax.grid(axis="x")
    ax.grid(axis="y", visible=False)
    ax.set_xlim(0, max(vals) * 1.18)
    fig.tight_layout()
    save(fig, "tokenizer_ranking.png")


def plot_clean_vs_noisy():

    fig, axes = plt.subplots(1, 2, figsize=(TW, 2.2), sharey=False)
    # one panel for NL and one for code
    panels = [("nl", "noisy_nl", "Natural Language"), ("code", "noisy_code", "Code")]

    for ax, (clean, noisy, title) in zip(axes, panels):

        x = np.arange(len(TOKENIZERS))
        w = 0.35
        # Perplexity on the clean and noisy versions of the same domain
        clean_ppls = [results[clean][tok]["perplexity"] for tok in TOKENIZERS]
        noisy_ppls = [results[noisy][tok]["perplexity"] for tok in TOKENIZERS]

        ax.bar(x - w / 2, clean_ppls, width=w, label="Clean", color="#029E73", linewidth=0)
        ax.bar(x + w / 2, noisy_ppls, width=w, label="Noisy", color="#D55E00", linewidth=0)

        ax.set_xticks(x)
        ax.set_xticklabels([TOK_LABELS[t] for t in TOKENIZERS], rotation=18, ha="right", fontsize=8.5)
        ax.set_ylabel("Test Perplexity")
        ax.set_title(title, fontsize=9)
        ax.legend(fontsize=8.5)
        ax.set_ylim(0, max(max(clean_ppls), max(noisy_ppls)) * 1.12)

    fig.suptitle("Effect of Noise on Test Perplexity", fontsize=9, y=1.01)
    fig.tight_layout()
    save(fig, "clean_vs_noisy.png")


def plot_generalization_gap():

    train_ppls, test_ppls, colors = [], [], []

    for dom in DOMAINS:

        for tok in TOKENIZERS:

            # skip models that havent been trained yet
            mf = CKPT_ROOT / dom / tok / "train_metrics.json"
            if not mf.exists():
                continue

            m = json.loads(mf.read_text())
            # best val perplexity stands in for the train side
            train_ppls.append(m["best_val_ppl"])
            test_ppls.append(results[dom][tok]["perplexity"])
            colors.append(CAT_COLORS[tok])

    fig, ax = plt.subplots(figsize=(TW * 0.55, TW * 0.55))
    ax.scatter(train_ppls, test_ppls, c=colors, s=60, zorder=3, linewidths=0.5, edgecolors="white")

    # diagonal reference line (perfect generalisation)
    lim_max = max(max(train_ppls), max(test_ppls)) * 1.05
    ax.plot([0, lim_max], [0, lim_max], "--", color="#aaa", linewidth=1, label="Train = Test (ideal)")

    # legend for tokenizers
    handles = [mpatches.Patch(color=CAT_COLORS[t], label=TOK_LABELS[t]) for t in TOKENIZERS]
    ax.legend(handles=handles, fontsize=8, loc="upper left", framealpha=0.9)

    ax.set_xlabel("Train-Val Perplexity")
    ax.set_ylabel("Test Perplexity")
    ax.set_xlim(0, lim_max)
    ax.set_ylim(0, lim_max)
    ax.grid(True, linewidth=0.5, color="#e5e5e5")
    ax.set_aspect("equal")
    fig.tight_layout()
    save(fig, "generalization_gap.png")


def plot_loss_curves():
    """ Average train and val loss across all domains for each tokenizer """

    # left panel is train loss and right panel is val loss
    fig, axes = plt.subplots(1, 2, figsize=(TW, 2.2))

    for ax, metric, title in [(axes[0], "train_loss", "Train Loss"), (axes[1], "val_loss", "Validation Loss")]:

        for tok in TOKENIZERS:

            # collect the loss of every domain at each epoch
            epoch_sums = {}
            for dom in DOMAINS:

                mf = CKPT_ROOT / dom / tok / "train_metrics.json"
                if not mf.exists():
                    continue

                for entry in json.loads(mf.read_text())["history"]:

                    epoch_sums.setdefault(entry["epoch"], []).append(entry[metric])

            if not epoch_sums:
                continue

            # average over the domains at each epoch
            epochs = sorted(epoch_sums)
            means = [np.mean(epoch_sums[e]) for e in epochs]
            ax.plot(epochs, means, "-o", color=CAT_COLORS[tok], label=TOK_LABELS[tok], linewidth=1.8, markersize=5)

        ax.set_xlabel("Epoch")
        ax.set_ylabel("Cross-Entropy Loss")
        ax.set_title(title, fontsize=9)
        ax.set_xticks(sorted(epoch_sums.keys()) if epoch_sums else [])
        ax.grid(True, linewidth=0.5, color="#e5e5e5")

    axes[0].legend(fontsize=8.5, framealpha=0.9)
    fig.tight_layout()
    save(fig, "loss_curves.png")


def plot_char_normalized_loss():

    # evaluate_lm.py works this out on the exact test text
    heatmap(results_matrix("bits_per_char"), "heatmap_bpc.png", "Bits per Character (BPC)")


def plot_byte_normalized_loss():

    heatmap(bpb_matrix(), "heatmap_bpb.png", "Bits per Byte (BPB)")


def plot_bpc_excl_unk():

    # BPC with the UNK targets left out so a tokenizer that skips part of the text shows up as that
    heatmap(results_matrix("bits_per_char_excl_unk"), "heatmap_bpc_excl_unk.png", "Bits per Character (excl. [UNK])")


def plot_normalized_ranking():
    """ Side by side bar charts ranking the tokenizers by mean BPC and BPB """

    bpc = results_matrix("bits_per_char")
    bpb = bpb_matrix()

    # Mean over the domains for each tokenizer column
    bpc_avgs = {tok: float(np.nanmean(bpc[:, c])) for c, tok in enumerate(TOKENIZERS)}
    bpb_avgs = {tok: float(np.nanmean(bpb[:, c])) for c, tok in enumerate(TOKENIZERS)}

    if all(np.isnan(v) for v in bpc_avgs.values()):

        print("  SKIP normalized ranking: no bits_per_char in results.json  - re-run evaluate_lm.py")
        return

    fig, axes = plt.subplots(1, 2, figsize=(TW, 1.9))
    panels = [(axes[0], bpc_avgs, "Mean BPC (all domains)", "Bits per Character"),
              (axes[1], bpb_avgs, "Mean BPB (all domains)", "Bits per Byte")]

    for ax, avgs, xlabel, title_suffix in panels:

        # worst tokenizer first so the best ends up at the bottom
        sorted_toks = sorted(avgs, key=lambda t: avgs[t], reverse=True)
        vals = [avgs[t] for t in sorted_toks]
        norm = plt.Normalize(min(vals) * 0.9, max(vals) * 1.05)
        cmap = matplotlib.colormaps["Blues"]

        bars = ax.barh([TOK_LABELS[t] for t in sorted_toks], vals,
                       color=[cmap(norm(v)) for v in vals], linewidth=0, height=0.55)

        for bar, val in zip(bars, vals):

            ax.text(val + max(vals) * 0.01, bar.get_y() + bar.get_height() / 2, f"{val:.4f}", va="center", fontsize=9)

        ax.set_xlabel(xlabel)
        ax.set_title(f"Tokenizer Ranking  - {title_suffix}", fontsize=9, pad=6)
        ax.set_xlim(0, max(vals) * 1.2)
        ax.grid(axis="x")
        ax.grid(axis="y", visible=False)

    fig.tight_layout()
    save(fig, "normalized_loss_ranking.png")


def plot_lm_efficiency():

    data = load_json("lm_efficiency.json")
    if not data:

        print("  SKIP lm_efficiency.png: run language_model/lm_efficiency.py first")
        return

    eff = data["results"]

    # only use results that ran ok
    def get(dom, tok, key):

        r = eff.get(dom, {}).get(tok, {})
        return r.get(key) if r.get("status") == "ok" else None

    fig, axes = plt.subplots(1, 2, figsize=(TW, 2.2))

    # convert to millions of chars per second
    grouped_bars(axes[0], DOMAINS, [SHORT_DOMAIN[d] for d in DOMAINS],
                 lambda d, t: (get(d, t, "inference_chars_per_s") or 0) / 1e6 or None,
                 "Million characters / second")
    axes[0].set_title("(a) Inference throughput", fontsize=9)

    # Convert the training time from seconds to hours
    grouped_bars(axes[1], DOMAINS, [SHORT_DOMAIN[d] for d in DOMAINS],
                 lambda d, t: (get(d, t, "train_wall_clock_s") or 0) / 3600 or None,
                 "Hours")
    axes[1].set_title("(b) Training time (4 epochs)", fontsize=9)

    figure_legend(fig, axes[1])
    fig.tight_layout()
    save(fig, "lm_efficiency.png")


def plot_lm_robustness():

    data = load_json("robustness_delta_lm.json")
    if not data:

        print("  SKIP lm_robustness_delta.png: run robustness_delta.py --source lm first")
        return

    pairs = data["pairs"]
    labels = [label for _, _, label in NOISE_PAIRS if label in pairs]

    # always plot bpc and add the unk excluded version if its in the file
    metrics = [("bits_per_char", "Bits/char")]
    if any("bits_per_char_excl_unk_degradation_%" in v for p in pairs.values() for v in p.values()):
        metrics.append(("bits_per_char_excl_unk", "Bits/char, [UNK] excluded"))

    fig, axes = plt.subplots(1, len(metrics), figsize=(TW * 0.5 * len(metrics), 2.2), squeeze=False)

    for ax, (metric, title) in zip(axes[0], metrics):

        grouped_bars(ax, labels, [label.split(":")[0] for label in labels],
                     lambda l, t: pairs[l].get(t, {}).get(f"{metric}_degradation_%"),
                     "% worse on noisy text", fmt=lambda v: f"{v:+.1f}")
        ax.set_title(title, fontsize=9)

    figure_legend(fig, axes[0][-1])
    fig.tight_layout()
    save(fig, "lm_robustness_delta.png")


def plot_robustness_combined():
    """ The language model on noisy text next to how much each tokenizers segmentation changes """

    lm = load_json("robustness_delta_lm.json")
    tok = load_json("tokenizer_noise_robustness.json")
    if not lm or not tok:

        print("  SKIP robustness_combined: run robustness_delta.py --source lm and tokenizer_noise_robustness.py first")
        return

    pairs = lm["pairs"]

    # panel a shows the clean models scored on the noisy test files so the change is just the noise
    # robustness_delta_lm.json compares two different models so its only the fallback
    clean = load_json("noise_clean_models.json")
    if clean:

        # Look up the pair label from the clean domain
        by_clean = {clean_dom: label for clean_dom, _, label in NOISE_PAIRS}
        pairs = {}

        for res in clean["results"].values():

            for t, r in res.items():

                if r.get("status") == "ok" and r.get("own_domain_bpc"):

                    label = by_clean[r["train_domain"]]
                    # percent change from the clean text bpc to the noisy text bpc
                    pairs.setdefault(label, {})[t] = {
                        "bits_per_char_degradation_%": 100 * (r["bits_per_char"] / r["own_domain_bpc"] - 1)}

    # only keep pairs that both files have
    labels = [label for _, _, label in NOISE_PAIRS if label in pairs and label in tok]
    short = [label.split(":")[0] for label in labels]

    fig, axes = plt.subplots(1, 2, figsize=(TW, 2.2))

    grouped_bars(axes[0], labels, short,
                 lambda l, t: pairs[l].get(t, {}).get("bits_per_char_degradation_%"),
                 "BPC increase on noisy text (%)", fmt=lambda v: f"{v:+.1f}")
    axes[0].set_title("(a) Language model: bits per character", fontsize=9)

    grouped_bars(axes[1], labels, short,
                 lambda l, t: (tok[l].get(t, {}) or {}).get("mean_token_edit_rate_on_changed_docs"),
                 "Token edit distance / length", fmt=lambda v: f"{v:.3f}")
    axes[1].set_title("(b) Tokenizer: segmentation change", fontsize=9)

    figure_legend(fig, axes[1])
    fig.tight_layout()
    save(fig, "robustness_combined.png")


def plot_tokenizer_intrinsic():

    data = load_json("tokenizer_eval.json")
    if not data:

        print("  SKIP tokenizer_intrinsic.png: run tokenizer_eval.py first")
        return

    # scale turns rates into percentages
    def get(dom, tok, key, scale=1.0):

        r = data.get(dom, {}).get(tok, {})
        v = r.get(key) if r.get("status") == "ok" else None
        return v * scale if v is not None else None

    fig, axes = plt.subplots(1, 3, figsize=(TW, 2.2))

    # small tick labels so noisy code and mixed dont run into each other
    grouped_bars(axes[0], DOMAINS, [SHORT_DOMAIN[d] for d in DOMAINS],
                 lambda d, t: get(d, t, "compression_rate"), "Characters per token", tick_fontsize=5.5)
    axes[0].set_title("(a) Compression", fontsize=9)

    grouped_bars(axes[1], DOMAINS, [SHORT_DOMAIN[d] for d in DOMAINS],
                 lambda d, t: get(d, t, "oov_rate", 100), "% of tokens", tick_fontsize=5.5)
    axes[1].set_title("(b) [UNK] rate", fontsize=9)

    grouped_bars(axes[2], DOMAINS, [SHORT_DOMAIN[d] for d in DOMAINS],
                 lambda d, t: get(d, t, "vocab_utilisation", 100), "% of vocabulary used", tick_fontsize=5.5)
    axes[2].set_title("(c) Vocabulary used", fontsize=9)

    figure_legend(fig, axes[2])
    fig.tight_layout()
    save(fig, "tokenizer_intrinsic.png", TOK_OUT_DIR)


def plot_tokenizer_noise_robustness():

    data = load_json("tokenizer_noise_robustness.json")
    if not data:

        print("  SKIP tokenizer_noise_robustness.png: run tokenizer_noise_robustness.py first")
        return

    # only the noise pairs that are in the file
    labels = [label for _, _, label in NOISE_PAIRS if label in data]

    def get(label, tok, key):

        r = data[label].get(tok, {})
        return r.get(key) if r.get("status") == "ok" else None

    fig, axes = plt.subplots(1, 2, figsize=(TW, 2.2))

    grouped_bars(axes[0], labels, [l.split(":")[0] for l in labels],
                 lambda l, t: get(l, t, "pct_docs_resegmented"), "% of documents", fmt=lambda v: f"{v:.0f}")
    axes[0].set_title("(a) Documents resegmented", fontsize=9)

    grouped_bars(axes[1], labels, [l.split(":")[0] for l in labels],
                 lambda l, t: get(l, t, "mean_token_edit_rate_on_changed_docs"), "Token edit distance / length")
    axes[1].set_title("(b) Token edit rate (changed documents)", fontsize=9)

    figure_legend(fig, axes[1])
    fig.tight_layout()
    save(fig, "tokenizer_noise_robustness.png", TOK_OUT_DIR)


def plot_code_tokenization():

    data = load_json("code_tokenization_eval.json")
    if not data:

        print("  SKIP code_tokenization.png: run code_tokenization_eval.py first")
        return

    # domains that the code eval actually ran on
    domains = [d for d in DOMAINS if d in data]

    def get(dom, tok, key, scale=1.0):

        r = data[dom].get(tok, {})
        # The numbers for the whole domain are under overall
        v = r.get("overall", {}).get(key) if r.get("status") == "ok" else None
        return v * scale if v is not None else None

    fig, axes = plt.subplots(1, 2, figsize=(TW, 2.2))

    grouped_bars(axes[0], domains, [SHORT_DOMAIN[d] for d in domains],
                 lambda d, t: get(d, t, "ast_boundary_alignment", 100), "% of syntax-tree leaves")
    axes[0].set_title("(a) Syntax-tree leaves aligned", fontsize=9)
    axes[0].set_ylim(0, 105)

    grouped_bars(axes[1], domains, [SHORT_DOMAIN[d] for d in domains],
                 lambda d, t: get(d, t, "mean_tokens_per_identifier"), "Tokens per identifier",
                 fmt=lambda v: f"{v:.1f}")
    axes[1].set_title("(b) Tokens per identifier", fontsize=9)

    figure_legend(fig, axes[1])
    fig.tight_layout()
    save(fig, "code_tokenization.png", TOK_OUT_DIR)


if __name__ == "__main__":

    # make every plot one after another
    print("Generating language model result plots…")
    plot_heatmap()
    plot_grouped_bars()
    plot_tokenizer_ranking()
    plot_clean_vs_noisy()
    plot_generalization_gap()
    plot_loss_curves()
    plot_char_normalized_loss()
    plot_byte_normalized_loss()
    plot_normalized_ranking()
    plot_bpc_excl_unk()
    plot_lm_efficiency()
    plot_lm_robustness()
    plot_robustness_combined()
    plot_tokenizer_intrinsic()
    plot_tokenizer_noise_robustness()
    plot_code_tokenization()
    print(f"\nAll plots saved to {OUT_DIR} and {TOK_OUT_DIR}")
