""" Shared figure style for the report so every plot uses the same font and size as the text """

# figures are drawn at the width they get printed at so a 9 pt label in the figure is 9 pt on the page
# used by data_eda.py, tokenizer_eda.py, plot_results.py and transducer_scaling.py

import matplotlib
import matplotlib.pyplot as plt

TEXTWIDTH = 6.3  # inches: 210 mm page - 2 x 25 mm margins = 160 mm

# tokenizer colours used in every figure (colourblind safe seaborn values)
TOKENIZER_COLORS = {
    "byte_level_bpe": "#DE8F05",
    "wordpiece": "#029E73",
    "unigram": "#0173B2",
    "word_level": "#CC78BC",
}

# NL and code in the EDA figures, different from the tokenizer colours
DOMAIN_COLORS = {"nl": "#4C72B0", "code": "#C44E52"}


def apply():
    """ Set matplotlib to the report style """

    # cmr10 is computer modern but its missing some symbols so DejaVu Serif fills those in
    # it also has no minus sign which is why tick labels use mathtext
    # pdf.fonttype 42 keeps the text as text in the pdf
    matplotlib.rcParams.update({
        "font.family": ["cmr10", "DejaVu Serif"],
        "mathtext.fontset": "cm",
        "axes.formatter.use_mathtext": True,
        "font.size": 9,
        "axes.titlesize": 9,
        "axes.titleweight": "normal",
        "axes.labelsize": 9,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 8,
        "figure.titlesize": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.grid.axis": "y",
        "grid.color": "#e5e5e5",
        "grid.linewidth": 0.5,
        "axes.linewidth": 0.6,
        "lines.linewidth": 1.3,
        "lines.markersize": 3.5,
        "legend.frameon": False,
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.02,
        "savefig.facecolor": "white",
        "pdf.fonttype": 42,
    })


def figure(width_fraction=1.0, height=2.2, **kwargs):
    """ plt.subplots at a fraction of the text width """

    # Height stays in inches so all the figures line up
    return plt.subplots(figsize=(TEXTWIDTH * width_fraction, height), **kwargs)


def save(fig, path):
    """ Save the figure as a pdf for the report and a png for looking at """

    # make the folder first in case it isnt there
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path.with_suffix(".pdf"))
    fig.savefig(path.with_suffix(".png"))
    # close it so figures dont pile up in memory
    plt.close(fig)

    print(f"  saved → {path.with_suffix('.pdf')}")
