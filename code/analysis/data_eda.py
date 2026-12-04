# EDA pass over the cleaned NL and code corpora  - prints stats and saves plots.

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

try:
    import matplotlib.pyplot as plt
    # report font and sizes shared with the other plotting scripts
    from reporting import report_style
    report_style.apply()
except ImportError:
    plt = None  # plots just get skipped later

### Regex patterns for eda calculations ###
WORD_RE = re.compile(r"\S+")
SPECIAL_RE = re.compile(r"[^\w\s]")
IDENT_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]+")
SENTENCE_RE = re.compile(r"(?<=[.!?])\s+")

CAMEL_RE = re.compile(r"[a-z][A-Z]")
SNAKE_RE = re.compile(r"[a-z]_[a-z]")
UPPER_RE = re.compile(r"[A-Z]{2,}")

### Default result structures used when one of the corpora is missing ###
EMPTY_WS = {"total_lines": 0, "leading_ws": 0, "leading_ws_pct": 0}
EMPTY_REPETITION = {
    "total_sentences": 0,
    "unique_sentences": 0,
    "repeated_sentences": 0,
    "repetition_pct": 0,
    "top_repeated": [],
}
EMPTY_IDENTIFIERS = {
    "total_words": 0,
    "camel_case": 0,
    "snake_case": 0,
    "all_caps": 0,
    "camel_pct": 0,
    "snake_pct": 0,
    "upper_pct": 0,
}


### Stores counts of lengths of words in corpus ###
def word_length_distribution(documents):

    # stores counts
    lengths = Counter()
    for text in documents:
        # Find words using re and update counter
        lengths.update(len(word) for word in WORD_RE.findall(text))

    return lengths


### Readable table showing word length distributions ###
def report_word_lengths(lengths, label):

    total = sum(lengths.values()) # total num of words
    # avergae word length
    mean = sum(length * count for length, count in lengths.items()) / total if total else 0

    # print table, lable is just nl or code
    print(f"\n===  Word Length Distribution  - {label} ===")
    print(f"  Total words : {total:,}")
    print(f"  Mean length : {mean:.2f} chars")
    print(f"  {'Length':>6}  {'Count':>10}  {'%':>6}")

    # how often lengths appear and percentage of corpus
    for length in sorted(lengths):

        pct = lengths[length] / total * 100 if total else 0
        print(f"  {length:>6}  {lengths[length]:>10,}  {pct:>5.1f}%")


### how often a special character appears ###
def special_char_frequency(documents):

    freq = Counter()
    # count every character thats not a letter digit or space
    for text in documents:
        freq.update(SPECIAL_RE.findall(text))

    return freq


### report for the special caharacters ###
def report_special_chars(freq, label, top_n=30):

    total = sum(freq.values())

    # prints the top special characters
    print(f"\n=== Special Character Frequency (top {top_n})  - {label} ===")
    print(f"  Total special chars : {total:,}")
    print(f"  {'Char':>6}  {'Count':>10}  {'%':>6}")

    for char, count in freq.most_common(top_n):

        pct = count / total * 100 if total else 0
        # Show newlines and tabs escaped so the table stays readable
        shown = repr(char) if char in ("\n", "\t", "\r") else char
        print(f"  {shown:>6}  {count:>10,}  {pct:>5.1f}%")


### measures how the vocab grows as more documents are processed ###
def vocabulary_growth(documents):

    seen = set()
    growth = []

    # add each docs words to the seen set and record the size so far
    for text in documents:

        seen.update(word.lower() for word in WORD_RE.findall(text))
        growth.append(len(seen))

    return growth


### print the vocab growth rate ###
def report_vocab_growth(growth, label):

    print(f"\n===  Vocabulary Growth  - {label} ===")
    print(f"  Final vocabulary size : {growth[-1]:,} unique words")
    print(f"  {'Docs processed':>15}  {'Unique words':>14}")

    # print the vocab size at a few points through the corpus
    for pct in (0.1, 0.25, 0.5, 0.75, 1.0):

        idx = int(len(growth) * pct) - 1
        if idx >= 0:
            print(f"  {idx + 1:>15,}  {growth[idx]:>14,}")


### measure the leading white space/indentation in code ###
def whitespace_analysis(documents):

    total_lines = 0
    leading_ws = 0

    for text in documents:

        # Count lines that start with a space or tab
        for line in text.splitlines():

            total_lines += 1
            if line.startswith((" ", "\t")):
                leading_ws += 1

    return {
        "total_lines": total_lines,
        "leading_ws": leading_ws,
        "leading_ws_pct": leading_ws / total_lines * 100 if total_lines else 0,
    }


### measures repeated sentence level content ###
def repetition_rate(documents):

    counts = Counter()

    for text in documents:

        for sentence in SENTENCE_RE.split(text):

            sentence = sentence.strip()
            # only count longer sentences so tiny fragments dont count as repeats
            if len(sentence) > 20:
                counts[sentence] += 1

    # Keep the sentences that show up more than once
    repeated = {sentence: count for sentence, count in counts.items() if count > 1}

    return {
        "total_sentences": sum(counts.values()),
        "unique_sentences": len(counts),
        "repeated_sentences": len(repeated),
        "repetition_pct": len(repeated) / len(counts) * 100 if counts else 0,
        "top_repeated": counts.most_common(10),
    }


# var names/identifiers in code
def identifier_composition(documents):

    camel = 0
    snake = 0
    upper = 0
    total = 0

    for text in documents:

        # each identifier only goes in one group
        for word in IDENT_RE.findall(text):

            total += 1
            if CAMEL_RE.search(word):
                camel += 1
            elif SNAKE_RE.search(word):
                snake += 1
            elif UPPER_RE.search(word):
                upper += 1

    return {
        "total_words": total,
        "camel_case": camel,
        "snake_case": snake,
        "all_caps": upper,
        "camel_pct": camel / total * 100 if total else 0,
        "snake_pct": snake / total * 100 if total else 0,
        "upper_pct": upper / total * 100 if total else 0,
    }


def save_figure(fig, path):

    fig.tight_layout()
    fig.savefig(path, dpi=150)
    # vector copy for the report (the module framework asks for vector figures)
    fig.savefig(path.with_suffix(".pdf"))
    plt.close(fig)
    print(f"  Saved: {path}")


def save_plots(nl_lengths, code_lengths, nl_freq, code_freq, nl_growth, code_growth, ws_nl, ws_code,
               ident_nl, ident_code, plots_dir):

    plots_dir.mkdir(parents=True, exist_ok=True)

    # Word length distribution
    fig, ax = plt.subplots(figsize=(12, 5))
    # x axis goes up to at least 30
    max_len = max(
        max(nl_lengths) if nl_lengths else 0,
        max(code_lengths) if code_lengths else 0,
        30,
    )
    x_values = list(range(1, max_len + 1))
    nl_total = sum(nl_lengths.values())
    code_total = sum(code_lengths.values())

    # plot each length as a percentage of all words
    ax.plot(x_values, [nl_lengths.get(length, 0) / nl_total * 100 if nl_total else 0 for length in x_values],
            label="Natural Language", marker="o", markersize=3)
    ax.plot(x_values, [code_lengths.get(length, 0) / code_total * 100 if code_total else 0 for length in x_values],
            label="Source Code", marker="s", markersize=3)
    ax.set_xlabel("Word / token length (characters)")
    ax.set_ylabel("% of words")
    ax.set_title("Word Length Distribution")
    ax.legend()
    save_figure(fig, plots_dir / "word_length_dist.png")

    # Special character frequency
    fig, axes = plt.subplots(1, 2, figsize=(16, 5))
    # One bar chart per domain
    for ax, freq, label in ((axes[0], nl_freq, "Natural Language"), (axes[1], code_freq, "Source Code")):

        top_chars = freq.most_common(15)
        if top_chars:

            chars, counts = zip(*top_chars)
            ax.bar(range(len(chars)), counts)
            ax.set_xticks(range(len(chars)))
            ax.set_xticklabels([repr(char) if char in ("\n", "\t") else char for char in chars])
            ax.set_ylabel("Count")

        ax.set_title(f"Special Char Frequency  - {label}")

    save_figure(fig, plots_dir / "special_char_freq.png")

    # Vocabulary growth
    fig, ax = plt.subplots(figsize=(12, 5))
    # plotted in millions so the y-axis states its unit instead of matplotlibs 1e7 offset label
    if nl_growth:
        ax.plot(range(1, len(nl_growth) + 1), [n / 1e6 for n in nl_growth], label="Natural Language")
    if code_growth:
        ax.plot(range(1, len(code_growth) + 1), [n / 1e6 for n in code_growth], label="Source Code")

    ax.set_xlabel("Documents processed")
    ax.set_ylabel("Unique word types (millions)")
    ax.set_title("Vocabulary Growth Curves")
    ax.legend()
    save_figure(fig, plots_dir / "vocab_growth.png")

    # Indentation rate
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(["Natural Language", "Source Code"], [ws_nl["leading_ws_pct"], ws_code["leading_ws_pct"]])
    ax.set_ylabel("% of lines with leading whitespace")
    ax.set_title("Indentation Rate by Domain")
    save_figure(fig, plots_dir / "indentation_rate.png")

    # Identifier composition
    fig, ax = plt.subplots(figsize=(8, 4))
    x_values = [0, 1, 2]
    width = 0.35
    nl_values = [ident_nl["camel_pct"], ident_nl["snake_pct"], ident_nl["upper_pct"]]
    code_values = [ident_code["camel_pct"], ident_code["snake_pct"], ident_code["upper_pct"]]

    ax.bar([x - width / 2 for x in x_values], nl_values, width, label="Natural Language")
    ax.bar([x + width / 2 for x in x_values], code_values, width, label="Source Code")
    ax.set_xticks(x_values)
    ax.set_xticklabels(["camelCase", "snake_case", "ALL_CAPS"])
    ax.set_ylabel("% of identifiers")
    ax.set_title("Identifier Composition by Domain")
    ax.legend()
    save_figure(fig, plots_dir / "identifier_composition.png")


def save_overview(stats, plots_dir):
    """ One report figure for the three NL vs code differences that matter for tokenization """

    # (a) word lengths, (b) which symbols are used, (c) how fast new words keep appearing
    from matplotlib import gridspec
    colors = report_style.DOMAIN_COLORS
    fig = plt.figure(figsize=(report_style.TEXTWIDTH, 2.4))
    grid = gridspec.GridSpec(1, 3, figure=fig, width_ratios=[1, 1.55, 1])

    # Panel a word length lines
    ax = fig.add_subplot(grid[0])
    for dom, label in (("nl", "NL"), ("code", "Code")):

        # json keys come back as strings so turn them into ints
        lengths = {int(k): v for k, v in stats["word_lengths"][dom].items()}
        total = sum(lengths.values())
        xs = list(range(1, 31))
        ax.plot(xs, [100 * lengths.get(x, 0) / total for x in xs], color=colors[dom], label=label)

    ax.set_xlabel("Word length (characters)")
    ax.set_ylabel("% of words")
    ax.set_title("(a) Word length")
    ax.legend()

    # panel b symbol shares as a percentage of all symbols
    ax = fig.add_subplot(grid[1])
    shares = {dom: {ch: 100 * n / stats["special_char_totals"][dom] for ch, n in stats["special_chars"][dom].items()}
              for dom in ("nl", "code")}
    # the symbols in either domains top 8, ordered by how common they are in code
    top = sorted(set(list(shares["nl"])[:8]) | set(list(shares["code"])[:8]),
                 key=lambda ch: -(shares["code"].get(ch, 0)))
    x = range(len(top))
    width = 0.4
    ax.bar([i - width / 2 for i in x], [shares["nl"].get(ch, 0) for ch in top], width, color=colors["nl"], label="NL")
    ax.bar([i + width / 2 for i in x], [shares["code"].get(ch, 0) for ch in top], width, color=colors["code"], label="Code")
    ax.set_xticks(list(x))
    # typewriter font and 10 pt so each symbol can be read without zooming in
    ax.set_xticklabels(top, fontsize=10, family=["cmtt10", "DejaVu Sans Mono"])
    ax.set_ylabel("% of symbols")
    ax.set_title("(b) Most frequent symbols")
    ax.legend()

    # Panel c vocab growth from the sampled points
    ax = fig.add_subplot(grid[2])
    for dom, label in (("nl", "NL"), ("code", "Code")):

        pts = stats["vocab_growth"][dom]
        ax.plot([p[0] / 1000 for p in pts], [p[1] / 1e6 for p in pts], color=colors[dom], label=label)

    ax.set_xlabel("Documents (thousands)")
    ax.set_ylabel("Unique words (millions)")
    ax.set_title("(c) Vocabulary growth")
    ax.legend()

    fig.tight_layout()
    report_style.save(fig, plots_dir / "eda_overview")


def main():

    # command line options for where the data is and where plots go
    parser = argparse.ArgumentParser(description="Pre-tokenizer EDA on cleaned NL and code corpora.")
    parser.add_argument("--nl-dir", type=Path, default=None,
                        help="Directory of cleaned natural-language .txt files (e.g. clean/). By default the NL "
                             "documents are read from the corpus splits instead.")
    parser.add_argument("--corpus-dir", type=Path, default=Path("corpus"),
                        help="Directory holding nl_{train,val,test}.txt, used when --nl-dir isn't given.")
    parser.add_argument("--code-jsonl", type=Path, default=Path("data/clean/code/code_clean.jsonl"),
                        help="Cleaned code JSONL file produced by clean_code.py.")
    parser.add_argument("--plots-dir", type=Path, default=Path("plots/nl_eda"),
                        help="Directory used for saved plots.")
    args = parser.parse_args()

    # relative paths are taken from the src folder
    base_dir = Path(__file__).resolve().parent.parent
    resolve = lambda p: p if p.is_absolute() else base_dir / p

    nl_dir = resolve(args.nl_dir) if args.nl_dir else None
    corpus_dir = resolve(args.corpus_dir)
    code_jsonl = resolve(args.code_jsonl)
    plots_dir = resolve(args.plots_dir)

    print(f"NL documents    : {nl_dir if nl_dir else corpus_dir / 'nl_{train,val,test}.txt'}")
    print(f"Code JSONL      : {code_jsonl}")
    print(f"Plots directory : {plots_dir}  ({'enabled' if plt else 'disabled  - install matplotlib'})")

    # Load the nl documents from clean or from the corpus splits
    nl_docs = []
    if nl_dir:

        ### Load each cleaned nl file as one document ###
        # all txt files and sorts - order is consistent
        files = sorted(nl_dir.glob("*.txt"))
        if not files:
            print(f"  WARNING: no .txt files found in {nl_dir}", file=sys.stderr)

        for path in files:

            text = path.read_text(encoding="utf-8").strip()
            if text: # keep all non empty files - there shouldnt be
                nl_docs.append(text)

    else:

        # The NL corpus splits hold exactly the same cleaned articles as clean/ (clean_text.py writes each
        # cleaned article to clean/ and shuffled to nl_{train,val,test}.txt) so reading them gives the same
        # documents without needing clean/ which isnt kept with the training data. Only the order differs
        # which changes nothing except the order the vocabulary growth curve visits documents in
        for split in ("train", "val", "test"):

            path = corpus_dir / f"nl_{split}.txt"
            if not path.exists():

                print(f"  WARNING: NL corpus split not found: {path}", file=sys.stderr)
                continue

            # split each file back into docs using the end of doc marker
            nl_docs += [doc.strip() for doc in path.read_text(encoding="utf-8").split("<|endofdoc|>") if doc.strip()]

    ### Load each JSONL row and extract the cleaned code stored in the text field ###
    code_docs = []
    if not code_jsonl.exists():
        print(f"  WARNING: code JSONL not found: {code_jsonl}", file=sys.stderr)
    else:

        with code_jsonl.open(encoding="utf-8") as fileHandle: # opens and closes the file

            for line in fileHandle:

                line = line.strip()
                if not line:
                    continue

                # extracts the text field of json obj
                code_docs.append(json.loads(line)["text"])

        # filters out empty strings
        code_docs = [doc for doc in code_docs if doc]

    print(f"\nNL documents   loaded: {len(nl_docs):,}")
    print(f"Code documents loaded: {len(code_docs):,}")

    # stop if theres nothing to analyse
    if not nl_docs and not code_docs:

        print("ERROR: no documents loaded in either domain.", file=sys.stderr)
        sys.exit(1)

    # word lengths for both domains
    nl_lengths = word_length_distribution(nl_docs) if nl_docs else Counter()
    code_lengths = word_length_distribution(code_docs) if code_docs else Counter()
    if nl_lengths:
        report_word_lengths(nl_lengths, "Natural Language")
    if code_lengths:
        report_word_lengths(code_lengths, "Source Code")

    # Special character counts for both domains
    nl_freq = special_char_frequency(nl_docs) if nl_docs else Counter()
    code_freq = special_char_frequency(code_docs) if code_docs else Counter()
    if nl_freq:
        report_special_chars(nl_freq, "Natural Language")
    if code_freq:
        report_special_chars(code_freq, "Source Code")

    # vocab growth for both domains
    nl_growth = vocabulary_growth(nl_docs) if nl_docs else []
    code_growth = vocabulary_growth(code_docs) if code_docs else []
    if nl_growth:
        report_vocab_growth(nl_growth, "Natural Language")
    if code_growth:
        report_vocab_growth(code_growth, "Source Code")

    # The rest of the stats fall back to empty results if a domain is missing
    ws_nl = whitespace_analysis(nl_docs) if nl_docs else EMPTY_WS
    ws_code = whitespace_analysis(code_docs) if code_docs else EMPTY_WS
    rep_nl = repetition_rate(nl_docs) if nl_docs else EMPTY_REPETITION
    rep_code = repetition_rate(code_docs) if code_docs else EMPTY_REPETITION
    ident_nl = identifier_composition(nl_docs) if nl_docs else EMPTY_IDENTIFIERS
    ident_code = identifier_composition(code_docs) if code_docs else EMPTY_IDENTIFIERS

    ### Sid eby side comparison btwen nl and code, for mixed domain ###
    print("\n=== Natural Language vs. Source Code ===")

    print("\n  -- Whitespace / indentation --")
    print(f"  {'':30} {'NL':>10} {'Code':>10}")
    print(f"  {'Total lines':30} {ws_nl['total_lines']:>10,} {ws_code['total_lines']:>10,}")
    print(f"  {'Lines with leading whitespace':30} {ws_nl['leading_ws_pct']:>9.1f}% {ws_code['leading_ws_pct']:>9.1f}%")

    print("\n  -- Repetition / boilerplate --")
    print(f"  {'':30} {'NL':>10} {'Code':>10}")
    print(f"  {'Total sentences/segments':30} {rep_nl['total_sentences']:>10,} {rep_code['total_sentences']:>10,}")
    print(f"  {'Repeated segment types':30} {rep_nl['repetition_pct']:>9.1f}% {rep_code['repetition_pct']:>9.1f}%")

    print("\n  -- Identifier composition --")
    print(f"  {'':30} {'NL':>10} {'Code':>10}")
    print(f"  {'Total identifiers':30} {ident_nl['total_words']:>10,} {ident_code['total_words']:>10,}")
    print(f"  {'camelCase':30} {ident_nl['camel_pct']:>9.1f}% {ident_code['camel_pct']:>9.1f}%")
    print(f"  {'snake_case':30} {ident_nl['snake_pct']:>9.1f}% {ident_code['snake_pct']:>9.1f}%")
    print(f"  {'ALL_CAPS':30} {ident_nl['upper_pct']:>9.1f}% {ident_code['upper_pct']:>9.1f}%")

    # the code segments too so the report can say what the repeated code actually is
    for title, rep in (("Top repeated NL sentences:", rep_nl), ("Top repeated code segments:", rep_code)):

        if rep["top_repeated"]:

            print(f"\n  {title}")
            for sentence, count in rep["top_repeated"]:

                # Cut long segments short and put them on one line
                sample = sentence[:80].replace("\n", " ")
                print(f"    [{count}x]  {sample}")

    if plt:

        print("\n=== Saving plots ===")
        save_plots(nl_lengths, code_lengths, nl_freq, code_freq, nl_growth, code_growth,
                   ws_nl, ws_code, ident_nl, ident_code, plots_dir)

        # the numbers behind the plots so figures can be restyled later without another full pass over
        # the corpus, vocabulary growth is kept at about 400 points per domain which is plenty for a curve
        def sample(growth):

            step = max(1, len(growth) // 400)
            return [[i + 1, growth[i]] for i in range(0, len(growth), step)] + [[len(growth), growth[-1]]] if growth else []

        # everything the overview figure needs
        stats = {
            "word_lengths": {"nl": dict(nl_lengths), "code": dict(code_lengths)},
            "special_chars": {"nl": dict(nl_freq.most_common(40)), "code": dict(code_freq.most_common(40))},
            "special_char_totals": {"nl": sum(nl_freq.values()), "code": sum(code_freq.values())},
            "vocab_growth": {"nl": sample(nl_growth), "code": sample(code_growth)},
        }
        plots_dir.mkdir(parents=True, exist_ok=True)
        (plots_dir / "eda_stats.json").write_text(json.dumps(stats), encoding="utf-8")
        print(f"  Saved: {plots_dir / 'eda_stats.json'}")

        save_overview(stats, plots_dir)

    else:
        print("\nINFO: matplotlib not found  - skipping plots. Run: pip install matplotlib")


if __name__ == "__main__":
    main()
