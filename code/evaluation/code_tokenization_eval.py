# Code tokenization quality metrics (TokEval section 3.6) - checks
# whether each tokenizer's token boundaries respect the syntactic structure of source code,
# using tree-sitter ASTs. CPU-only, needs only the trained tokenizers + code test corpus.
#
# Metrics per (domain, tokenizer):
#   - AST boundary alignment: fraction of AST leaf nodes (identifiers, keywords, literals)
#     whose character span starts AND ends on a token boundary
#   - identifier fragmentation: fraction of identifiers covered by more than one token,
#     and mean tokens per identifier
#   - indentation consistency (Python only - the whitespace-sensitive language in the
#     corpus): Spearman correlation between a line's block-nesting depth and the number of
#     tokens covering its leading indentation
#
# Token spans: a token like " return" or "▁return" carries a leading-space marker by
# convention (byte-level BPE / SentencePiece), so each token's span is trimmed of
# surrounding whitespace before its boundaries are taken - otherwise every such token
# would count as misaligned purely because of how the tokenizer attaches spaces.
# Whitespace-only tokens keep their raw span.
#
# Language of each document: the corpus files don't record it, so it's recovered by
# matching each test document back to data/clean/code/code_clean.jsonl (written by
# cleaning/clean_code.py), whose "path" starts with the language folder. noisy_code
# documents are paired with code_test.txt by position (noise_code.py keeps documents
# 1:1, see tokenizer_noise_robustness.py); mixed documents are matched by text, and the
# NL documents in it are skipped.

import argparse
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

# add the src folder to the path so the imports work
_SRC = Path(__file__).resolve().parent.parent
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from evaluation.tokenizer_eval import TOKENIZERS, load_tokenizer_handle

try:
    from tree_sitter_language_pack import get_parser
except ImportError:
    print("Missing dependency. Run: pip install tree-sitter-language-pack", file=sys.stderr)
    sys.exit(1)

SEPARATOR = "<|endofdoc|>"

# language folder name (scrapers/scrape_code_dataset.py) -> tree-sitter grammar name
TS_GRAMMAR = {
    "python": "python", "javascript": "javascript", "java": "java", "c-sharp": "csharp",
    "cpp": "cpp", "php": "php", "c": "c",
}

# (domain, test file, how documents get their language)
DOMAIN_FILES = [
    ("code", "code_test.txt", "text"),
    ("noisy_code", "code_test_medium.txt", "position"),
    ("mixed", "mixed_60_40_test.txt", "text"),
]

LITERAL_HINTS = ("integer", "float", "number", "string", "char", "true", "false", "null",
                 "none", "literal", "boolean")


def read_docs(path):

    # split the file on the separator and drop empty docs
    return [d.strip() for d in path.read_text(encoding="utf-8").split(SEPARATOR) if d.strip()]


def _text_key(text):

    # read_text() normalises newlines, so normalise the JSONL side the same way before hashing
    norm = text.replace("\r\n", "\n").replace("\r", "\n").strip()

    # Hash it so the lookup key stays short
    return hashlib.sha1(norm.encode("utf-8")).hexdigest()


def load_language_index(jsonl_path):
    """ Map each cleaned code document to its language folder """

    index = {}
    with jsonl_path.open(encoding="utf-8") as f:

        for line in f:

            if line.strip():
                doc = json.loads(line)
                # the first part of the path is the language folder
                index[_text_key(doc["text"])] = doc["path"].split("/", 1)[0]

    return index


#################### token spans ####################

def token_char_spans(tok_name, handle, raw, text):
    """ Start and end character of each token in text before trimming """

    if tok_name == "byte_level_bpe":

        # byte-lossless: walk token byte lengths, map byte offsets to char offsets
        byte_to_char = []
        # one entry per byte saying which character it belongs to
        for ci, ch in enumerate(text):

            byte_to_char.extend([ci] * len(ch.encode("utf-8")))

        # extra entry so the end of the text has a char offset too
        byte_to_char.append(len(text))

        spans = []
        pos = 0
        for tid in handle.encode(text):

            # Number of bytes this token covers
            n = len(handle.token_bytes(tid))
            start_c = byte_to_char[pos]
            end_b = pos + n

            # a token ending mid-character extends to the end of that character
            if end_b >= len(byte_to_char) - 1 or byte_to_char[end_b] != byte_to_char[end_b - 1]:
                end_c = byte_to_char[end_b]
            else:
                end_c = byte_to_char[end_b] + 1

            spans.append((start_c, end_c))
            pos = end_b

        return spans

    if tok_name == "unigram":

        # sentencepiece gives the begin and end of each piece directly
        proto = raw._sp.encode(text, out_type="immutable_proto")
        return [(p.begin, p.end) for p in proto.pieces if p.end > p.begin]

    # HuggingFace wordpiece / word_level: offsets already map back to the original text
    return [(s, e) for s, e in raw.encode(text).offsets if e > s]


def load_raw_tokenizer(tok_name, domain, tok_dir):

    # byte level bpe doesnt need a raw tokenizer so it gets None
    if tok_name == "unigram":

        from tokenizers.unigram import UnigramTokenizer
        return UnigramTokenizer.from_file(str(tok_dir / domain / "unigram.model"))

    if tok_name in ("wordpiece", "word_level", "wordpiece_bytelevel", "bpe_bert", "bpe_punct"):

        from tokenizers import Tokenizer as _HFTok
        return _HFTok.from_file(str(tok_dir / domain / f"{tok_name}.json"))

    return None


#################### AST traversal ####################

def iter_leaves(root):
    """ Give each leaf we care about with its category, skipping anything inside an ERROR subtree """

    # Walk the tree with a stack and remember if were inside an error node
    stack = [(root, False)]
    while stack:

        node, in_error = stack.pop()
        in_error = in_error or node.type == "ERROR"

        if node.child_count == 0:

            if in_error or node.is_missing or node.end_byte <= node.start_byte:
                continue

            # work out if its an identifier, keyword or literal
            t = node.type
            if "identifier" in t or t == "name":
                yield node, "identifier"
            elif not node.is_named and t.isalpha():
                yield node, "keyword"
            elif any(h in t for h in LITERAL_HINTS):
                yield node, "literal"

            continue

        # not a leaf so look at its children
        for child in node.children:
            stack.append((child, in_error))


def spearman(x, y):
    """ Spearman correlation with tied values given their average rank """

    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if len(x) < 3 or np.all(x == x[0]) or np.all(y == y[0]):
        return None  # undefined when either variable is constant

    def rank(a):

        # sort and keep the original positions
        order = a.argsort(kind="mergesort")
        ranks = np.empty(len(a), dtype=float)
        sorted_a = a[order]
        i = 0

        while i < len(a):

            # find the end of the run of equal values
            j = i
            while j + 1 < len(a) and sorted_a[j + 1] == sorted_a[i]:
                j += 1

            # Every value in a run of ties gets the middle rank
            ranks[order[i:j + 1]] = (i + j) / 2
            i = j + 1

        return ranks

    # spearman is just pearson on the ranks
    return float(np.corrcoef(rank(x), rank(y))[0, 1])


#################### per-document evaluation ####################

def evaluate_doc(text, grammar, parser, spans, acc):

    # parse the document into a syntax tree
    data = text.encode("utf-8")
    tree = parser.parse(data)
    root = tree.root_node
    acc["docs"] += 1
    acc["docs_with_parse_errors"] += int(root.has_error)

    # Map byte offsets from tree sitter to char offsets
    byte_to_char = []
    for ci, ch in enumerate(text):

        byte_to_char.extend([ci] * len(ch.encode("utf-8")))

    byte_to_char.append(len(text))

    # trim spaces off each token span unless the token is only whitespace
    trimmed = []
    for start, end in spans:

        s, e = start, end
        while s < e and text[s].isspace():
            s += 1
        while e > s and text[e - 1].isspace():
            e -= 1

        trimmed.append((s, e) if s < e else (start, end))

    # every place a trimmed token starts or ends
    boundaries = set()
    for s, e in trimmed:

        boundaries.add(s)
        boundaries.add(e)

    starts = np.array([s for s, _ in trimmed]) if trimmed else np.zeros(0, dtype=int)
    ends = np.array([e for _, e in trimmed]) if trimmed else np.zeros(0, dtype=int)

    # check each leaf of the syntax tree
    for node, cat in iter_leaves(root):

        s = byte_to_char[node.start_byte]
        e = byte_to_char[node.end_byte]
        if s >= e or any(ch.isspace() for ch in text[s:e]):
            continue  # multi-word string/comment content - no tokenizer is expected to align these

        # a leaf is aligned if both ends land on token boundaries
        aligned = s in boundaries and e in boundaries
        acc["leaves"][cat] += 1
        acc["aligned"][cat] += int(aligned)

        # how many tokens cover the identifier
        if cat == "identifier":
            n_tok = int(np.count_nonzero((starts < e) & (ends > s)))
            acc["ident_tokens"].append(n_tok)

    # indentation only for python
    if grammar == "python":

        lines = text.split("\n")
        raw_starts = np.array([s for s, _ in spans]) if spans else np.zeros(0, dtype=int)
        raw_ends = np.array([e for _, e in spans]) if spans else np.zeros(0, dtype=int)
        char_pos = 0

        for row, line in enumerate(lines):

            # work out how much leading whitespace the line has
            stripped = line.lstrip(" \t")
            indent = len(line) - len(stripped)

            # Only indented code lines not blank or comment lines
            if stripped and not stripped.startswith("#") and indent > 0:

                # how many blocks deep this line is
                col_b = len(line[:indent].encode("utf-8"))
                node = root.descendant_for_point_range((row, col_b), (row, col_b))
                depth = 0
                while node is not None:

                    depth += int(node.type == "block")
                    node = node.parent

                # tokens that cover the indentation
                region_s = char_pos
                region_e = char_pos + indent
                n_ws = int(np.count_nonzero((raw_starts < region_e) & (raw_ends > region_s)))
                acc["indent_depth"].append(depth)
                acc["indent_ws_tokens"].append(n_ws)

            # move on to the start of the next line
            char_pos += len(line) + 1


def new_acc():

    # Empty totals for one group of documents
    return {
        "docs": 0, "docs_with_parse_errors": 0,
        "leaves": defaultdict(int), "aligned": defaultdict(int),
        "ident_tokens": [], "indent_depth": [], "indent_ws_tokens": [],
    }


def summarise(acc):

    # add up the leaves over all the categories
    total_leaves = sum(acc["leaves"].values())
    total_aligned = sum(acc["aligned"].values())
    idents = np.asarray(acc["ident_tokens"])
    rho = spearman(acc["indent_depth"], acc["indent_ws_tokens"])

    return {
        "n_docs": acc["docs"],
        "parse_error_doc_rate": round(acc["docs_with_parse_errors"] / acc["docs"], 4) if acc["docs"] else None,
        "n_leaves": total_leaves,
        "ast_boundary_alignment": round(total_aligned / total_leaves, 6) if total_leaves else None,
        "ast_alignment_by_category": {
            cat: round(acc["aligned"][cat] / n, 6) for cat, n in sorted(acc["leaves"].items()) if n
        },
        "n_identifiers": int(len(idents)),
        "identifier_fragmentation_rate": round(float(np.mean(idents > 1)), 6) if len(idents) else None,
        "mean_tokens_per_identifier": round(float(np.mean(idents)), 4) if len(idents) else None,
        "n_indented_python_lines": len(acc["indent_depth"]),
        "indentation_spearman": round(rho, 4) if rho is not None else None,
        # rho is undefined when the tokenizer spends the same number of tokens on indentation at
        # every depth (e.g. a whole indentation run is always one token, or whitespace is dropped)
        "indent_ws_tokens_constant": bool(acc["indent_ws_tokens"]) and len(set(acc["indent_ws_tokens"])) == 1,
        "mean_indent_ws_tokens": round(float(np.mean(acc["indent_ws_tokens"])), 4) if acc["indent_ws_tokens"] else None,
    }


def main():

    # command line options
    parser = argparse.ArgumentParser(description="Code tokenization quality via tree-sitter ASTs (CPU-only).")
    parser.add_argument("--domain", nargs="+", default=[d for d, _, _ in DOMAIN_FILES],
                        choices=[d for d, _, _ in DOMAIN_FILES])
    parser.add_argument("--tokenizer", nargs="+", default=TOKENIZERS, choices=TOKENIZERS)
    parser.add_argument("--corpus-dir", default="corpus")
    parser.add_argument("--tokenizer-dir", default="trained_tokenizers")
    parser.add_argument("--code-jsonl", default="data/clean/code/code_clean.jsonl",
                        help="Cleaned code JSONL from cleaning/clean_code.py - used to recover each document's language.")
    parser.add_argument("--docs-per-lang", type=int, default=100,
                        help="Documents sampled per language, per domain (first N in file order).")
    parser.add_argument("--max-doc-chars", type=int, default=20000,
                        help="Skip (don't truncate - that would break the syntax) documents longer than this.")
    args = parser.parse_args()

    # paths are relative to the src folder
    src_dir = Path(__file__).resolve().parent.parent
    corpus_dir = src_dir / args.corpus_dir
    tok_dir = src_dir / args.tokenizer_dir
    jsonl_path = src_dir / args.code_jsonl
    if not jsonl_path.exists():

        print(f"ERROR: {jsonl_path} not found - run cleaning/clean_code.py first", file=sys.stderr)
        sys.exit(1)

    # Look up the language for every cleaned code document
    print("Indexing document languages ...")
    lang_index = load_language_index(jsonl_path)
    # one tree sitter parser per language
    ts_parsers = {lang: get_parser(g) for lang, g in TS_GRAMMAR.items()}

    clean_code_docs = None
    results = {}
    # Loop over each domain and its test file
    for domain, test_file, lang_source in DOMAIN_FILES:

        if domain not in args.domain:
            continue

        path = corpus_dir / test_file
        if not path.exists():

            print(f"  SKIP {domain}: {test_file} not found")
            continue

        docs = read_docs(path)

        # noisy code gets its languages from the clean file by position, the others by matching the text
        if lang_source == "position":

            clean_code_docs = clean_code_docs or read_docs(corpus_dir / "code_test.txt")
            langs = [lang_index.get(_text_key(d)) for d in clean_code_docs]
            if len(langs) != len(docs):
                print(f"  WARNING {domain}: {len(docs)} docs vs {len(langs)} clean docs - positional pairing may drift",
                      file=sys.stderr)

        else:
            langs = [lang_index.get(_text_key(d)) for d in docs]

        # deterministic sample: first N documents per language, in file order
        sample = defaultdict(list)
        for doc, lang in zip(docs, langs):

            if lang in TS_GRAMMAR and len(doc) <= args.max_doc_chars and len(sample[lang]) < args.docs_per_lang:
                sample[lang].append(doc)

        n_unmatched = sum(1 for lang in langs[:len(docs)] if lang is None)
        print(f"\nDomain: {domain.upper()}  ({len(docs):,} docs, {n_unmatched:,} without a code language)"
              f"  sample: {dict((k, len(v)) for k, v in sorted(sample.items()))}")

        results[domain] = {}
        # score every tokenizer on the sampled docs
        for tok_name in args.tokenizer:

            try:
                handle = load_tokenizer_handle(tok_name, domain, tok_dir)
                raw = load_raw_tokenizer(tok_name, domain, tok_dir)
                overall = new_acc()
                per_lang = {}

                # go through each language one at a time
                for lang, lang_docs in sorted(sample.items()):

                    acc = new_acc()
                    for doc in lang_docs:

                        spans = token_char_spans(tok_name, handle, raw, doc)
                        evaluate_doc(doc, TS_GRAMMAR[lang], ts_parsers[lang], spans, acc)

                    per_lang[lang] = summarise(acc)

                    # add this language into the overall totals
                    for k in ("docs", "docs_with_parse_errors"):
                        overall[k] += acc[k]
                    for cat in acc["leaves"]:
                        overall["leaves"][cat] += acc["leaves"][cat]
                        overall["aligned"][cat] += acc["aligned"][cat]
                    for k in ("ident_tokens", "indent_depth", "indent_ws_tokens"):
                        overall[k].extend(acc[k])

                summary = summarise(overall)
                results[domain][tok_name] = {"status": "ok", "overall": summary, "by_language": per_lang}
                print(f"  {tok_name:<16}  ast_align={summary['ast_boundary_alignment']:.4f}"
                      f"  ident_frag={summary['identifier_fragmentation_rate']:.4f}"
                      f"  indent_rho={summary['indentation_spearman']}")

            except Exception as exc:
                print(f"  {tok_name:<16}  ERROR: {exc}", file=sys.stderr)
                results[domain][tok_name] = {"status": "error", "error": str(exc)}

    # save the raw results as json
    out_dir = src_dir / "language_model"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "code_tokenization_eval.json").write_text(json.dumps(results, indent=2), encoding="utf-8")

    # text table
    header = (f"{'Tokenizer':<16}  {'Docs':>5}  {'ASTAlign%':>9}  {'IdentAlign%':>11}  {'KwAlign%':>8}"
              f"  {'LitAlign%':>9}  {'IdentFrag%':>10}  {'Tok/Ident':>9}  {'IndentRho':>9}  {'WS-Tok/Ln':>9}")
    sep = "-" * len(header)
    pct = lambda v: f"{v*100:.2f}" if v is not None else "n/a"
    lines = []

    # Build the table rows for each domain
    for domain, toks in results.items():

        lines += [f"\nDomain: {domain.upper()}", sep, header, sep]

        for tok_name, r in sorted(toks.items()):

            # failed tokenizers just show their status
            if r.get("status") != "ok":

                lines.append(f"  {tok_name:<14}  {r.get('status')}")
                continue

            s = r["overall"]
            by = s["ast_alignment_by_category"]
            rho = s["indentation_spearman"]
            ws = s["mean_indent_ws_tokens"]
            lines.append(
                f"  {tok_name:<14}  {s['n_docs']:>5}  {pct(s['ast_boundary_alignment']):>9}"
                f"  {pct(by.get('identifier')):>11}  {pct(by.get('keyword')):>8}  {pct(by.get('literal')):>9}"
                f"  {pct(s['identifier_fragmentation_rate']):>10}  {s['mean_tokens_per_identifier'] or 0:>9.3f}"
                f"  {(f'{rho:.3f}' if rho is not None else 'n/a'):>9}  {(f'{ws:.3f}' if ws is not None else 'n/a'):>9}"
            )

        lines.append(sep)

    # write the table out and print it
    table = "\n".join(lines)
    (out_dir / "code_tokenization_eval_table.txt").write_text(table, encoding="utf-8")

    print(table)
    print(f"\nResults saved to {out_dir}/code_tokenization_eval.json")
    print(f"Table saved to   {out_dir}/code_tokenization_eval_table.txt")


if __name__ == "__main__":
    main()
