# NL-vs-Code binary classifier  - keeps the documents and classifier fixed,
# only swapping the tokenizer, so accuracy differences reflect tokenizer quality.

import argparse
import json
import sys
import time
import tracemalloc
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from experiment_config import DOMAINS as TOKENIZER_DOMAINS


# marks where one document ends and the next starts
DOC_SEP = "<|endofdoc|>"


class WrappedTokenizer:
    """ Small adapter so the rest of the script can treat every tokenizer the same """

    # The four tokenizer implementations do not expose identical APIs, so this
    # class gives them a shared vocab_size() and encode_ids() interface.
    def __init__(self, name, kind, obj):

        self.name = name
        self._kind = kind  # one of: "minbpe", "hf", "spm"
        self._tok = obj

    def vocab_size(self):

        # minbpe keeps its vocab as a dict
        if self._kind == "minbpe":
            return len(self._tok.vocab)

        return self._tok.get_vocab_size()

    def encode_ids(self, text):

        # hf returns an Encoding object so grab the ids from it
        if self._kind == "hf":
            return self._tok.encode(text).ids

        return self._tok.encode(text)  # minbpe and spm


def load_tokenizers(tokenizer_dir, domain):
    """ Load every tokenizer model available for a specific training domain """

    # each domain has its own folder of tokenizers
    domain_dir = tokenizer_dir / domain
    if not domain_dir.exists():

        print(f"  WARNING: tokenizer dir not found: {domain_dir}", file=sys.stderr)
        return []

    # add the project root to sys.path so local tokenizer modules import cleanly
    root = str(tokenizer_dir.parent)
    if root not in sys.path:
        sys.path.insert(0, root)

    # plain BPE was dropped so the classifier compares the same four tokenizers as the LM grid
    specs = [
        (domain_dir / "byte_level_bpe.model", "Byte-Level BPE", "minbpe"),
        (domain_dir / "wordpiece.json", "WordPiece", "hf"),
        (domain_dir / "unigram.model", "Unigram", "spm"),
        (domain_dir / "word_level.json", "Word-Level", "hf"),
    ]

    tokenizers = []
    # try loading each tokenizer that exists
    for path, name, kind in specs:

        # skip any tokenizer that wasnt trained
        if not path.exists():
            continue

        try:
            # our own byte level BPE
            if kind == "minbpe":

                from tokenizers.byte_level_bpe import RegexTokenizer
                tok = RegexTokenizer()
                tok.load(str(path))

            # hugging face json files
            elif kind == "hf":

                from tokenizers import Tokenizer as HFTokenizer
                tok = HFTokenizer.from_file(str(path))

            # otherwise its the unigram one
            else:

                from tokenizers.unigram import UnigramTokenizer
                tok = UnigramTokenizer.from_file(str(path))

            tokenizers.append(WrappedTokenizer(name, kind, tok))
            print(f"  Loaded {name:<18} from {path.name}")

        except Exception as exc:
            # Keep the run going if one tokenizer is missing/broken
            print(f"  SKIP {name}: {exc}", file=sys.stderr)

    return tokenizers


def load_corpus_docs(path, max_docs):
    """ Load a corpus file and split it into documents, streaming rather than reading the whole file up front """

    # Corpus files here can be close to 1GB while max_docs is typically a few hundred - reading
    # the entire file first (the old behaviour) meant loading ~900MB to keep 500 documents,
    # which was the actual bottleneck in this script, not tokenization speed.
    if not path.exists():

        print(f"ERROR: corpus file not found: {path}", file=sys.stderr)
        sys.exit(1)

    docs = []
    buffer = ""
    chunk_size = 1024 * 1024  # 1MB of text at a time

    with path.open("r", encoding="utf-8") as f:

        # keep reading chunks until we have enough docs
        while len(docs) < max_docs:

            chunk = f.read(chunk_size)
            # end of file
            if not chunk:
                break

            buffer += chunk
            parts = buffer.split(DOC_SEP)
            buffer = parts[-1]  # last part may be a document still mid-stream - keep it

            # every part except the last is a full document
            for doc in parts[:-1]:

                doc = doc.strip()
                if doc:  # ignore empty docs

                    docs.append(doc)
                    if len(docs) >= max_docs:
                        break

    if len(docs) < max_docs:

        # EOF reached before hitting max_docs - the buffer may hold one final document
        doc = buffer.strip()
        if doc:
            docs.append(doc)

    return docs[:max_docs]


def build_tfidf(train_seqs, test_seqs, vocab_size, max_features):
    """ Convert token ID sequences into TF-IDF feature matrices """

    # TF counts how often each token appears in a document
    # IDF downweights tokens that appear in many training documents
    # Only the top max_features tokens are kept, using the training set only to avoid test-set leakage
    def count_matrix(token_seqs):

        counts = np.zeros((len(token_seqs), vocab_size), dtype=np.float32)
        for row, ids in enumerate(token_seqs):

            for token_id in ids:

                # Ignore anything outside the expected vocabulary range
                if token_id < vocab_size:
                    counts[row, token_id] += 1

        return counts

    # token counts for train and test
    tf_train = count_matrix(train_seqs)
    tf_test = count_matrix(test_seqs)

    # number of training docs used in the idf
    n_train = len(train_seqs)

    # Document frequency: number of training documents containing each token
    df = (tf_train > 0).sum(axis=0).astype(np.float32)
    # Smooth IDF prevents division by zero and avoids zero weights for very common tokens
    idf = np.log((n_train + 1) / (df + 1)) + 1.0

    # Only rank tokens that actually appeared in training
    # Otherwise unseen tokens get high IDF values but have no real signal
    seen_idx = np.where(df > 0)[0]
    # the features kept are the max_features most frequent tokens in the training documents as in
    # scikit-learns TfidfVectorizer, they used to be the ones with the highest IDF which are the rarest tokens
    # (most appear in a single document) so the classifier saw almost no shared signal and its probabilities
    # stayed close to 0.5 (Brier ~0.22 ECE ~0.4) even when its accuracy was high
    term_freq = tf_train.sum(axis=0)
    top_local = np.argsort(term_freq[seen_idx], kind="stable")[::-1][:max_features]
    top_idx = seen_idx[top_local]
    selected_idf = idf[top_idx]

    # weight the counts by idf using only the kept columns
    X_train = tf_train[:, top_idx] * selected_idf
    X_test = tf_test[:, top_idx] * selected_idf

    # Normalise rows to unit length, leaving empty rows as zeros
    norm_train = np.linalg.norm(X_train, axis=1, keepdims=True)
    norm_test = np.linalg.norm(X_test, axis=1, keepdims=True)

    return X_train / np.where(norm_train == 0, 1, norm_train), X_test / np.where(norm_test == 0, 1, norm_test)


def sigmoid(z):

    # clipped so exp doesnt overflow
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))


def train_logistic(X, y, lr=0.5, epochs=300, l2=1e-4):
    """ Train logistic regression with batch gradient descent """

    # start with all weights at zero
    n_samples, n_features = X.shape
    weights = np.zeros(n_features, dtype=np.float32)
    bias = 0.0

    # One full pass over the data each epoch
    for _ in range(epochs):

        # predicted probability of being code
        probs = sigmoid(X @ weights + bias)

        # Average gradient over the batch  - L2 regularisation is only applied to weights, not the bias
        error = (probs - y) / n_samples
        weights -= lr * (X.T @ error + l2 * weights)
        bias -= lr * error.sum()

    return weights, bias


def evaluate_tokenizer(tokenizer, train_docs, test_docs, y_train, y_test, max_features, epochs, lr):
    """ Encode documents, build TF-IDF vectors, train the classifier, and score it """

    # turn every doc into token ids
    train_seqs = [tokenizer.encode_ids(doc) for doc in train_docs]
    test_seqs = [tokenizer.encode_ids(doc) for doc in test_docs]

    X_train, X_test = build_tfidf(train_seqs, test_seqs, tokenizer.vocab_size(), max_features)

    # Time and memory are only measured for the training step
    tracemalloc.start()
    start = time.perf_counter()
    weights, bias = train_logistic(X_train, y_train, lr=lr, epochs=epochs)
    elapsed = round(time.perf_counter() - start, 3)
    _, peak_mem = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    # raw confidence for calibration, thresholded at 0.5 for the actual label
    probs = sigmoid(X_test @ weights + bias)
    y_pred = (probs >= 0.5).astype(np.int32)

    # standard binary classification metrics
    # Count each type of right and wrong prediction
    tp = int(((y_pred == 1) & (y_test == 1)).sum())
    tn = int(((y_pred == 0) & (y_test == 0)).sum())
    fp = int(((y_pred == 1) & (y_test == 0)).sum())
    fn = int(((y_pred == 0) & (y_test == 1)).sum())

    accuracy = (tp + tn) / len(y_test)
    # Avoid dividing by zero if theres no positives
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0

    # Expected Calibration Error and Brier score - do the model's stated confidences
    # actually match its empirical accuracy?
    # mean squared gap between prob and true label
    brier_score = float(np.mean((probs - y_test) ** 2))

    # split probs into 10 equal width bins
    n_bins = 10
    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    # right=True puts a prob of exactly 0.0 in bin 0 rather than bin -1
    bin_ids = np.digitize(probs, bin_edges[1:-1], right=True)

    ece = 0.0
    # ECE is the weighted gap between confidence and accuracy in each bin
    for b in range(n_bins):

        in_bin = bin_ids == b
        count = int(in_bin.sum())
        if count == 0:
            continue

        confidence = float(probs[in_bin].mean())
        acc_in_bin = float(y_test[in_bin].mean())
        ece += (count / len(probs)) * abs(confidence - acc_in_bin)

    return {
        "accuracy": round(accuracy, 4),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "brier_score": round(brier_score, 6),
        "ece": round(ece, 6),
        "train_time_s": elapsed,
        "peak_memory_mb": round(peak_mem / 1024**2, 2),
        "vocab_size": tokenizer.vocab_size(),
    }


def main():

    # Command line options
    parser = argparse.ArgumentParser(description="Train a NL-vs-Code classifier for each tokenizer.")
    parser.add_argument("--tokenizer-dir", type=Path, default=Path("trained_tokenizers"))
    parser.add_argument("--corpus-dir", type=Path, default=Path("corpus"))
    parser.add_argument("--max-docs", type=int, default=2000,
                        help="Max documents per class per split (default: 2000, the setting the report's results use).")
    parser.add_argument("--max-features", type=int, default=3000, help="Max TF-IDF features (default: 3000).")
    parser.add_argument("--epochs", type=int, default=300, help="Gradient-descent epochs (default: 300).")
    parser.add_argument("--lr", type=float, default=0.5, help="Learning rate (default: 0.5).")
    args = parser.parse_args()

    # repo root
    script_dir = Path(__file__).resolve().parent.parent

    # relative paths are taken from the repo root
    tok_dir = args.tokenizer_dir if args.tokenizer_dir.is_absolute() else script_dir / args.tokenizer_dir
    corpus_dir = args.corpus_dir if args.corpus_dir.is_absolute() else script_dir / args.corpus_dir

    print(f"Tokenizer directory : {tok_dir}")
    print(f"Corpus directory    : {corpus_dir}")
    print(f"Max docs / class    : {args.max_docs}")
    print(f"Max TF-IDF features : {args.max_features}")
    print(f"Epochs              : {args.epochs}\n")

    # NL = 0, Code = 1  - same labels every run, only the tokenizer changes
    nl_train = load_corpus_docs(corpus_dir / "nl_train.txt", args.max_docs)
    code_train = load_corpus_docs(corpus_dir / "code_train.txt", args.max_docs)
    nl_test = load_corpus_docs(corpus_dir / "nl_test.txt", args.max_docs)
    code_test = load_corpus_docs(corpus_dir / "code_test.txt", args.max_docs)

    # join both classes into one train set and one test set
    train_docs = nl_train + code_train
    test_docs = nl_test + code_test
    y_train = np.array([0] * len(nl_train) + [1] * len(code_train), dtype=np.float32)
    y_test = np.array([0] * len(nl_test) + [1] * len(code_test), dtype=np.float32)

    print(f"Train  - NL: {len(nl_train):,} docs   Code: {len(code_train):,} docs")
    print(f"Test   - NL: {len(nl_test):,} docs   Code: {len(code_test):,} docs\n")

    # Load any existing metrics so other results arent overwritten
    metrics_path = tok_dir / "metrics.json"
    existing = json.loads(metrics_path.read_text(encoding="utf-8")) if metrics_path.exists() else {}
    existing.setdefault("classifier", {})

    all_domain_results = {}

    # run the classifier for every tokenizer domain
    for domain in TOKENIZER_DOMAINS:

        tok_domain_dir = tok_dir / domain
        if not tok_domain_dir.exists():

            print(f"  SKIP domain '{domain}': no tokenizer directory found.")
            continue

        print(f"\n{'=' * 60}")
        print(f"  Domain: {domain.upper()}")
        print(f"{'=' * 60}")

        print(f"[Loading tokenizers from {tok_domain_dir}]")
        tokenizers = load_tokenizers(tok_dir, domain)
        if not tokenizers:

            print(f"  No tokenizers loaded for domain '{domain}', skipping.")
            continue

        print(f"\n{'Tokenizer':<20} {'Acc':>6} {'Prec':>6} {'Rec':>6} {'F1':>6}  {'Train(s)':>9}  {'Mem(MB)':>8}")
        print("-" * 72)

        domain_results = {}
        # Same docs and labels for every tokenizer
        for tokenizer in tokenizers:

            m = evaluate_tokenizer(tokenizer, train_docs, test_docs, y_train, y_test,
                                   max_features=args.max_features, epochs=args.epochs, lr=args.lr)
            domain_results[tokenizer.name] = m

            # one row of the results table
            print(f"{tokenizer.name:<20} {m['accuracy']:>6.4f} {m['precision']:>6.4f} {m['recall']:>6.4f} "
                  f"{m['f1']:>6.4f}  {m['train_time_s']:>9.3f}s  {m['peak_memory_mb']:>7.2f}MB")

        all_domain_results[domain] = domain_results
        print()

    # store this run under the classifier key
    existing["classifier"]["nl_vs_code"] = {
        "description": "NL-vs-Code binary classification using TF-IDF + logistic regression",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "max_docs_per_class": args.max_docs,
        "max_features": args.max_features,
        "epochs": args.epochs,
        "domains": all_domain_results,
    }

    # save everything back to the metrics file
    metrics_path.write_text(json.dumps(existing, indent=2), encoding="utf-8")
    print(f"Results saved to {metrics_path}")


if __name__ == "__main__":
    main()
