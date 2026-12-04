""" Small helpers shared by the demo notebooks """

import os
import sys
from pathlib import Path

# the repo root is one folder up from demo
ROOT = Path(__file__).resolve().parent.parent
SEPARATOR = "<|endofdoc|>"


def setup():
    """ Work from the repo root so the local tokenizers package and the result files are found """

    # the scripts are always run from the root as modules so the notebooks do the same
    os.chdir(ROOT)
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))

    return ROOT


def read_docs(path, n_docs=50, max_chars=2_000_000):
    """ First few documents of a corpus file without reading the whole file """

    # the corpus files are up to a gigabyte so only the start is read
    with open(path, encoding="utf-8") as f:
        text = f.read(max_chars)

    docs = [d.strip() for d in text.split(SEPARATOR) if d.strip()]

    # the last document is probably cut off so it is dropped
    if len(docs) > 1:
        docs = docs[:-1]

    return docs[:n_docs]


def read_text(path, max_chars):
    """ The first max_chars characters of a file """

    with open(path, encoding="utf-8") as f:
        return f.read(max_chars)


class quiet:
    """ Hide what the C++ and Rust trainers print straight to the terminal """

    # sentencepiece and the hugging face trainers write to the file descriptors themselves
    # so redirecting sys.stdout is not enough
    def __enter__(self):

        sys.stdout.flush()
        sys.stderr.flush()
        self.saved = [os.dup(1), os.dup(2)]
        self.null = os.open(os.devnull, os.O_WRONLY)
        os.dup2(self.null, 1)
        os.dup2(self.null, 2)

    def __exit__(self, *exc):

        sys.stdout.flush()
        sys.stderr.flush()
        os.dup2(self.saved[0], 1)
        os.dup2(self.saved[1], 2)
        for fd in self.saved + [self.null]:
            os.close(fd)


def draw_machine(edges, start, pos, ax, node_text=None, highlight=()):
    """ Draw an automaton with labelled edges, the start state in green and the highlighted edges in red """

    import networkx as nx

    # edges between the same two states share one arrow with their labels stacked
    labels = {}
    for src, dst, lab in edges:
        labels.setdefault((src, dst), []).append(lab)

    g = nx.DiGraph(list(labels))
    nx.draw_networkx_nodes(g, pos, ax=ax, node_size=1200, node_color="#dbe9f6", edgecolors="#2b5d8a", linewidths=1.5)
    nx.draw_networkx_nodes(g, pos, nodelist=[start], ax=ax, node_size=1200, node_color="#c6efce", edgecolors="#2e7d32", linewidths=2)
    nx.draw_networkx_labels(g, pos, ax=ax, font_size=11, font_weight="bold")

    loops = [e for e in labels if e[0] == e[1]]
    others = [e for e in labels if e[0] != e[1]]
    colour = lambda e: "#d62728" if e in highlight else "#555555"
    width = lambda e: 2.5 if e in highlight else 1.0
    style = "arc3,rad=0.18"

    nx.draw_networkx_edges(g, pos, edgelist=others, ax=ax, node_size=1200, arrowsize=15, connectionstyle=style,
                           edge_color=[colour(e) for e in others], width=[width(e) for e in others])
    nx.draw_networkx_edges(g, pos, edgelist=loops, ax=ax, node_size=1200, arrowsize=15,
                           edge_color=[colour(e) for e in loops], width=[width(e) for e in loops])
    nx.draw_networkx_edge_labels(g, pos, edge_labels={e: "\n".join(labels[e]) for e in others}, ax=ax, font_size=9,
                                 connectionstyle=style, bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none"))

    # networkx doesnt label self loops well so they are written above the state
    ys = [p[1] for p in pos.values()]
    dy = (max(ys) - min(ys) or 1) * 0.09
    for u, v in loops:
        x, y = pos[u]
        ax.text(x, y + 1.9 * dy, "\n".join(labels[(u, v)]), ha="center", va="bottom", fontsize=9)

    # extra text under each state eg what it writes at the end of the input
    for n, txt in (node_text or {}).items():
        x, y = pos[n]
        ax.text(x, y - 1.5 * dy, txt, ha="center", va="top", fontsize=9, color="#2e7d32")

    ax.axis("off")
    ax.margins(0.12)
