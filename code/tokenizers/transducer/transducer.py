"""
Subsequential Transducer

Builds the tokenizing transducer of Berglund, Martens and van der Merwe (Constructing a BPE
Tokenization DFA, section 6) from the merge-by-merge token DFA that mergeAlg.merge_all builds.

1. Observation 3: every token transition p --u--> q of the DFA becomes a run that reads the bytes
   of u one at a time, outputs nothing until the last byte and then outputs the token u. The runs
   that leave the same state share their first bytes here (a trie of the vocabulary), which gives
   the same string to tokenization relation and keeps it small.
2. That transducer is functional but not deterministic in its input. Theorem 4 shows a
   subsequential one exists because BPE has bounded variation, so it is made deterministic with
   subset construction where each state holds the outputs not written yet (the determinization of
   Beal and Carton for functional transducers). The output written on a transition is the longest
   common prefix of the pending outputs of every branch.
3. The full subsequential transducer is far too big to write out for a vocabulary of 8000, so its
   states are built the first time the input reaches them and kept after that. It is the same
   machine, only the parts the text never visits are never built.

Its output is exactly the BPE tokenization of the input, for a proper merge list.
"""


# trie of every token, so the runs of observation 3 can share their first bytes
class _Trie:

    def __init__(self, tokens):

        self.child = [{}]
        self.token = [None]
        for t in tokens:

            n = 0
            for b in t:

                c = self.child[n].get(b)
                if c is None:
                    c = len(self.child)
                    self.child.append({})
                    self.token.append(None)
                    self.child[n][b] = c
                n = c

            self.token[n] = t

        # Every token that sits below each node, used to see if a run can still finish
        self.below = [[] for _ in self.child]
        order = []
        stack = [0]
        while stack:

            n = stack.pop()
            order.append(n)
            stack.extend(self.child[n].values())

        for n in reversed(order):

            for c in self.child[n].values():

                if self.token[c] is not None:
                    self.below[n].append(self.token[c])
                self.below[n].extend(self.below[c])


class SubsequentialTransducer:
    """ The determinized tokenizing transducer, built one state at a time as the input needs it """

    def __init__(self, dfa):

        self.dfa_rows = dfa.transitions
        self.dfa_start = dfa.start_state
        self.trie = _Trie(sorted(dfa.alphabet, key=lambda t: (len(t), t)))
        self.alive_cache = {}

        # a state is a set of (dfa state, trie node, tokens still to output) branches
        start = frozenset([(self.dfa_start, 0, ())])
        self.ids = {start: 0}
        self.states = [start]
        self.rows = [{}]
        self.final = [self._final_output(start)]

    def _alive(self, p, node):

        # can some token below this trie node still be read from dfa state p
        key = (p, node)
        result = self.alive_cache.get(key)
        if result is None:
            row = self.dfa_rows[p]
            result = any(t in row for t in self.trie.below[node])
            self.alive_cache[key] = result

        return result

    def _final_output(self, branches):

        # at the end of the input only a branch that is between tokens can stop
        # and since the transducer is functional theres at most one output left
        outs = {pending for p, node, pending in branches if node == 0}
        assert len(outs) <= 1, "transducer is not functional"

        return next(iter(outs)) if outs else None

    def _build_transition(self, i, byte):
        """ Work out where state i goes on this byte and what it outputs """

        trie = self.trie
        new = set()
        for p, node, pending in self.states[i]:

            c = trie.child[node].get(byte)
            if c is None:
                continue

            # the byte finishes a token the dfa can read from p so output it and move on
            t = trie.token[c]
            if t is not None:
                q = self.dfa_rows[p].get(t)
                if q is not None:
                    new.add((q, 0, pending + (t,)))

            # or keep reading a longer token if one can still be finished from p
            if trie.child[c] and self._alive(p, c):
                new.add((p, c, pending))

        # Output the tokens every branch agrees on and keep the rest pending
        # if no branch can read the byte the input cant be tokenized from here
        if not new:
            raise ValueError(f"no tokenization reads byte {byte} from state {i}")

        outs = [pending for _, _, pending in new]
        shortest = min(len(o) for o in outs)
        common = 0
        while common < shortest and all(o[common] == outs[0][common] for o in outs):
            common += 1

        state = frozenset((p, node, pending[common:]) for p, node, pending in new)
        j = self.ids.get(state)
        if j is None:
            j = len(self.states)
            self.ids[state] = j
            self.states.append(state)
            self.rows.append({})
            self.final.append(self._final_output(state))

        edge = (j, outs[0][:common])
        self.rows[i][byte] = edge

        return edge

    def build_all(self, limit=None):
        """ Build every state and transition, as far as limit states """

        # the full subsequential transducer, only used to measure how big it gets
        i = 0
        while i < len(self.states):

            for b in range(256):

                if b not in self.rows[i]:
                    self._build_transition(i, b)

            i += 1
            if limit is not None and len(self.states) > limit:
                return False

        return True

    def num_states(self):

        return len(self.states)

    def num_transitions(self):

        return sum(len(row) for row in self.rows)


def build_subsequential_transducer(dfa):
    """ The tokenizing transducer for the merge by merge DFA """

    return SubsequentialTransducer(dfa)


def run_transducer(transducer, text_bytes):
    """ Tokenize the bytes of one pre tokenized chunk """

    rows = transducer.rows
    q = 0
    out = []
    for b in text_bytes:

        edge = rows[q].get(b)
        # build the transition the first time its needed
        if edge is None:
            edge = transducer._build_transition(q, b)

        q = edge[0]
        out.extend(edge[1])

    out.extend(transducer.final[q])

    return out


# ---------------------------------------------------------------------------
# Utility functions (kept for compatibility with main.py)
# ---------------------------------------------------------------------------

def extract_merges_as_bytes(basic_tokenizer):
    vocab = basic_tokenizer.vocab
    merges = basic_tokenizer.merges
    return [(vocab[l], vocab[r]) for (l, r) in merges]


def create_basic_tokenizer_from_byte_rules(byte_rules):
    import sys, os
    sys.path.append(os.path.join(os.path.dirname(__file__), "minbpe"))
    from minbpe import BasicTokenizer

    tok = BasicTokenizer()
    tok.vocab = {idx: bytes([idx]) for idx in range(256)}
    tok.merges = {}

    byte_to_id = {v: k for k, v in tok.vocab.items()}
    next_id = 256

    for left_bytes, right_bytes in byte_rules:
        left_id = byte_to_id.get(left_bytes)
        right_id = byte_to_id.get(right_bytes)

        if left_id is None:
            left_id = next_id
            tok.vocab[left_id] = left_bytes
            byte_to_id[left_bytes] = left_id
            next_id += 1

        if right_id is None:
            right_id = next_id
            tok.vocab[right_id] = right_bytes
            byte_to_id[right_bytes] = right_id
            next_id += 1

        merged = left_bytes + right_bytes
        tok.merges[(left_id, right_id)] = next_id
        tok.vocab[next_id] = merged
        byte_to_id[merged] = next_id
        next_id += 1

    return tok


def convert_byte_tokens_to_token_ids(byte_tokens, basic_tokenizer):
    byte_to_id = {v: k for k, v in basic_tokenizer.vocab.items()}
    result = []
    for token in byte_tokens:
        token_id = byte_to_id.get(token)
        if token_id is None:
            raise ValueError(f"Unknown byte token: {token!r}")
        result.append(token_id)
    return result
