def _find_triple_transitions(dfa, u, v):
    """
    Find all (s1, s2, s3) where delta(s1, u) = s2 and delta(s2, v) = s3.
    Uses .get() to avoid redundant membership checks.
    """
    triples = []
    transitions = dfa.transitions
    for s1 in dfa.states:
        s1_trans = transitions.get(s1)
        if s1_trans is None:
            continue
        s2 = s1_trans.get(u)
        if s2 is None:
            continue
        s2_trans = transitions.get(s2)
        if s2_trans is None:
            continue
        s3 = s2_trans.get(v)
        if s3 is not None:
            triples.append((s1, s2, s3))
    return triples


def _single_merge(dfa, rule):
    u, v = rule
    uv = u + v

    triples = _find_triple_transitions(dfa, u, v)

    if not triples:
        dfa.alphabet.add(uv)
        return

    s2_states = {s2 for _, s2, _ in triples}

    # 4-6: add uv edges
    for s1, s2, s3 in triples:
        dfa.add_transition(s1, uv, s3)

    # 7: add uv to alphabet
    dfa.alphabet.add(uv)

    # 8-11: create fresh copies of each s2 state
    # states are numbered so the names dont keep growing with every merge
    fresh = {}
    for s2 in s2_states:

        fresh[s2] = dfa.new_state(accepting=(s2 in dfa.accepting_states))

    # 12-18: copy all transitions from s2 to fresh, excluding v (and uv when u == v)
    except_set = {v, uv} if u == v else {v}
    for s2, fname in fresh.items():
        for symbol, dest in dfa.transitions[s2].items():
            if symbol not in except_set:
                dfa.add_transition(fname, symbol, dest)

    # 19-21: retarget u-edges into s2_states
    # this goes over every state q in Q like the paper says, the fresh states as well
    # since a fresh copy can also have a u edge into s2_states
    for q in dfa.states:

        row = dfa.transitions.get(q)
        if row is None:
            continue

        target = row.get(u)
        if target in fresh:
            row[u] = fresh[target]


def merge_all(dfa, bpe_rules):
    for rule in bpe_rules:
        _single_merge(dfa, rule)


def remove_unreachable(dfa):
    """ Drop the states that cant be reached from the start state """

    # the merges leave some states behind that nothing points to anymore
    seen = {dfa.start_state}
    stack = [dfa.start_state]
    while stack:

        q = stack.pop()
        for dest in dfa.transitions.get(q, {}).values():

            if dest not in seen:
                seen.add(dest)
                stack.append(dest)

    dfa.states = seen
    dfa.accepting_states &= seen
    dfa.transitions = {q: row for q, row in dfa.transitions.items() if q in seen}
