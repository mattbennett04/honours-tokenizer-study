class BPE_DFA:
    """
    BPE tokenization DFA.
    states, accepting_states, and alphabet are stored as sets for O(1) membership.
    """

    def __init__(self, alphabet, states, transitions, start_state, accepting_states):
        self.alphabet = set(alphabet)
        self.states = set(states)
        self.accepting_states = set(accepting_states)
        self.start_state = start_state
        self.transitions = transitions

    def add_state(self, state, accepting=False):
        self.states.add(state)
        if accepting:
            self.accepting_states.add(state)

    def new_state(self, accepting=False):
        """ Add a fresh state with the next free number and give it back """

        # numbers dont clash with the string names like q0 that the start states use
        self.next_id = getattr(self, "next_id", 0) + 1
        self.add_state(self.next_id, accepting)

        return self.next_id

    def add_transition(self, src, symbol, dest):
        if src not in self.transitions:
            self.transitions[src] = {}
        self.transitions[src][symbol] = dest
