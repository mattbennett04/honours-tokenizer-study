################################################################
###########          Question 2 from project         ###########
###########          (For reading Testcases)         ###########
################################################################

import sys
import os


def read_file(path, has_dictionery = True):
    """
    Take in an input .txt file containing (in this order):
    - alphabet (eg. (a, b , c))
    - list of states (eg (q0, q1, q2))
    - the initial DFA in the form of transitions (eg. (q1, a) -> q2)
    - start state (eg. (q0))
    - list of accepting states (eg. (q3, a4))
    - byte pair dictionary [a≀b, b≀b]
    """

    # Extract contents inside (...), split by comma
    def _extract_contents(line):

        if "(" not in line or ")" not in line:
            print(f"Expected a tuple line with (), got: {line}", file = sys.stderr)
            sys.exit(1)

        # inside of ()
        inner = line[line.index("(")+1 : line.rindex(")")]

        # split into parts
        parts = []
        for p in inner.split(","):
            if p.strip() != "":
                parts.append(p.strip())

        return parts

    # Returns true if line contains one state in () eg. (q0)
    def _contains_one_state(line):
        # If line contains : then it's a transition line
        if ":" in line:
            return False
        # Otherwise check if it's a tuple with one element
        if "(" not in line or ")" not in line:
            return False
        parts = _extract_contents(line)
        return len(parts) == 1

    # Parse transition line in format: q0: a->q1, b->q2
    def _parse_transition_line(line):
        if ":" not in line:
            print(f"Transition line must contain ':', got: {line}", file=sys.stderr)
            sys.exit(1)
        
        # Split state from transitions
        state_part, transitions_part = line.split(":", 1)
        src_state = state_part.strip()
        
        # Parse individual transitions
        transitions = {}
        for transition in transitions_part.split(","):
            transition = transition.strip()
            if "->" not in transition:
                print(f"Transition must contain '->', got: {transition}", file=sys.stderr)
                sys.exit(1)
            
            symbol, dest = transition.split("->", 1)
            transitions[symbol.strip()] = dest.strip()
        
        return src_state, transitions
    
    # Go through and return dictionary of merges
    def _bp_dictionary(line):
        # check line has []
        if "[" not in line or "]" not in line:
            print(f"BPE dictionary line must be in [ ... ], got: {line}", file = sys.stderr)

        # inside of []
        inner = line[line.index("[")+1 : line.rindex("]")]

        # if empty
        if inner.strip() == "":
            return []
        
        # extract rules
        raw_rules = []
        for r in inner.split(","):
            if r.strip() != "":
                raw_rules.append(r.strip())

        rules = []

        for rule in raw_rules:
            parts = []
            for part in rule.split("≀"):
                if part.strip() != "":
                    parts.append(part.strip())
            
            # Handle rules with 3+ parts by concatenating them into 2 parts
            if len(parts) == 3:
                rules.append((parts[0], parts[1] + parts[2]))
            elif len(parts) == 4:
                rules.append((parts[0] + parts[1], parts[2] + parts[3]))
            elif len(parts) > 4:
                mid = len(parts) // 2
                first_half = ''.join(parts[:mid])
                second_half = ''.join(parts[mid:])
                rules.append((first_half, second_half))
            else:
                rules.append(tuple(parts))
        return rules

    # read lines and skip whitespace
    with open(path, "r") as f:
        lines = [ln.strip() for ln in f if ln.strip() != ""]

    if len(lines) < 5:
        print("File too short; missing required sections.", file = sys.stderr)
        sys.exit(1)

    # where you are in file
    idx = 0

    # 1) alphabet
    alphabet = _extract_contents(lines[idx])
    idx += 1

    # 2) states
    states = _extract_contents(lines[idx])
    idx += 1

    # 3) transitions: keep reading transition lines until we hit start state
    transitions = {}
    while idx < len(lines) and not _contains_one_state(lines[idx]):
        src_state, state_transitions = _parse_transition_line(lines[idx])
        transitions[src_state] = state_transitions
        idx += 1

    if idx >= len(lines):
        print("Missing start state after transitions.", file = sys.stderr)
        sys.exit(1)

    # 4) start state
    start_parts = _extract_contents(lines[idx])
    idx += 1
    if len(start_parts) != 1:
        print(f"Start state must be a single item in parentheses, got: {start_parts}", file = sys.stderr)
        sys.exit(1)
    start_state = start_parts[0]

    if idx >= len(lines):
        print("Missing accepting states after start state", file = sys.stderr)
        sys.exit(1)

    # 5) accepting states
    accept_states = _extract_contents(lines[idx])
    idx += 1

    if idx >= len(lines):
        print("Missing byte pair dictionary after accepting states.", file = sys.stderr)
        sys.exit(1)

    # 6) byte pair dictionary, if passed through
    if has_dictionery:
        bpe_rules = _bp_dictionary(lines[idx])
        idx += 1
    else:
        bpe_rules = []

    return {
        "alphabet": alphabet,
        "states": states,
        "transitions": transitions,
        "start_state": start_state,
        "accept_states": accept_states,
        "bpe_rules": bpe_rules,
    }

def write_output(bpe_dfa, input_filename, bpe_rules=None):
    """
    Write BPE_DFA to output file with same name as input but .out extension
    in the output folder in root directory
    """
    # Create output directory if it doesn't exist
    output_dir = "outputs"
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    
    # Get base filename without extension
    base_name = os.path.splitext(os.path.basename(input_filename))[0]
    output_filename = os.path.join(output_dir, base_name + ".out")
    
    with open(output_filename, "w") as f:
        # alphabet
        f.write(f"({', '.join(bpe_dfa.alphabet)})\n")
        
        # states
        f.write(f"({', '.join(bpe_dfa.states)})\n")
        
        # transitions
        for src_state, state_transitions in bpe_dfa.transitions.items():
            transitions_str = ", ".join([f"{symbol}->{dest}" for symbol, dest in state_transitions.items()])
            f.write(f"{src_state}: {transitions_str}\n")
        
        # start state
        f.write(f"({bpe_dfa.start_state})\n")
        
        # accepting states
        f.write(f"({', '.join(bpe_dfa.accepting_states)})\n")
        
        # Write BPE rules
        if bpe_rules:
            rules_str = ", ".join([f"{rule[0]}≀{rule[1]}" for rule in bpe_rules])
            f.write(f"[{rules_str}]")
        else:
            f.write("[]")
    
    return output_filename
