from DFA_class import BPE_DFA
from file_handling import read_file, write_output
from mergeAlg import merge_all
from transducer import convert_byte_tokens_to_token_ids, create_basic_tokenizer_from_byte_rules
from transducer import extract_merges_as_bytes, build_subsequential_transducer, run_transducer
import time
import tracemalloc
import sys
import os

# Add minbpe to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'minbpe'))
from minbpe import BasicTokenizer

# Main function that processes DFA files and applies BPE merges
def main():

    if len(sys.argv) < 2:
        print("Usage: python3 main.py <arg>", file=sys.stderr)
        print("arg 1: Process DFA files from inputs/", file=sys.stderr)
        print("arg 2: Tokenize with transducer", file=sys.stderr)
        print("arg 3 <0|1>: Compare transducer vs BasicTokenizer", file=sys.stderr)
        print("arg 4: Train BasicTokenizer", file=sys.stderr)
        sys.exit(1)

    arg = sys.argv[1]
    arg_2 = None
    arg_3 = None
    if len(sys.argv) >= 3:
        arg_2 = sys.argv[2]
    if len(sys.argv) >= 4:
        arg_3 = sys.argv[3]

    if (arg == "1"):
        """
        Take in an input .txt file containing (in this order):
        - alphabet (eg. (a, b , c))
        - list of states (eg (q0, q1, q2))
        - the initial DFA in the form of transitions (eg. (q1, a) -> q2)
        - start state (eg. (q0))
        - list of accepting states (eg. (q3, a4))
        - byte pair dictionary [a≀b, b≀b]
        """
        folder = "inputs_dfa"

        if not os.path.isdir(folder):
            print(f"Folder not found: {folder}", file=sys.stderr)
            sys.exit(1)

        for filename in os.listdir(folder):
            path = os.path.join(folder, filename)

            # only .txt files
            if not (os.path.isfile(path) and filename.lower().endswith(".txt")):
                continue

            try:
                dfa_tuples = read_file(path)
            except SystemExit:
                # sys.exit(1) called in malformed files, so continue, dont exit
                print(f"Skipping malformed file: {filename}", file=sys.stderr)
                continue
            except Exception as e:
                # unexpected errors eg. index out of range
                print(f"Error reading {filename}: {e}", file=sys.stderr)
                continue

            bpe_rules = dfa_tuples["bpe_rules"]

            dfa = BPE_DFA(
                alphabet = dfa_tuples["alphabet"],
                states = dfa_tuples["states"],
                transitions = dfa_tuples["transitions"],
                start_state = dfa_tuples["start_state"],
                accepting_states = dfa_tuples["accept_states"],
            )

            merge_all(dfa, bpe_rules)

            write_output(dfa, filename, bpe_rules)

    elif (arg == "2"):
        """
        Tokenizes Text from an input file based on merge rules from another file
        """
        # DFA that exactly matches minbpe BasicTokenizer initial state
        
        # Use bytes alphabet as specified in notes
        alphabet = [bytes([i]) for i in range(256)]
        # alphabet = [',', ' ', 'e', 's', 'r', '.', 't', 'h', 'i', 'n', 'd', 'a']
        states = ["q0"]
        start_state = "q0"
        accepting_states = ["q0"]

        bpe_rules = [(b'h', b'e'), (b't', b'h')]
        text = b"the"
        
        # Create transitions: q0 self-loops on all alphabet bytes
        transitions = {"q0": {}}
        for byte_val in alphabet:
            transitions["q0"][byte_val] = "q0"
        """
        for ch in alphabet:
            transitions["q0"][ch] = "q0"
        """

        try:
            dfa = BPE_DFA(
                alphabet=alphabet,
                states=states,
                transitions=transitions,
                start_state=start_state,
                accepting_states=accepting_states,
            )
        except:
            print(f"Could not build DFA", file = sys.stderr)
            sys.exit(1)

        
        if not bpe_rules:
            try:
                file_path = "merge_dictionery.txt"
                with open(file_path, "r") as f:
                    content = f.read().strip()
                    # converts the content stright into the correct type if it is correct format
                    import ast
                    bpe_rules = ast.literal_eval(content)
            except FileNotFoundError:
                print("No merge_dictionery.txt found and no merge rules", file=sys.stderr)
                sys.exit(1)
            except Exception as e:
                print(f"Error reading merge_dictionery.txt: {e}", file=sys.stderr)
                sys.exit(1)

        if not text:
            try:
                file_path = "text_to_tokenize.txt"
                with open(file_path, "rb") as f:
                    text = f.read().strip()
            except FileNotFoundError:
                print("No text_to_tokenize.txt found and no merge riles", file=sys.stderr)
                sys.exit(1)
            except Exception as e:
                print(f"Error reading merge_dictionery.txt: {e}, using default merge rules", file=sys.stderr)
                sys.exit(1)

        merge_all(dfa, bpe_rules)

        # Test transducer
        sst_transducer = build_subsequential_transducer(dfa)
        byte_tokens_from_transducer = run_transducer(sst_transducer, text)
        
        # Create a basic tokenizer with byte merges
        basic_tokenizer = create_basic_tokenizer_from_byte_rules(bpe_rules)
        
        tokens_as_ids = convert_byte_tokens_to_token_ids(byte_tokens_from_transducer, basic_tokenizer)
        
        print()
        print("Text to tokenize:")
        print(text)
        print()
        print("Tokens from subsequential transducer:")
        # Convert byte tokens to displayable format
        tokens_for_display = []
        for token in byte_tokens_from_transducer:
            if isinstance(token, bytes):
                try:
                    tokens_for_display.append(token.decode('utf-8'))
                except UnicodeDecodeError:
                    tokens_for_display.append(repr(token))
            else:
                tokens_for_display.append(str(token))
        print(tokens_for_display)
        print()
        print("Tokens as token ids:")
        print(tokens_as_ids)
        print()
        print("Transducer output:")
        transducer_output = b"".join(byte_tokens_from_transducer).decode('utf-8')
        print(transducer_output)
        print()
        print("Is the output correct: ", text.decode('utf-8') == transducer_output)



    elif (arg == '3'):

        """
        Compares my transducer and the BasicTokenizer
        """

        if arg_2 is None:
            print("Error: Argument 3 requires a second parameter (0, 1, or 2)", file=sys.stderr)
            print("  Usage: python3 main.py 3 <0|1|2> [test_case_number]", file=sys.stderr)
            print("    0: Train merges from text_for_training.txt", file=sys.stderr)
            print("    1: Use merges from merge_dictionery.txt", file=sys.stderr)
            print("    2: Use test case from inputs_transducer/ (requires test_case_number)", file=sys.stderr)
            sys.exit(1)

        #################           Set Up BasicTokenizer           #################

        #################              Load training text or merges                #################

        if arg_2 == '0': # If you want to train merges from a file and run on that
            try:
                file_path = "text_for_training.txt"
                with open(file_path, "r") as f:
                    training_text = f.read().strip()
            except FileNotFoundError:
                print("No text_for_training.txt found", file=sys.stderr)
                sys.exit(1)

            # BasicTokenizer tokenize time and memory 
            tracemalloc.start()
            start_time = time.perf_counter()

            basic_tokenizer = BasicTokenizer()
            vocab_size = 280
            basic_tokenizer.train(training_text, vocab_size, verbose = True)

            basic_time_build = time.perf_counter() - start_time
            _, peak_basic_build = tracemalloc.get_traced_memory()

            bpe_rules = extract_merges_as_bytes(basic_tokenizer)

        elif arg_2 == '1': # If you want to manually input a merge dictionery from an input file
            try:
                file_path = "merge_dictionery.txt"
                with open(file_path, "r") as f:
                    content = f.read().strip()
                    # converts the content stright into the correct type if it is correct format
                    import ast
                    string_rules = ast.literal_eval(content)
                    # Convert string rules to byte rules
                    bpe_rules = [(left.encode('utf-8'), right.encode('utf-8')) for left, right in string_rules]
            except FileNotFoundError:
                print("No merge_dictionery.txt found and no merge rules", file=sys.stderr)
                sys.exit(1)
            except Exception as e:
                print(f"Error reading merge_dictionery.txt: {e}", file=sys.stderr)
                sys.exit(1)

            # Create basic tokenizer with byte merges
            # BasicTokenizer tokenize time and memory 
            tracemalloc.start()
            start_time = time.perf_counter()

            basic_tokenizer = create_basic_tokenizer_from_byte_rules(bpe_rules)

            basic_time_build = time.perf_counter() - start_time
            _, peak_basic_build = tracemalloc.get_traced_memory()

        elif arg_2 == '2': # Use test case from inputs_transducer/
            if arg_3 is None:
                print("Error: Test case number required when using option 2", file=sys.stderr)
                print("  Usage: python3 main.py 3 2 <test_case_number>", file=sys.stderr)
                sys.exit(1)

            try:
                test_case_file = f"inputs_transducer/case{arg_3}.txt"
                with open(test_case_file, "r") as f:
                    content = f.read()

                # Parse the test case file
                # Expected format:
                # MERGES:
                # [('h', 'e'), ('t', 'h')]
                #
                # TEXT:
                # the the theater

                import ast
                lines = content.strip().split('\n')

                # Find MERGES section
                merge_start = None
                text_start = None
                for i, line in enumerate(lines):
                    if line.strip() == 'MERGES:':
                        merge_start = i + 1
                    elif line.strip() == 'TEXT:':
                        text_start = i + 1
                        break

                if merge_start is None or text_start is None:
                    print(f"Error: Malformed test case file {test_case_file}", file=sys.stderr)
                    sys.exit(1)

                # Extract merges
                merge_lines = []
                for i in range(merge_start, text_start - 1):
                    if lines[i].strip():
                        merge_lines.append(lines[i])

                merge_str = ''.join(merge_lines)
                string_rules = ast.literal_eval(merge_str)

                # Convert string rules to byte rules
                bpe_rules = [(left.encode('utf-8'), right.encode('utf-8')) for left, right in string_rules]

                # Extract text
                text_lines = []
                for i in range(text_start, len(lines)):
                    if lines[i].strip():
                        text_lines.append(lines[i])

                text_to_tokenize = '\n'.join(text_lines).encode('utf-8')

            except FileNotFoundError:
                print(f"Test case file not found: {test_case_file}", file=sys.stderr)
                sys.exit(1)
            except Exception as e:
                print(f"Error reading test case file: {e}", file=sys.stderr)
                import traceback
                traceback.print_exc()
                sys.exit(1)

            # Create basic tokenizer with byte merges
            tracemalloc.start()
            start_time = time.perf_counter()

            basic_tokenizer = create_basic_tokenizer_from_byte_rules(bpe_rules)

            basic_time_build = time.perf_counter() - start_time
            _, peak_basic_build = tracemalloc.get_traced_memory()

        else:
            print(f"Error: Invalid option '{arg_2}'", file=sys.stderr)
            sys.exit(1)



        #################            Load text to tokenize                #################

        # Only load text_to_tokenize.txt if not already loaded from test case
        if 'text_to_tokenize' not in locals():
            try:
                file_path = "text_to_tokenize.txt"
                with open(file_path, "rb") as f:
                    text_to_tokenize = f.read().strip()
            except FileNotFoundError:
                print("No text_to_tokenize.txt found", file=sys.stderr)
                sys.exit(1)


        #################           Set up merged DFA and build transducer            #################

        
        # Create alphabet from bytes 0-255 as specified in notes
        alphabet = [bytes([i]) for i in range(256)]
        states = ["q0"]
        start_state = "q0"
        accepting_states = ["q0"]
        
        # Create transitions for all bytes in alphabet
        transitions = {"q0": {}}
        for byte_val in alphabet:
            transitions["q0"][byte_val] = "q0"

        try:
            dfa = BPE_DFA(
                alphabet=alphabet,
                states=states,
                transitions=transitions,
                start_state=start_state,
                accepting_states=accepting_states,
            )
        except:
            print(f"Could not build DFA", file = sys.stderr)
            sys.exit(1)

        try:
            # SST build time and memory

            tracemalloc.start()
            start_time = time.perf_counter()

            merge_all(dfa, bpe_rules)
            try:
                sst_transducer = build_subsequential_transducer(dfa)
            except:
                print("Could not build transducer", file=sys.stderr)
                sys.exit(1)

            transducer_time_build = time.perf_counter() - start_time
            _, peak_transducer_build = tracemalloc.get_traced_memory()
            tracemalloc.stop()
            
        except:
            print("Could not merge rules in DFA", file=sys.stderr)
            sys.exit(1)

        #################              Compare Results                #################
        
        
        try:
            # SST tokenize time and memory
            tracemalloc.start()
            start_time = time.perf_counter()
            
            # Use SST transducer on bytes
            byte_tokens_from_transducer = run_transducer(sst_transducer, text_to_tokenize)
            
            transducer_time_tokenize = time.perf_counter() - start_time
            _, peak_transducer_tokenize = tracemalloc.get_traced_memory()
            tracemalloc.stop()
            tokens_as_ids = convert_byte_tokens_to_token_ids(byte_tokens_from_transducer, basic_tokenizer)
            # Convert byte tokens back to string for display
            transducer_result = b"".join(byte_tokens_from_transducer).decode('utf-8')
            
        except Exception as e:
            print(f"SST transducer failed: {e}")
            import traceback
            traceback.print_exc()
            byte_tokens_from_transducer = [] # Fallback empty tokens
            tokens_as_ids = [0] # Fallback token ID
            transducer_result = "[BYTE_SST_TRANSDUCER_FAILED]"
            transducer_time_tokenize = 0.001 # division by zero
            peak_transducer_tokenize = 1024 # defaukt 1KB
        
        # BasicTokenizer tokenize time and memory      
        tracemalloc.start()
        start_time = time.perf_counter()
        
        text_string = text_to_tokenize.decode('utf-8')
        tokens_basic = basic_tokenizer.encode(text_string)
        
        basic_time_tokenize = time.perf_counter() - start_time
        _, peak_basic_tokenize = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        
        print("\n" + "="*50)
        print("COMPARISON RESULTS")
        print("="*50)
        print(f"Text to tokenize:\n{text_to_tokenize}")
        print()
        
        # Performance comparison
        print("=" * 50)
        print("PERFORMANCE METRICS:")
        print("-" * 50)

        # Build time
        print("Build Time")
        print(f"SST Transducer build time:  {transducer_time_build*1000:.5f} ms")
        print(f"BasicTokenizer build time:  {basic_time_build*1000:.5f} ms")
        
        if transducer_time_build > 0:
            speed_ratio = basic_time_build / transducer_time_build
            if basic_time_build < transducer_time_build:
                print(f"Speed build difference:     {speed_ratio:.5f}x faster (Basic vs SST)")
            else:
                print(f"Speed build difference:     {speed_ratio:.5f}x slower (Basic vs SST)")
        else:
            print("Speed build difference:     Cannot calculate (SST time was 0)")
        
        print("-"*50)

        # Tokenize time
        print("Tokenize Time")
        print(f"SST Transducer tokenize time:  {transducer_time_tokenize*1000:.5f} ms")
        print(f"BasicTokenizer tokenize time:  {basic_time_tokenize*1000:.5f} ms")

        if transducer_time_tokenize > 0:
            speed_ratio = basic_time_tokenize / transducer_time_tokenize
            if basic_time_tokenize < transducer_time_tokenize:
                print(f"Speed tokenize difference:     {speed_ratio:.5f}x faster (Basic vs SST)")
            else:
                print(f"Speed tokenize difference:     {speed_ratio:.5f}x slower (Basic vs SST)")
        else:
            print("Speed tokenize difference:     Cannot calculate (SST time was 0)")
        
        print("-"*50)

        # Build Memory
        print("Build Memory")
        print(f"SST Transducer build memory:  {peak_transducer_build/1024:.1f} KB")
        print(f"BasicTokenizer build memory:  {peak_basic_build/1024:.1f} KB")
        
        if peak_basic_build > 0:
            memory_ratio = peak_transducer_build / peak_basic_build
            if peak_transducer_build > peak_basic_build:
                print(f"Memory build difference:      {memory_ratio:.2f}x more (SST vs Basic)")
            else:
                print(f"Memory build difference:      {memory_ratio:.2f}x less (SST vs Basic)")
        else:
            print("Memory build difference:      Cannot calculate (memory was 0)")
        
        print("-"*50)

        # Tokenize Memory
        print("Tokenize Memory")
        print(f"SST Transducer tokenize memory:  {peak_transducer_tokenize/1024:.1f} KB")
        print(f"BasicTokenizer tokenize memory:  {peak_basic_tokenize/1024:.1f} KB")
        
        if peak_basic_tokenize > 0:
            memory_ratio = peak_transducer_tokenize / peak_basic_tokenize
            if peak_transducer_tokenize > peak_basic_tokenize:
                print(f"Memory tokenize difference:      {memory_ratio:.2f}x more (SST vs Basic)")
            else:
                print(f"Memory tokenize difference:      {memory_ratio:.2f}x less (SST vs Basic)")
        else:
            print("Memory tokenize difference:      Cannot calculate (memory was 0)")
        print("=" * 50)
        
        print()
        
        print("=" * 50)
        print("TOKENIZATION RESULTS:")
        print("-" * 50)
        print()
        # Convert byte tokens to string for display
        tokens_for_display = []
        for token in byte_tokens_from_transducer:
            if isinstance(token, bytes):
                try:
                    tokens_for_display.append(token.decode('utf-8'))
                except UnicodeDecodeError:
                    tokens_for_display.append(repr(token))
            else:
                tokens_for_display.append(str(token))
        print("SST_transducer tokens as characters:", tokens_for_display)
        print()
        print("SST-transducer tokens as token ids:", tokens_as_ids)
        print()
        print("BasicTokenizer tokens:", tokens_basic)
        print()
        print("SST_transducer result:", transducer_result)
        print()
        print("BasicTokenizer result:", basic_tokenizer.decode(tokens_basic))
        print()
        print("="*20)
        print("Token sequences match:", tokens_as_ids == tokens_basic)
        print("Decoded text matches:", transducer_result == basic_tokenizer.decode(tokens_basic))
        print("="*20)

    elif (arg == '4'):
        """
        Run BasicTokenizer with verbose=True to show merge process
        """
        
        #################              Load text for training                #################
        
        try:
            file_path = "text_for_training.txt"
            with open(file_path, "r") as f:
                text = f.read().strip()
        except FileNotFoundError:
            print("No text_for_training.txt found", file=sys.stderr)
            sys.exit(1)

        #################           Train BasicTokenizer with verbose=True             #################
        
        basic_tokenizer = BasicTokenizer()
        vocab_size = 280  # small for testing purposes
        
        print("Training BasicTokenizer with verbose=True...")
        print("=" * 60)
        basic_tokenizer.train(text, vocab_size, verbose=True)
        
        print("\n" + "=" * 60)
        print("TRAINING COMPLETE")
        print("=" * 60)
        print(f"Final vocabulary size: {len(basic_tokenizer.vocab)}")
        print(f"Number of merges: {len(basic_tokenizer.merges)}")
        
        # Show first few merges
        print("\nFirst 10 merges:")
        print("-" * 30)
        for i, ((left_id, right_id), _) in enumerate(list(basic_tokenizer.merges.items())[:10]):
            left_token = basic_tokenizer.vocab[left_id] if left_id in basic_tokenizer.vocab else f"[{left_id}]"
            right_token = basic_tokenizer.vocab[right_id] if right_id in basic_tokenizer.vocab else f"[{right_id}]"
            merged_token = basic_tokenizer.vocab[256 + i] if (256 + i) in basic_tokenizer.vocab else f"[{256 + i}]"
            print(f"Merge {i+1}: {left_token} + {right_token} -> {merged_token}")

    
if __name__ == "__main__":
    main()