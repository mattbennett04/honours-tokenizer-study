# Makefile for BPE DFA project

# Python interpreter
PYTHON = python3

# Source files
SOURCES = main.py file_handling.py DFA_class.py mergeAlg.py transducer.py

# Directories
INPUT_DFA_DIR = inputs_dfa
INPUT_TRANSDUCER_DIR = inputs_transducer
OUTPUT_DIR = outputs

.PHONY: all run clean check test help

# Default target
all: check

# Run question 1 and 2 with the main program
merges: clean
	$(PYTHON) main.py 1

# Run the transducer with the main program
tokens:
	$(PYTHON) main.py 2

# Run the comparison between transducer and BasicTokenizer with training text
comparison1:
	$(PYTHON) main.py 3 0	

# Run the comparison between transducer and BasicTokenizer manually entered dictionery
comparison2:
	$(PYTHON) main.py 3 1

# Run the comparison with specific transducer test case (e.g., make comparison3_1)
comparison3_%:
	$(PYTHON) main.py 3 2 $*

# Run minbpe to get merges
basic:
	$(PYTHON) main.py 4


# Check syntax of all Python files
check:
	@echo "Checking syntax..."
	@for file in $(SOURCES); do \
		echo "Checking $$file..."; \
		$(PYTHON) -m py_compile $$file; \
	done
	@echo "All files pass syntax check."

# Clean generated files and directories
clean:
	@echo "Cleaning up..."
	rm -rf __pycache__/
	rm -rf $(OUTPUT_DIR)/
	@echo "Clean complete."
