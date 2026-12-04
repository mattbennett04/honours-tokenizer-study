# This file makes the local tokenizers/ a proper Python package so it takes
# precedence over HuggingFace's tokenizers in sys.path.  It then re-exports
# everything from the HuggingFace Rust extension so that submodules like
# wordpiece.py and word_level.py can still do `from tokenizers import Tokenizer`.

import glob
import importlib.util
import os
import sys

_THIS = os.path.dirname(os.path.abspath(__file__))

# Locate HuggingFace's tokenizers directory in site-packages.
_hf_dir = None
for _e in sys.path:
    _candidate = os.path.normpath(os.path.join(_e or os.getcwd(), "tokenizers"))
    if _candidate != _THIS and os.path.isfile(os.path.join(_candidate, "__init__.py")):
        _hf_dir = _candidate
        break

if _hf_dir:
    # Extend the package search path so Python finds HF's subpackages
    # (models/, trainers/, pre_tokenizers/, etc.) automatically.
    __path__.append(_hf_dir)

    # Load the Rust extension (tokenizers.abi3.so) and re-export its public API
    # into our namespace so `from tokenizers import Tokenizer, trainers, ...` works.
    _so = next(
        iter(
            glob.glob(os.path.join(_hf_dir, "tokenizers*.so"))
            + glob.glob(os.path.join(_hf_dir, "tokenizers*.pyd"))
        ),
        None,
    )
    if _so:
        _spec = importlib.util.spec_from_file_location("tokenizers.tokenizers", _so)
        _ext = importlib.util.module_from_spec(_spec)
        sys.modules["tokenizers.tokenizers"] = _ext
        _spec.loader.exec_module(_ext)
        globals().update({k: v for k, v in vars(_ext).items() if not k.startswith("_")})
