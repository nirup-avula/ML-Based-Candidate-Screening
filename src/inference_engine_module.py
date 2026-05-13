# Bridge module: allows Streamlit app to import the inference engine
import sys
import os
import importlib

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# Load the actual module
_spec = importlib.util.spec_from_file_location(
    "inference_engine",
    os.path.join(os.path.dirname(__file__), "3_inference_engine.py"),
)
_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)

# Re-export the key functions
evaluate_new_candidates = _mod.evaluate_new_candidates
clear_model_cache = _mod.clear_model_cache
