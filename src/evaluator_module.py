# Bridge module: allows Streamlit app to import the evaluator
import sys
import os
import importlib

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def evaluate():
    """Run Phase 2 evaluation and return metrics dict."""
    spec = importlib.util.spec_from_file_location(
        "evaluator",
        os.path.join(os.path.dirname(__file__), "2_evaluator.py"),
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.evaluate()
