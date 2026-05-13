# Bridge module: allows Streamlit app to import the training pipeline
import sys
import os
import importlib

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def run_training():
    """Run Phase 1 training pipeline."""
    spec = importlib.util.spec_from_file_location(
        "train_pipeline",
        os.path.join(os.path.dirname(__file__), "1_train_pipeline.py"),
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.main()
