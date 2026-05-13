# Bridge module: allows Streamlit app to import the RAG generator
import sys
import os
import importlib

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

_spec = importlib.util.spec_from_file_location(
    "rag_generator",
    os.path.join(os.path.dirname(__file__), "4_rag_generator.py"),
)
_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)

# Re-export
generate_justification = _mod.generate_justification
