# Bridge module: allows Streamlit app to import the data generator
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def run_data_generation():
    """Run Phase 0 data generation and return summary stats."""
    # Import inline to avoid circular deps
    from importlib import import_module
    import importlib

    # We need to import 0_data_generator but it has a leading digit
    spec = importlib.util.spec_from_file_location(
        "data_generator",
        os.path.join(os.path.dirname(__file__), "0_data_generator.py"),
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    df, jds = mod.generate_data(n_candidates=1000)

    # Save
    import json
    data_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data")
    os.makedirs(data_dir, exist_ok=True)

    jd_path = os.path.join(data_dir, "generated_jds.json")
    with open(jd_path, "w", encoding="utf-8") as f:
        json.dump(jds, f, indent=2)

    csv_path = os.path.join(data_dir, "generated_resumes.csv")
    df.to_csv(csv_path, index=False)

    return {"n_candidates": len(df), "n_jds": len(jds)}
