"""
Phase 3: Inference Engine
==========================
Production logic — loads saved models and evaluates new candidates.
This module does NOT train any models.
"""

import os
import re
import warnings

import joblib
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

warnings.filterwarnings("ignore")

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_DIR = os.path.join(BASE_DIR, "models")

# Cache for loaded models (singleton pattern)
_model_cache = {}


def _load_models():
    """Load all saved models from /models directory (cached)."""
    if _model_cache:
        return _model_cache

    print("   Loading models from disk...")
    _model_cache["pca"] = joblib.load(os.path.join(MODEL_DIR, "pca_model.joblib"))
    _model_cache["kmeans"] = joblib.load(os.path.join(MODEL_DIR, "kmeans_model.joblib"))
    _model_cache["decision_tree"] = joblib.load(os.path.join(MODEL_DIR, "decision_tree_model.joblib"))
    _model_cache["svm"] = joblib.load(os.path.join(MODEL_DIR, "svm_model.joblib"))
    _model_cache["xgboost"] = joblib.load(os.path.join(MODEL_DIR, "xgboost_model.joblib"))
    _model_cache["degree_encoder"] = joblib.load(os.path.join(MODEL_DIR, "degree_encoder.joblib"))
    _model_cache["seniority_encoder"] = joblib.load(os.path.join(MODEL_DIR, "seniority_encoder.joblib"))
    _model_cache["embedder"] = SentenceTransformer("all-MiniLM-L6-v2")
    print("   ✅ All models loaded")
    return _model_cache


def _extract_degree(text: str) -> str:
    """Extract degree from resume text using regex heuristics."""
    text_lower = text.lower()
    if "phd" in text_lower or "ph.d" in text_lower or "doctorate" in text_lower:
        return "PhD"
    elif "master" in text_lower or "m.s." in text_lower or "m.sc" in text_lower or "mba" in text_lower:
        return "Master"
    elif "bachelor" in text_lower or "b.s." in text_lower or "b.sc" in text_lower or "b.tech" in text_lower:
        return "Bachelor"
    else:
        return "High School"


def _extract_years_experience(text: str) -> int:
    """Extract years of experience from resume text using regex."""
    patterns = [
        r'(\d+)\s*(?:\+\s*)?years?\s*(?:of\s*)?experience',
        r'experience\s*(?:of\s*)?(\d+)\s*years?',
        r'(\d+)\s*years?\s*(?:of\s*)?(?:professional|work)',
    ]
    for pattern in patterns:
        match = re.search(pattern, text, re.IGNORECASE)
        if match:
            return min(int(match.group(1)), 30)  # cap at 30

    # Fallback: look for "X years" anywhere
    match = re.search(r'(\d+)\s*years', text, re.IGNORECASE)
    if match:
        return min(int(match.group(1)), 30)

    return 2  # default fallback


def _extract_name(text: str, idx: int) -> str:
    """Extract candidate name from first sentence or use default."""
    # Try to get first word sequence that looks like a name
    match = re.match(r'^([A-Z][a-z]+(?:\s+[A-Z][a-z]+)+)', text)
    if match:
        return match.group(1)
    return f"Candidate {idx + 1}"


def evaluate_new_candidates(jd_text: str, list_of_resume_texts: list[str]) -> pd.DataFrame:
    """
    Evaluate new candidates against a job description.

    Args:
        jd_text: The job description text.
        list_of_resume_texts: List of resume text strings.

    Returns:
        DataFrame with candidates ranked by Final_Match_Score (0-100%).
    """
    models = _load_models()

    embedder = models["embedder"]
    pca = models["pca"]
    kmeans = models["kmeans"]
    dt = models["decision_tree"]
    svm = models["svm"]
    xgb = models["xgboost"]
    degree_enc = models["degree_encoder"]
    seniority_enc = models["seniority_encoder"]

    # Embed JD
    jd_embedding = embedder.encode([jd_text])

    results = []
    for idx, resume_text in enumerate(list_of_resume_texts):
        # 1. Embed resume
        resume_embedding = embedder.encode([resume_text])

        # 2. PCA transform
        resume_reduced = pca.transform(resume_embedding)

        # 3. K-Means cluster prediction
        cluster_id = int(kmeans.predict(resume_reduced)[0])

        # 4. Extract features from text
        degree = _extract_degree(resume_text)
        years_exp = _extract_years_experience(resume_text)
        name = _extract_name(resume_text, idx)

        # 5. Encode degree
        degree_encoded = degree_enc.transform([[degree]])[0][0]

        # 6. Decision Tree → seniority
        dt_features = np.array([[degree_encoded, years_exp]])
        seniority = dt.predict(dt_features)[0]
        seniority_encoded = seniority_enc.transform([seniority])[0]

        # 7. Cosine similarity
        cos_sim = cosine_similarity(resume_embedding, jd_embedding)[0][0]

        # 8. SVM prediction
        svm_features = np.array([[cos_sim, cluster_id, seniority_encoded]])
        svm_score = svm.predict_proba(svm_features)[0][1]  # probability of suitable

        # 9. XGBoost ensemble → final score
        ens_features = np.array([[
            degree_encoded,
            years_exp,
            cos_sim,
            cluster_id,
            seniority_encoded,
            svm_score,
        ]])
        final_proba = xgb.predict_proba(ens_features)[0][1]
        final_score = round(final_proba * 100, 2)

        results.append({
            "Rank": 0,  # will be filled after sorting
            "Name": name,
            "Final_Match_Score": final_score,
            "SVM_Score": round(svm_score * 100, 2),
            "Cosine_Similarity": round(cos_sim * 100, 2),
            "Cluster_ID": cluster_id,
            "Seniority": seniority,
            "Degree": degree,
            "Years_Experience": years_exp,
            "Resume_Text": resume_text[:200] + "..." if len(resume_text) > 200 else resume_text,
        })

    # Sort by final score descending and assign ranks
    results_df = pd.DataFrame(results)
    results_df = results_df.sort_values("Final_Match_Score", ascending=False).reset_index(drop=True)
    results_df["Rank"] = range(1, len(results_df) + 1)

    # Reorder columns
    col_order = ["Rank", "Name", "Final_Match_Score", "SVM_Score", "Cosine_Similarity",
                 "Cluster_ID", "Seniority", "Degree", "Years_Experience", "Resume_Text"]
    results_df = results_df[col_order]

    return results_df


def clear_model_cache():
    """Clear the model cache (useful for reloading after retraining)."""
    _model_cache.clear()


if __name__ == "__main__":
    # Quick test
    test_jd = (
        "We are looking for a Python developer with experience in machine learning, "
        "TensorFlow, and data analysis. 3+ years experience required."
    )
    test_resumes = [
        "John Smith is a professional with a Master degree and 5 years of experience. "
        "Core competencies include Python, TensorFlow, Scikit-Learn, Data Analysis. "
        "Passionate about AI and machine learning applications.",

        "Jane Doe is a professional with a Bachelor degree and 1 years of experience. "
        "Core competencies include JavaScript, React, CSS, HTML. "
        "Enjoys building beautiful web interfaces.",

        "Alex Johnson is a professional with a PhD degree and 8 years of experience. "
        "Core competencies include Python, PyTorch, Statistics, MLOps, Docker. "
        "Published researcher in deep learning.",
    ]

    print("=" * 60)
    print("  Phase 3 — Inference Engine Test")
    print("=" * 60)
    results = evaluate_new_candidates(test_jd, test_resumes)
    print("\n📊 Ranked Candidates:")
    print(results[["Rank", "Name", "Final_Match_Score", "SVM_Score", "Cluster_ID", "Seniority"]].to_string(index=False))
