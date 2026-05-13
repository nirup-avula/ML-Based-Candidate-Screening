"""
Phase 1: Training Pipeline — Unsupervised & Supervised Learning
================================================================
Trains all classical ML models on synthetic data and saves them to /models.

"""

import json
import os
import warnings

import joblib
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, OrdinalEncoder
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# Project paths
# ---------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
MODEL_DIR = os.path.join(BASE_DIR, "models")
os.makedirs(MODEL_DIR, exist_ok=True)


def _derive_seniority(years: int) -> str:
    """Map years of experience to seniority level."""
    if years < 3:
        return "Junior"
    elif years < 7:
        return "Mid"
    else:
        return "Senior"


def main():
    print("=" * 60)
    print("  Phase 1 — Training Pipeline")
    print("=" * 60)

    # -----------------------------------------------------------------------
    # Step A: Ingestion
    # -----------------------------------------------------------------------
    print("\n📥 Step A: Loading synthetic data...")
    csv_path = os.path.join(DATA_DIR, "generated_resumes.csv")
    jd_path = os.path.join(DATA_DIR, "generated_jds.json")

    df = pd.read_csv(csv_path)
    with open(jd_path, "r", encoding="utf-8") as f:
        jds = json.load(f)

    # Build JD lookup
    jd_lookup = {jd["jd_id"]: jd for jd in jds}

    print(f"   Loaded {len(df)} candidates, {len(jds)} job descriptions")

    # Train/test split (stratified on Is_Suitable)
    train_df, test_df = train_test_split(
        df, test_size=0.2, random_state=42, stratify=df["Is_Suitable"]
    )
    # Save split indices for the evaluator
    joblib.dump(
        {"train_index": train_df.index.tolist(), "test_index": test_df.index.tolist()},
        os.path.join(MODEL_DIR, "train_test_split.joblib"),
    )
    print(f"   Train: {len(train_df)}, Test: {len(test_df)}")

    # -----------------------------------------------------------------------
    # Step B: Unsupervised — Embeddings, PCA, K-Means
    # -----------------------------------------------------------------------
    print("\n🔮 Step B: Generating sentence embeddings (this may take a minute)...")
    embedder = SentenceTransformer("all-MiniLM-L6-v2")

    # Embed ALL resumes (we need them for full pipeline)
    all_texts = df["Raw_Resume_Text"].tolist()
    all_embeddings = embedder.encode(all_texts, show_progress_bar=True, batch_size=64)
    all_embeddings = np.array(all_embeddings)

    # Save full embeddings for reuse
    joblib.dump(all_embeddings, os.path.join(MODEL_DIR, "all_embeddings.joblib"))

    # Also embed JD texts
    jd_texts = [jd["description"] for jd in jds]
    jd_embeddings = embedder.encode(jd_texts, show_progress_bar=False)
    jd_embed_map = {jd["jd_id"]: emb for jd, emb in zip(jds, jd_embeddings)}
    joblib.dump(jd_embed_map, os.path.join(MODEL_DIR, "jd_embeddings.joblib"))

    # PCA (reduce 384-dim → 50-dim)
    print("   Training PCA (384 → 50 dimensions)...")
    pca = PCA(n_components=50, random_state=42)
    train_embeddings = all_embeddings[train_df.index]
    pca.fit(train_embeddings)
    all_reduced = pca.transform(all_embeddings)
    joblib.dump(pca, os.path.join(MODEL_DIR, "pca_model.joblib"))
    print(f"   PCA explained variance ratio (sum): {pca.explained_variance_ratio_.sum():.4f}")

    # K-Means (k=5 matching JD count)
    print("   Training K-Means (k=5)...")
    train_reduced = all_reduced[train_df.index]
    kmeans = KMeans(n_clusters=5, random_state=42, n_init=10)
    kmeans.fit(train_reduced)
    all_clusters = kmeans.predict(all_reduced)
    df["Cluster_ID"] = all_clusters
    joblib.dump(kmeans, os.path.join(MODEL_DIR, "kmeans_model.joblib"))
    print(f"   ✅ PCA + K-Means saved")

    # -----------------------------------------------------------------------
    # Step C: Initial Filter — Decision Tree for Seniority
    # -----------------------------------------------------------------------
    print("\n🌲 Step C: Training Decision Tree for Seniority classification...")

    # Derive seniority labels
    df["Seniority_Level"] = df["Years_Experience"].apply(_derive_seniority)

    # Encode Degree ordinally
    degree_order = [["High School", "Bachelor", "Master", "PhD"]]
    degree_encoder = OrdinalEncoder(categories=degree_order)
    df["Degree_Encoded"] = degree_encoder.fit_transform(df[["Degree"]])
    joblib.dump(degree_encoder, os.path.join(MODEL_DIR, "degree_encoder.joblib"))

    # Encode seniority for later use
    seniority_encoder = LabelEncoder()
    df["Seniority_Encoded"] = seniority_encoder.fit_transform(df["Seniority_Level"])
    joblib.dump(seniority_encoder, os.path.join(MODEL_DIR, "seniority_encoder.joblib"))

    # Train Decision Tree
    X_tree = train_df.index
    dt_features = df.loc[X_tree, ["Degree_Encoded", "Years_Experience"]].values
    dt_labels = df.loc[X_tree, "Seniority_Level"].values

    dt_model = DecisionTreeClassifier(max_depth=5, random_state=42)
    dt_model.fit(dt_features, dt_labels)
    joblib.dump(dt_model, os.path.join(MODEL_DIR, "decision_tree_model.joblib"))

    # Predict seniority for all rows
    all_dt_features = df[["Degree_Encoded", "Years_Experience"]].values
    df["Predicted_Seniority"] = dt_model.predict(all_dt_features)
    df["Predicted_Seniority_Encoded"] = seniority_encoder.transform(df["Predicted_Seniority"])

    dt_train_acc = dt_model.score(dt_features, dt_labels)
    print(f"   Decision Tree train accuracy: {dt_train_acc:.4f}")
    print(f"   ✅ Decision Tree saved")

    # -----------------------------------------------------------------------
    # Step D: Boundary Match — SVM on Cosine Similarity + Cluster + Seniority
    # -----------------------------------------------------------------------
    print("\n📐 Step D: Training SVM for suitability prediction...")

    # Compute cosine similarity between each resume and its target JD
    from sklearn.metrics.pairwise import cosine_similarity as cos_sim

    cosine_scores = []
    for idx, row in df.iterrows():
        resume_emb = all_embeddings[idx].reshape(1, -1)
        jd_id = row["Target_JD_ID"]
        jd_emb = jd_embed_map[jd_id].reshape(1, -1)
        score = cos_sim(resume_emb, jd_emb)[0][0]
        cosine_scores.append(score)
    df["Cosine_Similarity"] = cosine_scores

    # SVM features: Cosine_Similarity, Cluster_ID, Seniority_Encoded
    svm_feature_cols = ["Cosine_Similarity", "Cluster_ID", "Predicted_Seniority_Encoded"]
    X_svm_train = df.loc[train_df.index, svm_feature_cols].values
    y_svm_train = df.loc[train_df.index, "Is_Suitable"].values

    svm_model = SVC(kernel="rbf", probability=True, random_state=42, C=1.0, gamma="scale")
    svm_model.fit(X_svm_train, y_svm_train)
    joblib.dump(svm_model, os.path.join(MODEL_DIR, "svm_model.joblib"))

    # Predict SVM scores for all rows
    X_svm_all = df[svm_feature_cols].values
    df["SVM_Score"] = svm_model.predict_proba(X_svm_all)[:, 1]
    df["SVM_Prediction"] = svm_model.predict(X_svm_all)

    svm_train_acc = svm_model.score(X_svm_train, y_svm_train)
    print(f"   SVM train accuracy: {svm_train_acc:.4f}")
    print(f"   ✅ SVM saved")

    # -----------------------------------------------------------------------
    # Step E: Ensemble — XGBoost combining all signals
    # -----------------------------------------------------------------------
    print("\n🚀 Step E: Training XGBoost ensemble...")

    ensemble_feature_cols = [
        "Degree_Encoded",
        "Years_Experience",
        "Cosine_Similarity",
        "Cluster_ID",
        "Predicted_Seniority_Encoded",
        "SVM_Score",
    ]

    X_ens_train = df.loc[train_df.index, ensemble_feature_cols].values
    y_ens_train = df.loc[train_df.index, "Is_Suitable"].values

    xgb_model = XGBClassifier(
        n_estimators=100,
        max_depth=5,
        learning_rate=0.1,
        random_state=42,
        use_label_encoder=False,
        eval_metric="logloss",
    )
    xgb_model.fit(X_ens_train, y_ens_train)
    joblib.dump(xgb_model, os.path.join(MODEL_DIR, "xgboost_model.joblib"))

    # Save feature column names for inference
    joblib.dump(ensemble_feature_cols, os.path.join(MODEL_DIR, "ensemble_feature_cols.joblib"))

    xgb_train_acc = xgb_model.score(X_ens_train, y_ens_train)
    print(f"   XGBoost train accuracy: {xgb_train_acc:.4f}")
    print(f"   ✅ XGBoost saved")

    # -----------------------------------------------------------------------
    # Save enriched DataFrame for evaluator
    # -----------------------------------------------------------------------
    enriched_path = os.path.join(DATA_DIR, "enriched_resumes.csv")
    df.to_csv(enriched_path, index=False)
    print(f"\n💾 Enriched dataset saved → {enriched_path}")

    print("\n" + "=" * 60)
    print("  ✅ All models trained and saved to /models")
    print("=" * 60)
    print("\nSaved models:")
    for f in sorted(os.listdir(MODEL_DIR)):
        fpath = os.path.join(MODEL_DIR, f)
        size_mb = os.path.getsize(fpath) / (1024 * 1024)
        print(f"   📦 {f} ({size_mb:.2f} MB)")


if __name__ == "__main__":
    main()
