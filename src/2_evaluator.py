"""
Phase 2: Evaluation
====================
Loads the test split of synthetic data and prints performance metrics:
- K-Means Silhouette Score
- SVM Accuracy, Precision, Recall, F1
- XGBoost Accuracy + Classification Report

Bias-Variance Trade-off Analysis:
    - Decision Tree (high variance, low bias): Prone to overfitting on
      noisy features. We mitigate this with max_depth=5.
    - SVM with RBF kernel (moderate variance, moderate bias): The RBF
      kernel can model non-linear boundaries but may overfit if C is too
      large. gamma='scale' provides a reasonable default.
    - XGBoost (balanced via boosting): Sequentially reduces bias by adding
      weak learners, while regularization (max_depth, learning_rate)
      controls variance. The ensemble of trees averages out individual
      tree variance.
"""

import json
import os
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
    silhouette_score,
)

warnings.filterwarnings("ignore")

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
MODEL_DIR = os.path.join(BASE_DIR, "models")


def evaluate():
    """Run full evaluation on test split."""
    print("=" * 60)
    print("  Phase 2 — Model Evaluation")
    print("=" * 60)

    # Load enriched data and split indices
    df = pd.read_csv(os.path.join(DATA_DIR, "enriched_resumes.csv"))
    split = joblib.load(os.path.join(MODEL_DIR, "train_test_split.joblib"))
    test_idx = split["test_index"]
    test_df = df.loc[test_idx]

    # Load models
    pca = joblib.load(os.path.join(MODEL_DIR, "pca_model.joblib"))
    kmeans = joblib.load(os.path.join(MODEL_DIR, "kmeans_model.joblib"))
    svm_model = joblib.load(os.path.join(MODEL_DIR, "svm_model.joblib"))
    xgb_model = joblib.load(os.path.join(MODEL_DIR, "xgboost_model.joblib"))
    all_embeddings = joblib.load(os.path.join(MODEL_DIR, "all_embeddings.joblib"))
    ensemble_feature_cols = joblib.load(os.path.join(MODEL_DIR, "ensemble_feature_cols.joblib"))

    # ------------------------------------------------------------------
    # 1. K-Means Silhouette Score
    # ------------------------------------------------------------------
    print("\n" + "-" * 40)
    print("📊 K-Means Clustering (Unit 4 — Unsupervised)")
    print("-" * 40)

    test_embeddings = all_embeddings[test_idx]
    test_reduced = pca.transform(test_embeddings)
    test_clusters = kmeans.predict(test_reduced)

    sil_score = silhouette_score(test_reduced, test_clusters)
    print(f"   Silhouette Score: {sil_score:.4f}")
    print(f"   (Range: -1 to 1. Higher = better-defined clusters)")
    print(f"   Cluster distribution: {np.bincount(test_clusters)}")

    # ------------------------------------------------------------------
    # 2. SVM Accuracy (Unit 3 — Boundary Match)
    # ------------------------------------------------------------------
    print("\n" + "-" * 40)
    print("📊 SVM Classifier (Unit 3 — Decision Boundary)")
    print("-" * 40)

    svm_feature_cols = ["Cosine_Similarity", "Cluster_ID", "Predicted_Seniority_Encoded"]
    X_svm_test = test_df[svm_feature_cols].values
    y_test = test_df["Is_Suitable"].values

    svm_preds = svm_model.predict(X_svm_test)
    svm_acc = accuracy_score(y_test, svm_preds)
    svm_prec = precision_score(y_test, svm_preds, zero_division=0)
    svm_rec = recall_score(y_test, svm_preds, zero_division=0)
    svm_f1 = f1_score(y_test, svm_preds, zero_division=0)

    print(f"   Accuracy:  {svm_acc:.4f}")
    print(f"   Precision: {svm_prec:.4f}")
    print(f"   Recall:    {svm_rec:.4f}")
    print(f"   F1 Score:  {svm_f1:.4f}")
    print(f"\n   Bias-Variance Note: SVM with RBF kernel balances bias and")
    print(f"   variance through the C parameter (regularisation strength)")
    print(f"   and gamma (kernel bandwidth). Our C=1.0, gamma='scale'")
    print(f"   configuration provides moderate model complexity.")

    # ------------------------------------------------------------------
    # 3. XGBoost / Ensemble (Unit 5)
    # ------------------------------------------------------------------
    print("\n" + "-" * 40)
    print("📊 XGBoost Ensemble (Unit 5 — Final Predictor)")
    print("-" * 40)

    X_ens_test = test_df[ensemble_feature_cols].values
    xgb_preds = xgb_model.predict(X_ens_test)
    xgb_acc = accuracy_score(y_test, xgb_preds)

    print(f"   Accuracy: {xgb_acc:.4f}")
    print(f"\n   Classification Report:")
    report = classification_report(y_test, xgb_preds, target_names=["Not Suitable", "Suitable"])
    for line in report.split("\n"):
        print(f"   {line}")

    print(f"\n   Bias-Variance Note: XGBoost uses gradient boosting to")
    print(f"   sequentially reduce bias (each tree corrects prior errors).")
    print(f"   Variance is controlled via max_depth=5 and learning_rate=0.1.")
    print(f"   The ensemble of 100 trees smooths individual tree variance,")
    print(f"   achieving a strong bias-variance trade-off.")

    print("\n" + "=" * 60)
    print("  ✅ Evaluation complete")
    print("=" * 60)

    return {
        "silhouette_score": sil_score,
        "svm_accuracy": svm_acc,
        "svm_precision": svm_prec,
        "svm_recall": svm_rec,
        "svm_f1": svm_f1,
        "xgb_accuracy": xgb_acc,
    }


if __name__ == "__main__":
    evaluate()
