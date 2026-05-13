"""
Phase 5: Streamlit Visual Interface
=====================================
Clean, interactive web UI tying together all pipeline phases.
"""

import os
import sys

# Add project root to path so we can import src modules
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PROJECT_ROOT)

import streamlit as st
import pandas as pd

# ---------------------------------------------------------------------------
# Page configuration
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="ML-RAG Resume Screener",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Custom CSS for premium look
# ---------------------------------------------------------------------------
st.markdown("""
<style>
    /* Import Google Font */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

    /* Global font */
    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }

    /* Main header styling */
    .main-header {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 2rem;
        border-radius: 16px;
        margin-bottom: 2rem;
        color: white;
        text-align: center;
    }
    .main-header h1 {
        font-size: 2.2rem;
        font-weight: 700;
        margin-bottom: 0.5rem;
    }
    .main-header p {
        font-size: 1.05rem;
        opacity: 0.9;
        font-weight: 300;
    }

    /* Card styling */
    .metric-card {
        background: linear-gradient(135deg, #f5f7fa 0%, #c3cfe2 100%);
        padding: 1.2rem;
        border-radius: 12px;
        text-align: center;
        border: 1px solid rgba(0,0,0,0.08);
    }
    .metric-card h3 {
        font-size: 0.85rem;
        color: #666;
        margin-bottom: 0.3rem;
        font-weight: 500;
    }
    .metric-card .value {
        font-size: 1.8rem;
        font-weight: 700;
        color: #2d3748;
    }

    /* RAG summary box */
    .rag-summary {
        background: linear-gradient(135deg, #e0e7ff 0%, #c7d2fe 100%);
        border-left: 5px solid #667eea;
        padding: 1.5rem;
        border-radius: 0 12px 12px 0;
        margin: 1rem 0;
        font-size: 0.95rem;
        line-height: 1.7;
        color: #1e293b;
    }

    /* Score badge */
    .score-high {
        background: linear-gradient(135deg, #10b981, #059669);
        color: white;
        padding: 4px 12px;
        border-radius: 20px;
        font-weight: 600;
        font-size: 0.9rem;
    }
    .score-mid {
        background: linear-gradient(135deg, #f59e0b, #d97706);
        color: white;
        padding: 4px 12px;
        border-radius: 20px;
        font-weight: 600;
        font-size: 0.9rem;
    }
    .score-low {
        background: linear-gradient(135deg, #ef4444, #dc2626);
        color: white;
        padding: 4px 12px;
        border-radius: 20px;
        font-weight: 600;
        font-size: 0.9rem;
    }

    /* Status indicators */
    .status-ready {
        color: #10b981;
        font-weight: 600;
    }
    .status-missing {
        color: #ef4444;
        font-weight: 600;
    }

    /* Sidebar styling */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #1e1b4b 0%, #312e81 100%);
    }
    [data-testid="stSidebar"] .stMarkdown {
        color: #e0e7ff;
    }
    [data-testid="stSidebar"] h1, [data-testid="stSidebar"] h2, [data-testid="stSidebar"] h3 {
        color: #c7d2fe !important;
    }

    /* Leaderboard table */
    .leaderboard-row {
        background: white;
        border-radius: 10px;
        padding: 1rem;
        margin: 0.5rem 0;
        border: 1px solid #e2e8f0;
        box-shadow: 0 1px 3px rgba(0,0,0,0.05);
        transition: transform 0.2s, box-shadow 0.2s;
    }
    .leaderboard-row:hover {
        transform: translateY(-2px);
        box-shadow: 0 4px 12px rgba(0,0,0,0.1);
    }

    /* Hide streamlit branding */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}

    /* Button styling */
    .stButton > button {
        border-radius: 8px;
        font-weight: 600;
        transition: all 0.3s;
    }
</style>
""", unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------------
def check_data_exists():
    return (
        os.path.exists(os.path.join(PROJECT_ROOT, "data", "generated_resumes.csv"))
        and os.path.exists(os.path.join(PROJECT_ROOT, "data", "generated_jds.json"))
    )


def check_models_exist():
    model_dir = os.path.join(PROJECT_ROOT, "models")
    required = [
        "pca_model.joblib", "kmeans_model.joblib", "decision_tree_model.joblib",
        "svm_model.joblib", "xgboost_model.joblib", "degree_encoder.joblib",
        "seniority_encoder.joblib",
    ]
    return all(os.path.exists(os.path.join(model_dir, m)) for m in required)


def score_badge(score):
    if score >= 70:
        css_class = "score-high"
    elif score >= 40:
        css_class = "score-mid"
    else:
        css_class = "score-low"
    return f'<span class="{css_class}">{score}%</span>'


# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------
st.markdown("""
<div class="main-header">
    <h1>🎯 ML-RAG Resume Screener</h1>
    <p>Machine Learning-Augmented Retrieval-Augmented Generation Pipeline for Intelligent Resume Screening</p>
</div>
""", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Sidebar — Pipeline Controls
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("## ⚙️ Pipeline Controls")
    st.markdown("---")

    # Status checks
    data_exists = check_data_exists()
    models_exist = check_models_exist()

    st.markdown("### 📋 System Status")
    if data_exists:
        st.markdown("✅ **Synthetic Data**: Ready")
    else:
        st.markdown("❌ **Synthetic Data**: Not generated")

    if models_exist:
        st.markdown("✅ **ML Models**: Trained")
    else:
        st.markdown("❌ **ML Models**: Not trained")

    st.markdown("---")

    # Phase 0: Generate Data
    st.markdown("### 🔄 Phase 0: Data Generation")
    if st.button("🔄 Generate Synthetic Data", use_container_width=True, key="gen_data"):
        with st.spinner("Generating 1,000 synthetic candidates & 5 JDs..."):
            from src.data_generator_runner import run_data_generation
            result = run_data_generation()
            st.success(f"✅ Generated {result['n_candidates']} candidates & {result['n_jds']} JDs!")
            st.rerun()

    # Phase 1: Train Models
    st.markdown("### 🚀 Phase 1: Model Training")
    if st.button("🚀 Train All Models", use_container_width=True, key="train",
                 disabled=not data_exists):
        with st.spinner("Training pipeline: Embeddings → PCA → K-Means → DT → SVM → XGBoost..."):
            from src.train_runner import run_training
            run_training()
            # Clear inference engine cache
            try:
                from src import inference_engine_module
                inference_engine_module.clear_model_cache()
            except:
                pass
            st.success("✅ All models trained and saved!")
            st.rerun()

    if not data_exists:
        st.caption("⚠️ Generate data first to enable training.")

    # Phase 2: Evaluate
    st.markdown("### 📊 Phase 2: Evaluation")
    if st.button("📊 Evaluate Models", use_container_width=True, key="eval",
                 disabled=not models_exist):
        with st.spinner("Running evaluation on test split..."):
            from src import evaluator_module
            metrics = evaluator_module.evaluate()

        st.markdown("#### Results")
        st.metric("K-Means Silhouette", f"{metrics['silhouette_score']:.4f}")
        st.metric("SVM Accuracy", f"{metrics['svm_accuracy']:.4f}")
        st.metric("SVM F1 Score", f"{metrics['svm_f1']:.4f}")
        st.metric("XGBoost Accuracy", f"{metrics['xgb_accuracy']:.4f}")

    if not models_exist:
        st.caption("⚠️ Train models first to enable evaluation.")

    st.markdown("---")
    st.markdown(
        "<p style='text-align:center; font-size:0.75rem; opacity:0.6;'>"
        "ML-RAG Resume Screener v1.0<br>Built with Streamlit + Scikit-Learn + XGBoost</p>",
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Main Panel — Candidate Screening
# ---------------------------------------------------------------------------
st.markdown("## 🔍 Screen New Candidates")

col_jd, col_resumes = st.columns([1, 1])

with col_jd:
    st.markdown("### 📄 Target Job Description")
    jd_text = st.text_area(
        "Paste the job description here:",
        height=250,
        placeholder=(
            "Example: We are looking for a Senior Python Developer with experience in "
            "machine learning, TensorFlow, and cloud platforms. Must have 3+ years of "
            "experience and a Bachelor's degree or higher..."
        ),
        key="jd_input",
    )

with col_resumes:
    st.markdown("### 👤 Candidate Resumes")
    input_method = st.radio(
        "Input method:", ["Paste Text", "Upload PDFs"],
        horizontal=True, key="input_method",
    )

    if input_method == "Paste Text":
        resumes_text = st.text_area(
            "Paste resumes separated by '---':",
            height=250,
            placeholder=(
                "John Smith is a professional with a Master degree and 5 years of experience. "
                "Core competencies include Python, TensorFlow, Scikit-Learn...\n"
                "---\n"
                "Jane Doe is a professional with a Bachelor degree and 2 years of experience. "
                "Core competencies include JavaScript, React, CSS..."
            ),
            key="resume_input",
        )
    else:
        uploaded_files = st.file_uploader(
            "Upload PDF resumes:",
            type=["pdf"],
            accept_multiple_files=True,
            key="pdf_upload",
        )
        resumes_text = ""

# Screen button
st.markdown("---")
screen_col1, screen_col2, screen_col3 = st.columns([1, 2, 1])
with screen_col2:
    screen_button = st.button(
        "🎯 Screen Candidates",
        use_container_width=True,
        type="primary",
        disabled=not models_exist,
        key="screen_btn",
    )

if not models_exist:
    st.info("👈 Please generate data and train models using the sidebar controls first.")

# ---------------------------------------------------------------------------
# Processing & Results
# ---------------------------------------------------------------------------
if screen_button and models_exist:
    # Parse resumes
    resume_list = []

    if input_method == "Paste Text" and resumes_text.strip():
        # Split by separator
        raw_resumes = resumes_text.split("---")
        resume_list = [r.strip() for r in raw_resumes if r.strip()]
    elif input_method == "Upload PDFs" and uploaded_files:
        try:
            from PyPDF2 import PdfReader
            for pdf_file in uploaded_files:
                reader = PdfReader(pdf_file)
                text = ""
                for page in reader.pages:
                    text += page.extract_text() or ""
                if text.strip():
                    resume_list.append(text.strip())
        except ImportError:
            st.error("PyPDF2 is required for PDF upload. Install with: pip install PyPDF2")

    if not jd_text.strip():
        st.warning("⚠️ Please enter a Job Description.")
    elif not resume_list:
        st.warning("⚠️ Please provide at least one resume.")
    else:
        with st.spinner(f"🔄 Processing {len(resume_list)} candidate(s) through the ML pipeline..."):
            # Run inference engine
            from src.inference_engine_module import evaluate_new_candidates, clear_model_cache
            results_df = evaluate_new_candidates(jd_text, resume_list)

            # Run RAG generator
            from src.rag_generator_module import generate_justification
            justification = generate_justification(jd_text, results_df)

        # ---------------------------------------------------------------
        # Display Results
        # ---------------------------------------------------------------
        st.markdown("---")
        st.markdown("## 📊 Screening Results")

        # RAG Summary at the top
        st.markdown("### 🤖 AI-Generated Justification")
        st.markdown(f'<div class="rag-summary">{justification}</div>', unsafe_allow_html=True)

        # Summary metrics
        st.markdown("### 📈 Overview")
        m1, m2, m3, m4 = st.columns(4)
        with m1:
            st.markdown(
                f'<div class="metric-card"><h3>Candidates</h3>'
                f'<div class="value">{len(results_df)}</div></div>',
                unsafe_allow_html=True,
            )
        with m2:
            avg_score = results_df["Final_Match_Score"].mean()
            st.markdown(
                f'<div class="metric-card"><h3>Avg Match Score</h3>'
                f'<div class="value">{avg_score:.1f}%</div></div>',
                unsafe_allow_html=True,
            )
        with m3:
            top_score = results_df["Final_Match_Score"].max()
            st.markdown(
                f'<div class="metric-card"><h3>Top Score</h3>'
                f'<div class="value">{top_score:.1f}%</div></div>',
                unsafe_allow_html=True,
            )
        with m4:
            n_clusters = results_df["Cluster_ID"].nunique()
            st.markdown(
                f'<div class="metric-card"><h3>Clusters</h3>'
                f'<div class="value">{n_clusters}</div></div>',
                unsafe_allow_html=True,
            )

        # Leaderboard
        st.markdown("### 🏆 Candidate Leaderboard")
        for _, row in results_df.iterrows():
            with st.container():
                c1, c2, c3, c4, c5, c6 = st.columns([0.5, 2, 1.5, 1, 1, 1])
                with c1:
                    rank = int(row["Rank"])
                    medal = "🥇" if rank == 1 else "🥈" if rank == 2 else "🥉" if rank == 3 else f"#{rank}"
                    st.markdown(f"### {medal}")
                with c2:
                    st.markdown(f"**{row['Name']}**")
                    st.caption(f"{row['Degree']} • {row['Years_Experience']}y exp • {row['Seniority']}")
                with c3:
                    score = row["Final_Match_Score"]
                    st.markdown(f"**Match Score**")
                    st.progress(score / 100)
                    st.caption(f"{score}%")
                with c4:
                    st.metric("SVM Score", f"{row['SVM_Score']}%")
                with c5:
                    st.metric("Cosine Sim", f"{row['Cosine_Similarity']}%")
                with c6:
                    st.metric("Cluster", f"#{row['Cluster_ID']}")
                st.markdown("---")

        # Detailed table
        with st.expander("📋 View Full Data Table"):
            display_cols = [
                "Rank", "Name", "Final_Match_Score", "SVM_Score",
                "Cosine_Similarity", "Cluster_ID", "Seniority", "Degree",
                "Years_Experience",
            ]
            st.dataframe(
                results_df[display_cols],
                use_container_width=True,
                hide_index=True,
            )
