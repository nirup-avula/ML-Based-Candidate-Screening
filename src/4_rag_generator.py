"""
Phase 4: RAG Generation
========================
Uses LangChain to generate a justification summary for the top candidates.
Falls back to a template-based generator if no LLM API key is configured.
"""

import os
from typing import Optional

import pandas as pd


def _build_candidate_context(top_candidates: pd.DataFrame) -> str:
    """Build a structured context string from top candidates data."""
    context_parts = []
    for _, row in top_candidates.iterrows():
        part = (
            f"- **{row['Name']}** (Rank #{row['Rank']})\n"
            f"  - Final Match Score: {row['Final_Match_Score']}%\n"
            f"  - SVM Boundary Score: {row['SVM_Score']}%\n"
            f"  - Cosine Similarity: {row['Cosine_Similarity']}%\n"
            f"  - Cluster ID: {row['Cluster_ID']}\n"
            f"  - Seniority: {row['Seniority']}\n"
            f"  - Degree: {row['Degree']}\n"
            f"  - Experience: {row['Years_Experience']} years\n"
            f"  - Resume Excerpt: {row['Resume_Text']}\n"
        )
        context_parts.append(part)
    return "\n".join(context_parts)


def _template_based_justification(jd_text: str, top_candidates: pd.DataFrame) -> str:
    """
    Generate a structured justification using template logic.
    This is the fallback when no LLM API key is available.
    """
    if top_candidates.empty:
        return "No candidates were evaluated."

    top = top_candidates.iloc[0]
    n_candidates = len(top_candidates)

    # Paragraph 1: Overall assessment
    para1_parts = [
        f"After evaluating the submitted resumes against the provided job description, "
        f"our ML pipeline has identified {n_candidates} top candidate{'s' if n_candidates > 1 else ''}. "
    ]

    if n_candidates >= 1:
        para1_parts.append(
            f"The highest-ranked candidate is **{top['Name']}** with an ensemble match score "
            f"of **{top['Final_Match_Score']}%**. "
        )
        para1_parts.append(
            f"This candidate demonstrates strong semantic alignment with the job description "
            f"(cosine similarity: {top['Cosine_Similarity']}%) and was classified as "
            f"**{top['Seniority']}**-level with {top['Years_Experience']} years of experience "
            f"and a {top['Degree']} degree. "
        )
        if top['SVM_Score'] >= 50:
            para1_parts.append(
                f"The SVM boundary classifier confirmed this candidate as suitable "
                f"with a confidence of {top['SVM_Score']}%. "
            )
        else:
            para1_parts.append(
                f"While the SVM boundary score ({top['SVM_Score']}%) suggests some uncertainty, "
                f"the ensemble model's comprehensive evaluation yielded a strong overall score. "
            )

    # Paragraph 2: Comparative analysis
    para2_parts = []
    if n_candidates >= 2:
        second = top_candidates.iloc[1]
        para2_parts.append(
            f"The second-ranked candidate, **{second['Name']}**, achieved a match score of "
            f"**{second['Final_Match_Score']}%** with cosine similarity of {second['Cosine_Similarity']}%. "
        )
    if n_candidates >= 3:
        third = top_candidates.iloc[2]
        para2_parts.append(
            f"**{third['Name']}** rounds out the top three with a score of "
            f"**{third['Final_Match_Score']}%**. "
        )

    para2_parts.append(
        f"All candidates were clustered using K-Means (cluster IDs: "
        f"{', '.join(str(c) for c in top_candidates['Cluster_ID'].values)}) "
        f"and evaluated through a multi-stage pipeline combining semantic embeddings, "
        f"decision tree seniority classification, SVM boundary detection, and XGBoost "
        f"ensemble scoring to produce robust, interpretable rankings."
    )

    return "".join(para1_parts) + "\n\n" + "".join(para2_parts)


def _llm_based_justification(jd_text: str, top_candidates: pd.DataFrame, api_key: str) -> str:
    """Generate justification using LangChain + OpenAI."""
    try:
        from langchain_core.prompts import ChatPromptTemplate
        from langchain_community.chat_models import ChatOpenAI

        candidate_context = _build_candidate_context(top_candidates)

        prompt = ChatPromptTemplate.from_template(
            """You are an expert HR analyst. Based on the job description and candidate evaluation data below,
write exactly 2 paragraphs justifying why these are the best candidates for the role.

Paragraph 1: Focus on the top candidate — their semantic match (cosine similarity), feature match
(seniority, experience, degree), and why the ML ensemble rated them highest.

Paragraph 2: Compare all top candidates, mention their K-Means clusters, SVM boundary scores,
and explain the multi-stage ML pipeline's confidence in the rankings.

## Job Description:
{jd_text}

## Top Candidates:
{candidates}

Write the justification now (exactly 2 paragraphs, no headers):"""
        )

        llm = ChatOpenAI(
            model="gpt-3.5-turbo",
            temperature=0.7,
            openai_api_key=api_key,
        )

        chain = prompt | llm
        result = chain.invoke({
            "jd_text": jd_text,
            "candidates": candidate_context,
        })

        return result.content

    except Exception as e:
        print(f"   ⚠️ LLM generation failed: {e}")
        print(f"   Falling back to template-based justification...")
        return _template_based_justification(jd_text, top_candidates)


def generate_justification(jd_text: str, top_candidates_data: pd.DataFrame) -> str:
    """
    Generate a 2-paragraph justification for the top candidates.

    Uses LangChain + OpenAI if OPENAI_API_KEY is set, otherwise falls back
    to an intelligent template-based generator.

    Args:
        jd_text: The job description text.
        top_candidates_data: DataFrame of top candidates (from inference engine).

    Returns:
        A 2-paragraph justification string.
    """
    # Take top 3 candidates
    top_3 = top_candidates_data.head(3)

    api_key = os.environ.get("OPENAI_API_KEY", "")

    if api_key and api_key.strip():
        print("   🤖 Using LLM-based generation (OpenAI)...")
        return _llm_based_justification(jd_text, top_3, api_key)
    else:
        print("   📝 Using template-based generation (no API key set)...")
        return _template_based_justification(jd_text, top_3)


if __name__ == "__main__":
    # Quick test with dummy data
    test_data = pd.DataFrame([
        {
            "Rank": 1, "Name": "Alice Chen", "Final_Match_Score": 92.5,
            "SVM_Score": 88.3, "Cosine_Similarity": 78.2, "Cluster_ID": 2,
            "Seniority": "Senior", "Degree": "Master", "Years_Experience": 7,
            "Resume_Text": "Alice Chen is a senior ML engineer with 7 years experience..."
        },
        {
            "Rank": 2, "Name": "Bob Kumar", "Final_Match_Score": 85.1,
            "SVM_Score": 72.1, "Cosine_Similarity": 71.5, "Cluster_ID": 2,
            "Seniority": "Mid", "Degree": "Bachelor", "Years_Experience": 4,
            "Resume_Text": "Bob Kumar is a software developer with 4 years experience..."
        },
        {
            "Rank": 3, "Name": "Carol White", "Final_Match_Score": 78.9,
            "SVM_Score": 65.4, "Cosine_Similarity": 68.0, "Cluster_ID": 1,
            "Seniority": "Mid", "Degree": "Master", "Years_Experience": 5,
            "Resume_Text": "Carol White is a data scientist with 5 years experience..."
        },
    ])

    print("=" * 60)
    print("  Phase 4 — RAG Generator Test")
    print("=" * 60)
    jd = "We need a Machine Learning Engineer with Python, TensorFlow, and 3+ years experience."
    result = generate_justification(jd, test_data)
    print(f"\n{result}")
