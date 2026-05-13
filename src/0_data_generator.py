"""
Phase 0: Synthetic Data Generation
===================================
Generates 5 distinct Job Descriptions and 1,000 synthetic candidate profiles
with programmatic ground-truth suitability labels.
"""

import json
import os
import random

import pandas as pd
from faker import Faker

fake = Faker()
Faker.seed(42)
random.seed(42)

# ---------------------------------------------------------------------------
# Project paths
# ---------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
os.makedirs(DATA_DIR, exist_ok=True)

# ---------------------------------------------------------------------------
# 1. Define 5 distinct Job Descriptions
# ---------------------------------------------------------------------------
JOB_DESCRIPTIONS = [
    {
        "jd_id": "JD_001",
        "title": "Data Engineer",
        "description": (
            "We are looking for a Data Engineer to design, build, and maintain "
            "scalable data pipelines. The ideal candidate has strong SQL skills, "
            "experience with cloud platforms, and proficiency in Python."
        ),
        "required_skills": ["Python", "SQL", "Apache Spark", "AWS", "ETL", "Airflow", "Data Modeling"],
        "min_experience_years": 2,
    },
    {
        "jd_id": "JD_002",
        "title": "Frontend Developer",
        "description": (
            "Seeking a talented Frontend Developer to create responsive, "
            "accessible web applications. Must be proficient in modern "
            "JavaScript frameworks and have a keen eye for UI/UX design."
        ),
        "required_skills": ["JavaScript", "React", "CSS", "HTML", "TypeScript", "Figma", "REST API"],
        "min_experience_years": 1,
    },
    {
        "jd_id": "JD_003",
        "title": "Machine Learning Engineer",
        "description": (
            "Join our AI team as an ML Engineer. You will develop and deploy "
            "machine learning models at scale, work with large datasets, and "
            "collaborate with research scientists."
        ),
        "required_skills": ["Python", "TensorFlow", "PyTorch", "Scikit-Learn", "MLOps", "Docker", "Statistics"],
        "min_experience_years": 3,
    },
    {
        "jd_id": "JD_004",
        "title": "DevOps Engineer",
        "description": (
            "We need a DevOps Engineer to automate infrastructure, manage CI/CD "
            "pipelines, and ensure high availability of production systems."
        ),
        "required_skills": ["Docker", "Kubernetes", "Terraform", "AWS", "CI/CD", "Linux", "Monitoring"],
        "min_experience_years": 2,
    },
    {
        "jd_id": "JD_005",
        "title": "Product Manager",
        "description": (
            "Looking for an experienced Product Manager to drive product strategy, "
            "work cross-functionally with engineering and design teams, and "
            "deliver user-centric products."
        ),
        "required_skills": ["Product Strategy", "Agile", "User Research", "Data Analysis", "Roadmapping", "Stakeholder Management"],
        "min_experience_years": 3,
    },
]

# ---------------------------------------------------------------------------
# 2. Skill & Degree pools for candidate generation
# ---------------------------------------------------------------------------
ALL_SKILLS_POOL = [
    "Python", "SQL", "Apache Spark", "AWS", "ETL", "Airflow", "Data Modeling",
    "JavaScript", "React", "CSS", "HTML", "TypeScript", "Figma", "REST API",
    "TensorFlow", "PyTorch", "Scikit-Learn", "MLOps", "Docker", "Statistics",
    "Kubernetes", "Terraform", "CI/CD", "Linux", "Monitoring",
    "Product Strategy", "Agile", "User Research", "Data Analysis", "Roadmapping",
    "Stakeholder Management", "Java", "Go", "Rust", "C++", "R",
    "Tableau", "Power BI", "Excel", "Communication", "Leadership",
    "Node.js", "GraphQL", "MongoDB", "PostgreSQL", "Redis",
]

DEGREES = ["High School", "Bachelor", "Master", "PhD"]
DEGREE_WEIGHTS = [0.10, 0.50, 0.30, 0.10]  # realistic distribution


def _generate_resume_text(name: str, degree: str, years_exp: int, skills: list[str]) -> str:
    """Generate a multi-sentence synthetic resume paragraph."""
    skill_str = ", ".join(skills)
    company = fake.company()
    city = fake.city()
    lines = [
        f"{name} is a professional with a {degree} degree and {years_exp} years of experience.",
        f"Currently based in {city}, previously worked at {company}.",
        f"Core competencies include {skill_str}.",
        f"{fake.sentence()} {fake.sentence()}",
        f"Passionate about leveraging technology to solve complex problems.",
    ]
    return " ".join(lines)


def _compute_suitability(candidate_skills: list[str], jd: dict, years_exp: int) -> int:
    """
    Ground-truth label: Is_Suitable = 1 if:
      - Skill overlap ratio >= 0.50  (at least half the required skills match)
      - Years of experience >= JD minimum
    """
    required = set(s.lower() for s in jd["required_skills"])
    possessed = set(s.lower() for s in candidate_skills)
    overlap = len(required & possessed) / len(required) if required else 0
    meets_experience = years_exp >= jd["min_experience_years"]
    return 1 if (overlap >= 0.50 and meets_experience) else 0


def generate_data(n_candidates: int = 1000) -> tuple[pd.DataFrame, list[dict]]:
    """Generate synthetic resumes + JDs and return (DataFrame, JD list)."""
    rows = []
    for i in range(n_candidates):
        # Assign a target JD
        jd = random.choice(JOB_DESCRIPTIONS)

        # Generate candidate attributes
        degree = random.choices(DEGREES, weights=DEGREE_WEIGHTS, k=1)[0]
        years_exp = random.randint(0, 15)

        # Skill generation: mix of relevant + random skills
        n_relevant = random.randint(1, len(jd["required_skills"]))
        relevant_skills = random.sample(jd["required_skills"], n_relevant)
        n_random = random.randint(0, 4)
        random_skills = random.sample(
            [s for s in ALL_SKILLS_POOL if s not in relevant_skills],
            min(n_random, len(ALL_SKILLS_POOL) - len(relevant_skills)),
        )
        skills = list(set(relevant_skills + random_skills))

        name = fake.name()
        resume_text = _generate_resume_text(name, degree, years_exp, skills)
        is_suitable = _compute_suitability(skills, jd, years_exp)

        rows.append({
            "Candidate_ID": f"C_{i+1:04d}",
            "Name": name,
            "Degree": degree,
            "Years_Experience": years_exp,
            "Skills": ", ".join(skills),
            "Raw_Resume_Text": resume_text,
            "Target_JD_ID": jd["jd_id"],
            "Is_Suitable": is_suitable,
        })

    df = pd.DataFrame(rows)
    return df, JOB_DESCRIPTIONS


def main():
    print("=" * 60)
    print("  Phase 0 — Synthetic Data Generation")
    print("=" * 60)

    df, jds = generate_data(n_candidates=1000)

    # Save JDs
    jd_path = os.path.join(DATA_DIR, "generated_jds.json")
    with open(jd_path, "w", encoding="utf-8") as f:
        json.dump(jds, f, indent=2)
    print(f"\n✅ Saved {len(jds)} Job Descriptions → {jd_path}")

    # Save resumes
    csv_path = os.path.join(DATA_DIR, "generated_resumes.csv")
    df.to_csv(csv_path, index=False)
    print(f"✅ Saved {len(df)} candidate profiles → {csv_path}")

    # Quick stats
    print(f"\n📊 Label distribution:")
    print(df["Is_Suitable"].value_counts().to_string())
    print(f"\n📊 Degree distribution:")
    print(df["Degree"].value_counts().to_string())
    print(f"\n📊 Target JD distribution:")
    print(df["Target_JD_ID"].value_counts().to_string())


if __name__ == "__main__":
    main()
