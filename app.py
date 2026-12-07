import streamlit as st
import pandas as pd
import json
import re
import time
from google import genai

# ---------------- PAGE CONFIGURATION ----------------

st.set_page_config(
    page_title="Resume Shortlist Assistance",
    page_icon="📄",
    layout="wide"
)

st.title("📄 Resume Shortlist Assistance")
st.caption("AI-Powered Candidate Screening and Shortlisting System")

# ---------------- GEMINI CONFIGURATION ----------------

MODEL_NAME = "gemini-3.5-flash-lite"

def get_gemini_client():
    api_key = st.secrets["GEMINI_API_KEY"]
    return genai.Client(api_key=api_key)

# ---------------- LOAD DATASET ----------------

# ---------------- CSV UPLOAD AND VALIDATION ----------------

REQUIRED_COLUMNS = [
    "candidate_id",
    "degree",
    "experience_years",
    "skills",
    "projects",
    "certifications"
]

FORBIDDEN_COLUMNS = [
    "name",
    "gender",
    "age",
    "photo",
    "image"
]

st.subheader("Upload Candidate Dataset")

uploaded_file = st.file_uploader(
    "Upload candidate CSV file",
    type=["csv"]
)

try:

    if uploaded_file is not None:

        candidates = pd.read_csv(uploaded_file)

    else:

        candidates = pd.read_csv(
            "data/candidates.csv"
        )

    # Check empty dataset
    if candidates.empty:
        st.error("Uploaded CSV is empty.")
        st.stop()

    # Normalize column names
    candidates.columns = [
        str(col).strip().lower()
        for col in candidates.columns
    ]

    # Check forbidden columns
    forbidden_found = [
        col for col in candidates.columns
        if col in FORBIDDEN_COLUMNS
    ]

    if forbidden_found:
        st.error(
            f"CSV contains prohibited columns: {forbidden_found}"
        )
        st.stop()

    # Check required columns
    missing_columns = [
        col for col in REQUIRED_COLUMNS
        if col not in candidates.columns
    ]

    if missing_columns:
        st.error(
            f"Missing required columns: {missing_columns}"
        )
        st.stop()

    # Check duplicate candidate IDs
    if candidates["candidate_id"].isna().any():
        st.error("Candidate IDs cannot be empty.")
        st.stop()

    if candidates["candidate_id"].duplicated().any():
        st.error("Duplicate candidate IDs found.")
        st.stop()

    # Check experience values
    candidates["experience_years"] = pd.to_numeric(
        candidates["experience_years"],
        errors="coerce"
    )

    if (
        candidates["experience_years"].isna().any()
        or (candidates["experience_years"] < 0).any()
    ):
        st.error("Invalid experience values found.")
        st.stop()

    # Check minimum records
    if len(candidates) < 40:
        st.error(
            "Dataset must contain at least 40 candidates."
        )
        st.stop()

    # Replace missing descriptive values
    description_columns = [
        "degree",
        "skills",
        "projects",
        "certifications"
    ]

    candidates[description_columns] = (
        candidates[description_columns].fillna("Not Provided")
    )

    st.success("Candidate dataset validated successfully!")

    st.write("Total candidates:", len(candidates))

    st.subheader("Candidate Dataset Preview")

    st.dataframe(
        candidates,
        width="stretch"
    )

except FileNotFoundError:
    st.error("Default candidates.csv file not found.")

except pd.errors.EmptyDataError:
    st.error("The uploaded CSV file is empty.")

except pd.errors.ParserError:
    st.error("Invalid CSV format. Please upload a valid CSV.")

except Exception as e:
    st.error(f"Dataset loading error: {e}")

    st.stop()
# ---------------- SIDEBAR ----------------

st.sidebar.title("Navigation")

page = st.sidebar.radio(
    "Select Page",
    ["Dashboard", "Candidate Dataset", "AI Shortlisting", "About"]
)

# ---------------- DASHBOARD ----------------

if page == "Dashboard":

    st.subheader("Dashboard Overview")

    col1, col2, col3 = st.columns(3)

    col1.metric("Total Candidates", len(candidates))
    col2.metric("Dataset Columns", len(candidates.columns))
    col3.metric(
        "Unique Candidates",
        candidates["candidate_id"].nunique()
    )

    st.divider()

    st.subheader("Candidate Database")

    st.dataframe(candidates.head(5), width="stretch")

    st.info("Navigate to AI Shortlisting to analyze candidates.")

# ---------------- CANDIDATE DATASET ----------------

elif page == "Candidate Dataset":

    st.subheader("Complete Candidate Database")

    st.dataframe(candidates, width="stretch")

    st.write("Total Records:", len(candidates))

# ---------------- AI SHORTLISTING ----------------

elif page == "AI Shortlisting":

    st.subheader("AI-Based Candidate Shortlisting")

    job_description = st.text_area(
        "Enter Job Description",
        placeholder="Enter job role, required skills, qualifications and experience...",
        height=200
    )

    threshold = st.slider(
        "Minimum Match Score for Shortlisting",
        min_value=0,
        max_value=100,
        value=70
    )

    if st.button("Analyze Candidates with Gemini AI", type="primary"):

        if not job_description.strip():
            st.warning("Please enter a job description.")

        else:
            try:
                client = get_gemini_client()

                candidate_records = candidates.to_dict(
                    orient="records"
                )

                prompt = f"""
You are an AI-assisted recruitment screening system.

Analyze the following candidates against the job description.

JOB DESCRIPTION:
{job_description}

CANDIDATE DATA:
{json.dumps(candidate_records, ensure_ascii=False)}

Evaluate every candidate using:
1. Technical skill match
2. Educational qualification relevance
3. Experience relevance
4. Project relevance
5. Certification relevance

Instructions:
- Evaluate only job-related qualifications.
- Do not use personal or protected characteristics.
- Do not invent missing candidate information.
- Missing information must not be treated as proof of lack of ability.
- Give each candidate a match score from 0 to 100.
- Explain the score briefly.
- Identify matched and missing skills.
- Provide a recommendation.

Return ONLY valid JSON in this format:

{{
  "results": [
    {{
      "candidate_id": "CAND001",
      "match_score": 85,
      "matched_skills": ["Python", "SQL"],
      "missing_skills": ["Java"],
      "reason": "Relevant skills and project experience.",
      "recommendation": "Shortlist"
    }}
  ]
}}

Include every candidate exactly once.
"""
             with st.spinner(
                    "Gemini is analyzing all candidates..."
                ):
                    for attempt in range(3):
                        try:
                            response = client.models.generate_content(
                                model=MODEL_NAME,
                                contents=prompt
                            )
                            break

                        except Exception as e:
                            if attempt == 2:
                                raise e

                            st.warning(
                                f"Gemini is busy. Retrying... ({attempt + 1}/3)"
                            )
                            time.sleep(5)

                result_text = response.text.strip()

                # Extract JSON response
                result_text = re.sub(
                    r"^```(?:json)?\s*|\s*```$",
                    "",
                    result_text,
                    flags=re.IGNORECASE
                )

                result_data = json.loads(result_text)

                results = pd.DataFrame(
                    result_data["results"]
                )

                # Validate candidate IDs
                if set(results["candidate_id"]) != set(
                    candidates["candidate_id"]
                ):
                    st.error(
                        "Gemini returned missing, duplicate or invalid candidate IDs."
                    )
                    st.stop()

                if results["candidate_id"].duplicated().any():
                    st.error("Duplicate candidate results detected.")
                    st.stop()

                results["match_score"] = pd.to_numeric(
                    results["match_score"],
                    errors="coerce"
                )

                if (
                    results["match_score"].isna().any()
                    or not results["match_score"].between(0, 100).all()
                ):
                    st.error("Invalid match scores returned by Gemini.")
                    st.stop()

                results = results.sort_values(
                    by="match_score",
                    ascending=False
                ).reset_index(drop=True)

                results["rank"] = range(1, len(results) + 1)

                # Shortlist based on threshold
                results["status"] = results["match_score"].apply(
                    lambda score:
                    "Shortlisted" if score >= threshold
                    else "Not Shortlisted"
                )

                st.session_state["analysis_results"] = results

                st.success("Candidate analysis completed!")

            except Exception as e:
                st.error(f"Gemini analysis failed: {e}")
      

    # Display results
    if "analysis_results" in st.session_state:

        results = st.session_state["analysis_results"]

        st.divider()
        st.subheader("Candidate Ranking Results")

        shortlisted = results[
            results["match_score"] >= threshold
        ]

        col1, col2, col3 = st.columns(3)

        col1.metric("Analyzed", len(results))
        col2.metric("Shortlisted", len(shortlisted))
        col3.metric("Minimum Score", f"{threshold}%")

        st.dataframe(
            results[
                [
                    "rank",
                    "candidate_id",
                    "match_score",
                    "status"
                ]
            ],
            width="stretch"
        )

        st.subheader("Candidate Evaluation Details")

        for _, row in results.iterrows():

            with st.expander(
                f"Rank {row['rank']} | {row['candidate_id']} | {row['match_score']}%"
            ):

                st.write("**Matched Skills:**", row["matched_skills"])
                st.write("**Missing Skills:**", row["missing_skills"])
                st.write("**Reason:**", row["reason"])
                st.write("**Recommendation:**", row["recommendation"])

        csv_data = results.to_csv(index=False).encode("utf-8")

        st.download_button(
            "Download Shortlisting Results",
            data=csv_data,
            file_name="candidate_shortlisting_results.csv",
            mime="text/csv"
        )

        st.warning(
            "AI scores are decision-support estimates, not hiring decisions. "
            "Recruiters must verify candidate information and review results."
        )

# ---------------- ABOUT ----------------

elif page == "About":

    st.subheader("About the Project")

    st.write("""
    Resume Shortlist Assistance is an AI-powered recruitment
    support system using Google Gemini.

    Features:
    - Candidate dataset management
    - Job description analysis
    - AI-based candidate matching
    - Candidate ranking
    - Shortlist recommendations
    - CSV result export
    """)

st.divider()

st.caption("Resume Shortlist Assistance | Powered by Google Gemini AI")