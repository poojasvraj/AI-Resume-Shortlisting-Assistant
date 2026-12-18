import streamlit as st
import pandas as pd
import json
import os
import re
import time
from pathlib import Path
from google import genai

BASE_DIR = Path(__file__).parent
PROMPT_DIR = BASE_DIR / "prompts"
DATA_FILE = BASE_DIR / "data" / "candidates.csv"

# ---------------- PAGE CONFIGURATION ----------------

st.set_page_config(
    page_title="Resume Shortlist Assistance",
    page_icon="📄",
    layout="wide"
)

st.title("📄 Resume Shortlist Assistance")
st.caption("AI-Powered Candidate Screening and Shortlisting System")

# ---------------- GEMINI CONFIGURATION ----------------

MODEL_NAME = os.environ.get("GEMINI_MODEL", "gemini-3.5-flash-lite")


def load_prompt(filename):
    prompt_path = PROMPT_DIR / filename
    return prompt_path.read_text(encoding="utf-8")


def get_api_key():
    # Streamlit Cloud uses secrets.toml, a local run can just export GEMINI_API_KEY
    try:
        key = st.secrets.get("GEMINI_API_KEY")
    except Exception:
        key = None
    return key or os.environ.get("GEMINI_API_KEY")


def get_gemini_client():
    api_key = get_api_key()
    if not api_key:
        raise RuntimeError(
            "GEMINI_API_KEY not set. Add it to .streamlit/secrets.toml "
            "or export it as an environment variable."
        )
    return genai.Client(api_key=api_key)


# ---------------- DATASET VALIDATION ----------------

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
        candidates = pd.read_csv(DATA_FILE)

    if candidates.empty:
        st.error("CSV file is empty.")
        st.stop()

    candidates.columns = [
        str(col).strip().lower()
        for col in candidates.columns
    ]

    forbidden_found = [
        col for col in candidates.columns
        if col in FORBIDDEN_COLUMNS
    ]

    if forbidden_found:
        st.error(
            f"CSV contains prohibited columns: {forbidden_found}"
        )
        st.stop()

    missing_columns = [
        col for col in REQUIRED_COLUMNS
        if col not in candidates.columns
    ]

    if missing_columns:
        st.error(
            f"Missing required columns: {missing_columns}"
        )
        st.stop()

    candidates["candidate_id"] = (
        candidates["candidate_id"].astype(str).str.strip()
    )

    if (
        candidates["candidate_id"].isna().any()
        or candidates["candidate_id"].eq("").any()
    ):
        st.error("Candidate IDs cannot be empty.")
        st.stop()

    if candidates["candidate_id"].duplicated().any():
        st.error("Duplicate candidate IDs found.")
        st.stop()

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

    if len(candidates) < 40:
        st.error("Dataset must contain at least 40 candidates.")
        st.stop()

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

except FileNotFoundError:
    st.error("Default candidates.csv file not found.")
    st.stop()

except pd.errors.EmptyDataError:
    st.error("The CSV file is empty.")
    st.stop()

except pd.errors.ParserError:
    st.error("Invalid CSV format.")
    st.stop()

except Exception as e:
    st.error(f"Dataset loading error: {e}")
    st.stop()


# ---------------- SIDEBAR NAVIGATION ----------------

st.sidebar.title("Navigation")

page = st.sidebar.radio(
    "Select Page",
    [
        "AI Shortlisting",
        "Dashboard",
        "Candidate Dataset",
        "About"
    ]
)


# ---------------- DASHBOARD ----------------

if page == "Dashboard":

    st.subheader("Dashboard Overview")

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Total Candidates",
        len(candidates)
    )

    col2.metric(
        "Dataset Columns",
        len(candidates.columns)
    )

    col3.metric(
        "Unique Candidates",
        candidates["candidate_id"].nunique()
    )

    st.divider()

    st.subheader("Candidate Database")

    st.dataframe(
        candidates.head(5),
        width="stretch"
    )

    st.info(
        "Navigate to AI Shortlisting to analyze candidates."
    )


# ---------------- CANDIDATE DATASET ----------------

elif page == "Candidate Dataset":

    st.subheader("Complete Candidate Database")

    st.dataframe(
        candidates,
        width="stretch"
    )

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

    min_experience = st.number_input(
        "Minimum Required Experience (Years)",
        min_value=0,
        max_value=50,
        value=0
    )

    available_degrees = sorted(
        candidates["degree"].astype(str).unique().tolist()
    )

    selected_degrees = st.multiselect(
        "Select Eligible Degrees",
        options=available_degrees,
        default=available_degrees
    )

    if st.button(
        "Analyze Candidates with Gemini AI",
        type="primary"
    ):

        if not job_description.strip():
            st.warning("Please enter a job description.")

        elif not selected_degrees:
            st.warning("Please select at least one eligible degree.")

        else:

            try:
                # Pandas hard filtering before AI scoring
                filtered_candidates = candidates[
                    (candidates["experience_years"] >= min_experience)
                    & (candidates["degree"].astype(str).isin(selected_degrees))
                ].copy()

                if filtered_candidates.empty:
                    st.warning(
                        "No candidates meet the selected filters."
                    )
                    st.stop()

                client = get_gemini_client()

                candidate_records = filtered_candidates[
                    REQUIRED_COLUMNS
                ].to_dict(orient="records")

                prompt = f"""
You are an AI-assisted recruitment screening system.

JOB DESCRIPTION:
{job_description}

CANDIDATE DATA:
{json.dumps(candidate_records, ensure_ascii=False)}

Evaluate every candidate using ONLY:
1. Technical skill match
2. Relevant experience
3. Project relevance
4. Certification relevance

Degree has already been used as a hard filter.
Do not give additional points for degree.

Instructions:
- Evaluate only job-related qualifications.
- Do not use names, age, gender, photos or other personal attributes.
- Do not invent missing candidate information.
- Give each candidate a match score from 0 to 100.
- Identify matched skills and missing skills.
- Give a concise two-line justification.
- Give a recommendation based on the match.

Return ONLY valid JSON in this format:

{{
    "results": [
        {{
            "candidate_id": "CAND001",
            "match_score": 85,
            "matched_skills": ["Python", "SQL"],
            "missing_skills": ["Java"],
            "reason": "Relevant technical skills. Good project experience.",
            "recommendation": "Shortlist"
        }}
    ]
}}

Include every candidate exactly once.
Do not include markdown code fences.
"""

                # ---------------- GEMINI API CALL ----------------

                with st.spinner(
                    "Gemini is analyzing candidates..."
                ):

                    for attempt in range(3):

                        try:
                            response = client.models.generate_content(
                                model=MODEL_NAME,
                                contents=load_prompt("candidate_scoring_prompt.txt") + "\n\n" + prompt
                            )
                            break

                        except Exception as e:

                            if attempt == 2:
                                raise e

                            st.warning(
                                f"Gemini is busy. Retrying... "
                                f"({attempt + 1}/3)"
                            )

                            time.sleep(5)

                # ---------------- JSON PROCESSING ----------------

                result_text = response.text or ""

                result_text = re.sub(
                    r"^```(?:json)?\s*|\s*```$",
                    "",
                    result_text.strip(),
                    flags=re.IGNORECASE
                )

                result_data = json.loads(result_text)

                if "results" not in result_data:
                    st.error("Invalid Gemini response format.")
                    st.stop()

                results = pd.DataFrame(
                    result_data["results"]
                )

                required_result_columns = [
                    "candidate_id",
                    "match_score",
                    "matched_skills",
                    "missing_skills",
                    "reason",
                    "recommendation"
                ]

                missing_result_columns = [
                    col for col in required_result_columns
                    if col not in results.columns
                ]

                if missing_result_columns:
                    st.error(
                        "Gemini response is missing required fields: "
                        f"{missing_result_columns}"
                    )
                    st.stop()

                # ---------------- VALIDATE CANDIDATE IDS ----------------

                expected_ids = set(
                    filtered_candidates["candidate_id"]
                )

                returned_ids = set(
                    results["candidate_id"].astype(str)
                )

                if (
                    expected_ids != returned_ids
                    or results["candidate_id"].duplicated().any()
                ):
                    st.error(
                        "Gemini returned missing, duplicate or invalid candidate IDs."
                    )
                    st.stop()

                # ---------------- VALIDATE SCORES ----------------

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

                # ---------------- RANK CANDIDATES ----------------

                results = results.sort_values(
                    by="match_score",
                    ascending=False
                ).reset_index(drop=True)

                results["rank"] = range(
                    1,
                    len(results) + 1
                )

                results["status"] = results["match_score"].apply(
                    lambda score:
                    "Shortlisted"
                    if score >= threshold
                    else "Not Shortlisted"
                )

                st.session_state["analysis_results"] = results

                st.session_state["analysis_candidates"] = (
                    filtered_candidates.copy()
                )

                st.success("Candidate analysis completed!")

            except Exception as e:
                st.error(f"Gemini analysis failed: {e}")


    # ---------------- DISPLAY RESULTS ----------------

    if "analysis_results" in st.session_state:

        results = st.session_state["analysis_results"]

        st.divider()

        st.subheader("Candidate Ranking Results")

        shortlisted = results[
            results["match_score"] >= threshold
        ]

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Analyzed",
            len(results)
        )

        col2.metric(
            "Shortlisted",
            len(shortlisted)
        )

        col3.metric(
            "Minimum Score",
            f"{threshold}%"
        )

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

        # ---------------- CANDIDATE DETAILS ----------------

        st.subheader("Candidate Evaluation Details")

        for _, row in results.iterrows():

            with st.expander(
                f"Rank {row['rank']} | "
                f"{row['candidate_id']} | "
                f"{row['match_score']}%"
            ):

                st.write(
                    "**Matched Skills:**",
                    row["matched_skills"]
                )

                st.write(
                    "**Missing Skills:**",
                    row["missing_skills"]
                )

                st.write(
                    "**Reason:**",
                    row["reason"]
                )

                st.write(
                    "**Recommendation:**",
                    row["recommendation"]
                )

        # ---------------- DOWNLOAD RESULTS ----------------

        csv_data = results.to_csv(
            index=False
        ).encode("utf-8")

        st.download_button(
            "Download Shortlisting Results",
            data=csv_data,
            file_name="candidate_shortlisting_results.csv",
            mime="text/csv"
        )

        # ---------------- COMPARE TWO CANDIDATES ----------------

        st.divider()

        st.subheader("Compare Two Candidates")

        candidate_ids = results["candidate_id"].tolist()

        if len(candidate_ids) >= 2:

            col1, col2 = st.columns(2)

            candidate_a = col1.selectbox(
                "Select First Candidate",
                candidate_ids,
                key="candidate_a"
            )

            candidate_b = col2.selectbox(
                "Select Second Candidate",
                candidate_ids,
                index=1,
                key="candidate_b"
            )

            if candidate_a != candidate_b:

                first = results[
                    results["candidate_id"] == candidate_a
                ].iloc[0]

                second = results[
                    results["candidate_id"] == candidate_b
                ].iloc[0]

                col1, col2 = st.columns(2)

                with col1:
                    st.markdown(f"### {candidate_a}")
                    st.metric(
                        "Match Score",
                        f"{first['match_score']}%"
                    )
                    st.write(
                        "**Matched Skills:**",
                        first["matched_skills"]
                    )
                    st.write(
                        "**Missing Skills:**",
                        first["missing_skills"]
                    )
                    st.write(
                        "**Justification:**",
                        first["reason"]
                    )

                with col2:
                    st.markdown(f"### {candidate_b}")
                    st.metric(
                        "Match Score",
                        f"{second['match_score']}%"
                    )
                    st.write(
                        "**Matched Skills:**",
                        second["matched_skills"]
                    )
                    st.write(
                        "**Missing Skills:**",
                        second["missing_skills"]
                    )
                    st.write(
                        "**Justification:**",
                        second["reason"]
                    )

            else:
                st.info("Please select two different candidates.")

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
    - CSV upload and validation
    - Job description analysis
    - Experience and degree filtering
    - AI-based candidate matching
    - Candidate ranking
    - Shortlist recommendations
    - Candidate comparison
    - CSV result export

    The system uses job-related qualifications only.
    Final recruitment decisions must be made by humans.
    """)


# ---------------- FOOTER ----------------

st.divider()

st.caption(
    "Resume Shortlist Assistance | Powered by Google Gemini AI"
)