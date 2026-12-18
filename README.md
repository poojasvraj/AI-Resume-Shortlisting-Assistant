Resume Shortlisting Assistant

1. Project Overview

The Resume Shortlisting Assistant is an AI-powered application that evaluates and ranks candidate profiles based on a given job description.

It helps recruiters identify suitable candidates by comparing technical skills, experience, projects and certifications.

2. Technologies Used

- Python
- Streamlit
- Pandas
- Google Gemini API
- JSON

3. Dataset

The project uses a synthetic candidate dataset containing 40 candidate records.

Dataset columns:

- candidate_id
- degree
- experience_years
- skills
- projects
- certifications

No personal information is used.

4. AI Workflow

1. Recruiter enters a job description.
2. The application applies degree and experience filters using Pandas.
3. Gemini AI extracts relevant skills from the job description.
4. Gemini evaluates eligible candidate profiles.
5. Candidates receive match scores from 0 to 100.
6. The application displays ranked results, matched skills, missing skills and justifications.
7. Recruiters can compare two candidates.

5. Model Used

Google Gemini API

Model: gemini-3.5-flash-lite

6. Testing

Testing results are documented in "test-log.md".

Tests include:

- Different job descriptions
- Score stability
- Job descriptions without clear technical skills
- Identical candidate profiles
- Experience and degree filters
- Prompt improvement and re-testing

7. Responsible AI

- Candidate scoring uses skills, experience, projects and certifications.
- Personal attributes are excluded.
- AI scores are decision-support estimates.
- Final hiring decisions must be made by humans.
- No real personal or confidential candidate data is uploaded.

8. Project Structure

- app.py
- requirements.txt
- README.md
- test-log.md
- data/
- prompts/
- .env.example

9. Run the Application

Install dependencies:

pip install -r requirements.txt

Run Streamlit:

python -m streamlit run app.py

Configure the Gemini API key using Streamlit Secrets.

10. Deployment

Live Application Link: To be added after Streamlit Community Cloud deployment.

11. Author

Resume Shortlisting Assistant – Generative AI Mini Project (AI-12)
9. How to Run

```
pip install -r requirements.txt
export GEMINI_API_KEY=your_key      # or put it in .streamlit/secrets.toml
streamlit run app.py
```

The app opens on the AI Shortlisting page. Enter a job description and click "Analyze Candidates with Gemini AI".

10. Tests

`test_app.py` runs the whole app with a fake Gemini client, so it needs no API key:

```
pip install pytest
pytest test_app.py
```
