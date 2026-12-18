"""Runs the Streamlit app with a fake Gemini client, so no API key is needed.

    pip install -r requirements.txt pytest
    pytest test_app.py
"""
import json
import re
from unittest.mock import patch

from streamlit.testing.v1 import AppTest


class FakeResponse:
    def __init__(self, text):
        self.text = text


class FakeModels:
    def generate_content(self, model, contents):
        # score every candidate the app sent, higher id -> lower score
        ids = sorted(set(re.findall(r"CAND\d{3}", contents.split("CANDIDATE DATA:")[1].split("Evaluate every candidate")[0])))
        results = [
            {
                "candidate_id": cid,
                "match_score": 95 - i * 5,
                "matched_skills": ["Python"],
                "missing_skills": ["Docker"],
                "reason": "Fake reason.",
                "recommendation": "Shortlist" if i < 3 else "Reject",
            }
            for i, cid in enumerate(ids)
        ]
        return FakeResponse("```json\n" + json.dumps({"results": results}) + "\n```")


class FakeClient:
    def __init__(self, api_key):
        assert api_key
        self.models = FakeModels()


def run_app():
    at = AppTest.from_file("app.py", default_timeout=30)
    at.run()
    return at


def test_dataset_loads_and_ai_page_is_default(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "fake")
    at = run_app()
    assert not at.exception
    assert at.sidebar.radio[0].value == "AI Shortlisting"
    assert at.button[0].label == "Analyze Candidates with Gemini AI"


def test_shortlisting_with_fake_gemini(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "fake")
    with patch("google.genai.Client", FakeClient):
        at = run_app()
        at.text_area[0].input("Python developer with SQL and Pandas")
        at.number_input[0].set_value(3)
        at.button[0].click().run()

    assert not at.exception
    assert not at.error, [e.value for e in at.error]
    assert "Candidate analysis completed!" in [s.value for s in at.success]
    analyzed = at.metric[0].value
    assert int(analyzed) > 0
    # only candidates with 3+ years were sent to the AI
    assert int(analyzed) == 17


def test_missing_api_key_shows_error(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    at = run_app()
    at.text_area[0].input("Java developer")
    at.button[0].click().run()
    assert any("GEMINI_API_KEY not set" in e.value for e in at.error)
