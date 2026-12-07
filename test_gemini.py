
import streamlit as st
from google import genai

st.title("Gemini API Connection Test")

try:
    api_key = st.secrets["GEMINI_API_KEY"]

    client = genai.Client(api_key=api_key)

    response = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents="Say Hello! Gemini is connected successfully."
    )

    st.success("Gemini API Connected Successfully!")
    st.write(response.text)

except Exception as e:
    st.error(f"Connection failed: {e}")
