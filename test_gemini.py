from google import genai
from pathlib import Path
import tomllib

# Read API key from Streamlit secrets
secrets_path = Path(".streamlit/secrets.toml")

if not secrets_path.exists():
    print("ERROR: secrets.toml not found.")
    raise SystemExit

with open(secrets_path, "rb") as file:
    secrets = tomllib.load(file)

api_key = secrets.get("GEMINI_API_KEY")

if not api_key:
    print("ERROR: GEMINI_API_KEY not found.")
    raise SystemExit

client = genai.Client(api_key=api_key)

# List available models
print("\nAvailable Gemini models:\n")

for model in client.models.list():
    actions = getattr(model, "supported_actions", [])
    if "generateContent" in actions:
        print(model.name)

# Test Gemini
print("\nTesting Gemini 3.5 Flash Lite...\n")

try:
    response = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents="Reply with: Gemini API test successful."
    )

    print("SUCCESS!")
    print(response.text)

except Exception as error:
    print("FAILED!")
    print(error)