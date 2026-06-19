import os
from google import genai
from google.genai import types
from dotenv import load_dotenv

# Load from .env
load_dotenv(dotenv_path="f:/GOML_Training_Project/.env")
api_key = os.getenv("GEMINI_API_KEY")
model_name = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")

if api_key:
    client = genai.Client(api_key=api_key)
    try:
        config = types.GenerateContentConfig(
            temperature=0.7,
            top_p=0.9,
            frequency_penalty=1.0,
        )
        response = client.models.generate_content(
            model=model_name,
            contents="Provide a 3-word slogan for a bakery.",
            config=config
        )
        print("Response:", response.text)
        print("Success! Config parameters accepted.")
    except Exception as e:
        print("Error with config parameters:", e)
else:
    print("API Key not found!")
