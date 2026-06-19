import os
from google import genai
from google.genai import types
from dotenv import load_dotenv

# Load from .env
load_dotenv(dotenv_path="f:/GOML_Training_Project/.env")
api_key = os.getenv("GEMINI_API_KEY")

if api_key:
    client = genai.Client(api_key=api_key)
    models_to_test = ["gemini-1.5-flash", "gemini-1.5-pro", "gemini-2.0-flash-exp", "gemini-2.0-flash"]
    for model_name in models_to_test:
        try:
            print(f"Testing {model_name}...")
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
            print(f"  {model_name} Success! Response: {response.text.strip()}")
        except Exception as e:
            print(f"  {model_name} Failed: {e}")
else:
    print("API Key not found!")
