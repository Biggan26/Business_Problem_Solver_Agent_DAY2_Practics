import os
import google.generativeai as genai
from dotenv import load_dotenv

# Load from the training project .env
load_dotenv(dotenv_path="f:/GOML_Training_Project/.env")
api_key = os.getenv("GEMINI_API_KEY")
model_name = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")

print(f"API Key loaded: {'Yes' if api_key else 'No'}")
print(f"Model: {model_name}")

if api_key:
    genai.configure(api_key=api_key)
    try:
        model = genai.GenerativeModel(model_name)
        response = model.generate_content("Hello! What is your name?")
        print("Response:", response.text)
    except Exception as e:
        print("Error:", e)
else:
    print("API Key not found!")
