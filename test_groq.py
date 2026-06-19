import os
import requests
from dotenv import load_dotenv

# Load from .env
load_dotenv(dotenv_path="f:/GOML_Training_Project/.env")
groq_api_key = os.getenv("GROQ_API_KEY")
groq_model = "llama-3.3-70b-versatile"

print(f"Groq API Key loaded: {'Yes' if groq_api_key else 'No'}")
print(f"Model: {groq_model}")

if groq_api_key:
    headers = {
        "Authorization": f"Bearer {groq_api_key}",
        "Content-Type": "application/json"
    }
    payload = {
        "model": groq_model,
        "messages": [{"role": "user", "content": "Provide a 3-word slogan for a bakery."}],
        "temperature": 0.7,
        "top_p": 0.9,
        "frequency_penalty": 1.0
    }
    try:
        response = requests.post(
            "https://api.groq.com/openai/v1/chat/completions",
            json=payload,
            headers=headers
        )
        if response.status_code == 200:
            print("Groq Success! Response:")
            print(response.json()["choices"][0]["message"]["content"])
        else:
            print(f"Groq failed with status code {response.status_code}: {response.text}")
    except Exception as e:
        print("Error connecting to Groq:", e)
else:
    print("Groq API Key not found!")
