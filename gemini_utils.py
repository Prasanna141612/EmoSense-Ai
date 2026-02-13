import google.generativeai as genai
import os
from dotenv import load_dotenv

load_dotenv()

genai.configure(api_key=os.getenv("GOOGLE_API_KEY"))

model = genai.GenerativeModel("gemini-1.5-flash")

def get_ai_suggestion(emotion, stress):
    prompt = f"""
    A person is feeling {emotion} emotion and stress level is {stress}.
    Give a short friendly suggestion.
    """
    response = model.generate_content(prompt)
    return response.text
