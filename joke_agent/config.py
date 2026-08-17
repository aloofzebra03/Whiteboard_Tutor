"""Local Gemini configuration for the standalone joke agent."""

import os

from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()

_PLACEHOLDERS = {"replace-me", "your-real-key", "your-real-google-api-key", "your-google-api-key"}


def get_llm() -> ChatGoogleGenerativeAI:
    api_key = os.getenv("GOOGLE_API_KEY", "").strip()
    if not api_key:
        raise ValueError("GOOGLE_API_KEY is missing. Add it to Whiteboard_Tutor/.env and restart Streamlit.")
    if api_key.lower() in _PLACEHOLDERS or api_key.lower().startswith("your-"):
        raise ValueError("GOOGLE_API_KEY contains a placeholder value. Replace it with a valid key.")
    model = os.getenv("GOOGLE_MODEL", "gemini-2.5-flash").strip()
    if not model:
        raise ValueError("GOOGLE_MODEL is empty. Remove it to use gemini-2.5-flash or provide a model name.")
    return ChatGoogleGenerativeAI(model=model, api_key=api_key, temperature=0.7)