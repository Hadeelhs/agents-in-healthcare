# config.py
import os
from dotenv import load_dotenv
from langchain_groq import ChatGroq

load_dotenv()

# Configuration LLM
LLM_MODEL = "mixtral-8x7b-32768"
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

if not OPENAI_API_KEY:
    raise ValueError("OPENAI_API_KEY environment variable is not set. Check your .env file.")

# Configuration des chemins
MODEL_PATH = os.getenv("MODEL_PATH", "models/best_modelVGG19.keras")
TEMP_IMAGE_PATH = os.getenv("TEMP_DIR", "temp/")

# Initialisation du LLM avec Groq API
llm = ChatGroq(
    model=LLM_MODEL,
    temperature=0.3,
    api_key=OPENAI_API_KEY
)