# config.py - Configuration Ollama pour CrewAI
from crewai import LLM
import os

# Désactiver complètement les APIs cloud
os.environ.pop("OPENAI_API_KEY", None)  # Supprime si existe
os.environ.pop("GEMINI_API_KEY", None)

# Configuration LLM local avec Ollama
llm = LLM(
    model="ollama/mistral:latest",  # Pas d'espace !
    base_url="http://localhost:11434",
    temperature=0.1
)

print("✅ LLM Ollama configuré : mistral:latest")