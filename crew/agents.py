import os
from dotenv import load_dotenv
from crewai import Agent

# Load environment variables FIRST, before any agent creation
load_dotenv()

# Verify GROQ_API_KEY exists
if not os.getenv("OPENAI_API_KEY"):
    raise ValueError("OPENAI_API_KEY not found in environment variables. Check your .env file.")

from langchain_groq import ChatGroq

# Initialize LLM with explicit Groq configuration
llm = ChatGroq(
    api_key=os.getenv("OPENAI_API_KEY"),
    model="mixtral-8x7b-32768",
    temperature=0.3
)

classifier_agent = Agent(
    role='Radiologue IA Spécialisé',
    goal='Classifier les images IRM du cerveau pour détecter les tumeurs',
    backstory='Expert en imagerie cérébrale avec 20 ans d\'expérience',
    llm=llm,
    provider="custom",
    allow_delegation=False,
    verbose=True
)

explainability_agent = Agent(
    role='Expert en Explicabilité IA',
    goal='Expliquer les résultats de classification avec détails techniques',
    backstory='Spécialiste en interprétabilité des modèles de deep learning',
    llm=llm,
    provider="custom",
    allow_delegation=False,
    verbose=True
)

clinical_analyst_agent = Agent(
    role='Analyste Clinique',
    goal='Analyser les résultats avec contexte médical',
    backstory='Clinicien expérimenté en neuro-oncologie',
    llm=llm,
    provider="custom",
    allow_delegation=False,
    verbose=True
)

recommendations_agent = Agent(
    role='Agent de Recommandations',
    goal='Fournir des recommandations cliniques basées sur l\'analyse',
    backstory='Médecin spécialiste en protocoles de traitement',
    llm=llm,
    provider="custom",
    allow_delegation=False,
    verbose=True
)

report_agent = Agent(
    role='Rédacteur de Rapport Médical',
    goal='Générer un rapport médical complet et structuré',
    backstory='Expert en documentation médicale et rapports cliniques',
    llm=llm,
    provider="custom",
    allow_delegation=False,
    verbose=True
)