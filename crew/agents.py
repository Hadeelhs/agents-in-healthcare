from crewai import Agent
from config import llm
from tools.explainability_tool import generate_gradcam

# -----------------------
# AGENTS
# -----------------------

classifier_agent = Agent(
    role="Radiologue IA Spécialisé",
    goal="Classifier les images IRM du cerveau pour détecter les tumeurs",
    backstory="Expert en imagerie médicale",
    llm=llm,      
    verbose=True,
    allow_delegation=False
)

explainability_agent = Agent(
    role="Agent d'Explicabilité IA",
    goal="Générer des cartes Grad-CAM pour expliquer visuellement les prédictions du modèle",
    backstory="""Expert en interprétabilité des réseaux de neurones profonds.
    Tu es spécialisé dans la génération de visualisations Grad-CAM qui montrent
    quelles régions de l'image influencent le plus la décision du modèle.
    
    INSTRUCTION CRITIQUE: Tu dois TOUJOURS retourner le résultat COMPLET de l'outil
    generate_gradcam, y compris le chemin de l'image générée. Ne reformule PAS le résultat.""",
    tools=[generate_gradcam],
    llm=llm,
    verbose=True,
    allow_delegation=False
)

clinical_analyst_agent = Agent(
    role="Analyste Clinique",
    goal="Analyser les résultats avec contexte médical",
    backstory="Clinicien expérimenté",
    llm=llm,
    verbose=True,
    allow_delegation=False
)

recommendations_agent = Agent(
    role="Agent de Recommandations",
    goal="Proposer des recommandations cliniques",
    backstory="Médecin spécialiste",
    llm=llm,
    verbose=True,
    allow_delegation=False
)

report_agent = Agent(
    role="Rédacteur de Rapport Médical",
    goal="Générer un rapport structuré",
    backstory="Expert en rédaction médicale",
    llm=llm,
    verbose=True,
    allow_delegation=False
)
