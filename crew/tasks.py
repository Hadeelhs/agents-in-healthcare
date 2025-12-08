# crew/tasks.py
from crewai import Task
from crew.agents import (
    classifier_agent,
    explainability_agent,
    clinical_analyst_agent,
    recommendations_agent,
    report_agent
)
from tools.classifier_tool import classify_brain_mri
from tools.explainability_tool import generate_gradcam
from tools.medical_knowledge_tool import search_medical_knowledge
from datetime import datetime


def create_classification_task(image_path: str) -> Task:
    return Task(
        description=f"""Analyse l'image IRM pour détecter une tumeur cérébrale.
Utilise l'outil classify_brain_mri avec le chemin : {image_path}

Tu dois retourner EXACTEMENT ces trois lignes (rien d'autre) :
Diagnostic: Tumeur détectée / Aucune tumeur détectée
Confiance: XX.X%
Probabilité tumeur: XX.X%""",
        agent=classifier_agent,
        tools=[classify_brain_mri],
        expected_output="Trois lignes : Diagnostic, Confiance et Probabilité tumeur"
    )


def create_explainability_task(image_path: str) -> Task:
    """
    Tâche pour générer la carte Grad-CAM et expliquer les zones d'activation.
    
    Args:
        image_path: Chemin vers l'image IRM
    
    Returns:
        Task configurée pour l'agent d'explicabilité
    """
    return Task(
        description=f"""
        Génère une carte d'activation Grad-CAM pour l'image IRM située à : {image_path}
        
        Tu dois :
        1. Utiliser l'outil generate_gradcam avec le chemin exact de l'image
        2. Retourner EXACTEMENT le résultat de l'outil sans le modifier
        3. S'assurer que le chemin de l'image Grad-CAM est présent dans la réponse
        
        IMPORTANT: Retourne le résultat complet de l'outil, incluant le chemin de l'image.
        """,
        expected_output="""
        Le résultat exact de l'outil generate_gradcam contenant :
        - La localisation de l'activation
        - Le niveau d'activation
        - Le chemin complet vers l'image integrated_gradients générée (format: temp/integ_grad_*.jpg)
        """,
        tools=[generate_gradcam],
        agent=explainability_agent
    )


def create_clinical_analysis_task(classification_result: str, explainability_result: str) -> Task:
    return Task(
        description=f"""Analyse clinique approfondie à partir des résultats précédents :

CLASSIFICATION :
{classification_result}

EXPLICABILITÉ :
{explainability_result}

Utilise search_medical_knowledge pour compléter tes connaissances.
Retourne UNIQUEMENT en français et en ce format :

Type probable: Glioblastome / Méningiome / Astrocytome / etc.
Grade OMS: I / II / III / IV / Indéterminé
Pronostic sans traitement: survie médiane X mois""",
        agent=clinical_analyst_agent,
        tools=[search_medical_knowledge],
        expected_output="Analyse clinique en 3 lignes : Type probable, Grade OMS, Pronostic"
    )


def create_recommendations_task(clinical_result: str) -> Task:
    return Task(
        description=f"""Propose les recommandations cliniques adaptées.

ANALYSE CLINIQUE :
{clinical_result}   # ← CORRIGÉ ICI : on utilise le paramètre reçu

Utilise search_medical_knowledge si besoin.
Retourne UNIQUEMENT :

Urgence: Immédiate / Dans 48h / Planifiée sous 2 semaines
Prochaine étape: IRM de contrôle / Consultation neurochirurgicale / Biopsie / etc.
Traitement standard: Chirurgie + radiothérapie + témozolomide / etc.""",
        agent=recommendations_agent,
        tools=[search_medical_knowledge],
        expected_output="Recommandations en 3 lignes : Urgence, Prochaine étape, Traitement standard"
    )


def create_report_task(
    classification_result: str,
    explainability_result: str,
    clinical_result: str,
    recommendations_result: str
) -> Task:
    return Task(
        description=f"""Rédige le rapport médical final complet en respectant EXACTEMENT cette structure :

═══════════════════════════════════════
RAPPORT D'ANALYSE IRM CÉRÉBRALE – NeuroIA
═══════════════════════════════════════

{classification_result}

{explainability_result}

ANALYSE CLINIQUE :
{clinical_result}

RECOMMANDATIONS :
{recommendations_result}

═══════════════════════════════════════
Date du rapport : {datetime.now().strftime("%d/%m/%Y %H:%M")}
Généré par : Système Multi-Agents NeuroIA
═══════════════════════════════════════""",
        agent=report_agent,
        expected_output="Rapport médical complet et structuré avec en-têtes et séparateurs"
    )