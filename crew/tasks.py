from crewai import Task
from agents import (
    classifier_agent,explainability_agent,
    clinical_analyst_agent,recommendations_agent,report_agent
)
def create_classification_task(image_path: str) -> Task:
    return Task(
        description=f"""Analysez l'IRM cérébrale située à '{image_path}'.
        Utilisez le modèle VGG19 pour déterminer si une tumeur est présente.
        Fournissez un diagnostic clair avec le niveau de confiance.""",
        agent=classifier_agent,
        expected_output="""Un diagnostic binaire (tumeur détectée ou pas de tumeur)
        avec le pourcentage de confiance et les probabilités pour chaque classe."""
    )

def create_explainability_task(image_path: str) -> Task:
    return Task(
        description=f"""Générez une analyse Grad-CAM pour l'IRM située à '{image_path}'.
        Identifiez les régions du cerveau que le modèle considère comme importantes
        pour sa décision. Expliquez visuellement pourquoi le modèle a fait cette prédiction.""",
        agent=explainability_agent,
        expected_output="""Une analyse détaillée des zones d'intérêt identifiées par
        Grad-CAM, avec description anatomique des régions suspectes."""
    )

def create_clinical_analysis_task() -> Task:
    return Task(
        description="""Recherchez dans la base de connaissances médicales des
        informations pertinentes sur les tumeurs cérébrales. Incluez:
        - Types de tumeurs possibles
        - Examens complémentaires recommandés
        - Protocoles de traitement standards
        - Facteurs pronostiques""",
        agent=clinical_analyst_agent,
        expected_output="""Un résumé structuré des connaissances médicales pertinentes
        provenant de la littérature, incluant les protocoles de diagnostic et de traitement."""
    )

def create_recommendations_task() -> Task:
    return Task(
        description="""Sur la base de tous les résultats précédents, formulez des
        recommandations médicales claires. Incluez:
        - Niveau d'urgence
        - Examens complémentaires nécessaires
        - Options thérapeutiques potentielles
        - Prochaines étapes recommandées""",
        agent=recommendations_agent,
        expected_output="""Des recommandations médicales claires et actionnables,
        avec niveau d'urgence et plan de prise en charge suggéré."""
    )

def create_report_task() -> Task:
    return Task(
        description="""Compilez toutes les informations des analyses précédentes
        dans un rapport médical complet et professionnel. Le rapport doit inclure:
        - Résumé exécutif
        - Résultats de la classification
        - Analyse explicative (Grad-CAM)
        - Contexte clinique
        - Recommandations
        - Références""",
        agent=report_agent,
        expected_output="""Un rapport médical complet, structuré et professionnel,
        prêt à être intégré dans un dossier patient."""
    )