from crewai import Crew, Process
from crew.tasks import (
    create_classification_task,
    create_explainability_task,
    create_clinical_analysis_task,
    create_recommendations_task,
    create_report_task
)

from crew.agents import (
    classifier_agent,
    explainability_agent,
    clinical_analyst_agent,
    recommendations_agent,
    report_agent
)

class BrainTumorAnalysisCrew:
    def __init__(self):
        self.results = {}
    
    def analyze(self, image_path: str):
        """Execute the complete analysis workflow"""
        
        # Créer les tâches
        tasks = [
            create_classification_task(image_path),
            create_explainability_task(image_path),
            create_clinical_analysis_task(),
            create_recommendations_task(),
            create_report_task()
        ]
        
        # Créer le crew
        crew = Crew(
            agents=[
                classifier_agent,
                explainability_agent,
                clinical_analyst_agent,
                recommendations_agent,
                report_agent
            ],
            tasks=tasks,
            process=Process.sequential,  # Exécution séquentielle
            verbose=True
        )
        
        # Lancer l'analyse
        result = crew.kickoff()
        
        return result

# Utilisation
if __name__ == "__main__":
    analyzer = BrainTumorAnalysisCrew()
    result = analyzer.analyze("tumor.jpg")
    print(result)