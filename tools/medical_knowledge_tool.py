from crewai.tools import tool

@tool("search_medical_knowledge")
def search_medical_knowledge(query: str) -> str:
    """
    Search medical knowledge base for information about brain tumors.
    This simulates a GraphRAG system for medical information retrieval.
    
    Args:
        query: Medical query about brain tumors
    """
    # Base de connaissances médicales
    knowledge_base = {
        "tumor_types": """
Types de tumeurs cérébrales primaires:
1. Gliomes (50% des cas)
   - Glioblastome (Grade IV): plus agressif, survie médiane 15 mois
   - Astrocytome (Grade II-III): survie 5-10 ans
   - Oligodendrogliome: meilleur pronostic
   
2. Méningiomes (30% des cas)
   - Généralement bénins
   - Croissance lente
   - Bon pronostic après chirurgie
   
3. Adénomes hypophysaires (10%)
   - Souvent fonctionnels
   - Traitement médical ou chirurgical
        """,
        
        "diagnostic_procedures": """
Examens complémentaires recommandés:
1. IRM cérébrale avec injection de gadolinium (gold standard)
2. Spectroscopie par résonance magnétique (MRS)
3. TEP-scan au FDG ou à la méthionine
4. Biopsie stéréotaxique si nécessaire
5. Tests neurologiques complets
6. Analyses sanguines (marqueurs tumoraux)
        """,
        
        "treatment_protocols": """
Protocoles de traitement:
1. Chirurgie:
   - Résection maximale si possible
   - Préservation des zones fonctionnelles
   
2. Radiothérapie:
   - Radiothérapie conformationnelle 3D
   - Radiochirurgie stéréotaxique (petites tumeurs)
   - Dose: 54-60 Gy en fractions de 1.8-2 Gy
   
3. Chimiothérapie:
   - Témozolomide (standard pour glioblastome)
   - Protocoles adjuvants et néoadjuvants
   
4. Thérapies ciblées et immunothérapie (essais cliniques)
        """,
        
        "prognosis": """
Facteurs pronostiques:
1. Type histologique de la tumeur
2. Grade tumoral (OMS I-IV)
3. Localisation et taille
4. Âge du patient (< 50 ans: meilleur pronostic)
5. État de performance (score de Karnofsky)
6. Résécabilité complète
7. Mutations génétiques (IDH, MGMT, 1p/19q)

Taux de survie à 5 ans:
- Méningiome Grade I: >90%
- Astrocytome Grade II: 50-70%
- Glioblastome: 5-10%
        """
    }
    
    # Recherche dans la base de connaissances
    results = []
    query_lower = query.lower()
    
    if "type" in query_lower or "classification" in query_lower:
        results.append(knowledge_base["tumor_types"])
    
    if "diagnostic" in query_lower or "examen" in query_lower:
        results.append(knowledge_base["diagnostic_procedures"])
    
    if "traitement" in query_lower or "thérapie" in query_lower:
        results.append(knowledge_base["treatment_protocols"])
    
    if "pronostic" in query_lower or "survie" in query_lower:
        results.append(knowledge_base["prognosis"])
    
    if not results:
        results = list(knowledge_base.values())
    
    return "\n\n".join(results)