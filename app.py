# app.py - Système NeuroIA d'Analyse de Tumeurs Cérébrales (Version Améliorée)
import os
import streamlit as st
from datetime import datetime
from PIL import Image
import time
import re
from pathlib import Path

# Charger les variables d'environnement
from dotenv import load_dotenv
load_dotenv()

# Désactiver les clouds
os.environ["OPENAI_API_KEY"] = ""
os.environ["GEMINI_API_KEY"] = ""

# Imports CrewAI
from crew.agents import (
    classifier_agent, explainability_agent,
    clinical_analyst_agent, recommendations_agent, report_agent
)
from crew.tasks import (
    create_classification_task, create_explainability_task,
    create_clinical_analysis_task, create_recommendations_task, create_report_task
)

# Configuration de la page
st.set_page_config(
    page_title="NeuroIA - Analyse Tumeurs Cérébrales",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Style médical professionnel amélioré
st.markdown("""
<style>
    .main { 
        background-color: #f8fbfd; 
        font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif; 
    }
    .header {
        background: linear-gradient(135deg, #003366 0%, #0055A4 50%, #0077CC 100%);
        color: white; 
        padding: 2.5rem; 
        border-radius: 16px; 
        text-align: center;
        margin-bottom: 2rem; 
        box-shadow: 0 10px 30px rgba(0,51,102,0.3);
    }
    .agent-card {
        background: white; 
        padding: 1.8rem; 
        border-radius: 12px; 
        margin: 1rem 0;
        box-shadow: 0 2px 8px rgba(0,0,0,0.08); 
        border-left: 5px solid #e0e0e0;
        transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1);
    }
    .agent-running {
        border-left-color: #0055A4; 
        transform: translateX(5px);
        box-shadow: 0 8px 24px rgba(0,85,164,0.2);
        background: linear-gradient(to right, #ffffff 0%, #f0f7ff 100%);
    }
    .agent-completed {
        border-left-color: #2e7d32; 
        background-color: #f9fcf9;
    }
    .agent-pending {
        opacity: 0.6;
    }
    .result-box {
        background: linear-gradient(135deg, #e8f4fc 0%, #f0f9ff 100%); 
        padding: 1.5rem; 
        border-radius: 10px;
        border-left: 5px solid #0055A4; 
        margin-top: 1rem;
        font-family: 'Courier New', monospace; 
        white-space: pre-wrap;
        line-height: 1.6;
        box-shadow: inset 0 2px 4px rgba(0,0,0,0.05);
    }
    .status-badge {
        padding: 0.5rem 1.2rem; 
        border-radius: 20px;
        font-weight: 600; 
        font-size: 0.85rem;
        letter-spacing: 0.5px;
        display: inline-block;
    }
    .running { 
        background: linear-gradient(135deg, #e3f2fd, #bbdefb); 
        color: #0055A4;
        animation: pulse 2s ease-in-out infinite;
    }
    .completed { 
        background: linear-gradient(135deg, #e8f5e8, #c8e6c9); 
        color: #2e7d32; 
    }
    .pending { 
        background: #f5f5f5; 
        color: #999; 
    }
    @keyframes pulse {
        0%, 100% { opacity: 1; }
        50% { opacity: 0.7; }
    }
    .progress-container {
        background: white;
        padding: 1.5rem;
        border-radius: 12px;
        margin-bottom: 1.5rem;
        box-shadow: 0 2px 8px rgba(0,0,0,0.08);
    }
    .disclaimer {
        background: linear-gradient(135deg, #fff8e1 0%, #fff9e6 100%);
        border: 2px solid #ffb74d;
        padding: 1.5rem; 
        border-radius: 12px; 
        margin-top: 3rem;
        font-size: 0.95rem;
        box-shadow: 0 2px 8px rgba(255,183,77,0.2);
    }
    .image-container {
        background: white;
        padding: 1rem;
        border-radius: 12px;
        box-shadow: 0 2px 8px rgba(0,0,0,0.08);
        margin-bottom: 1rem;
    }
    .section-title {
        color: #003366;
        font-size: 1.3rem;
        font-weight: 600;
        margin-bottom: 1rem;
        padding-bottom: 0.5rem;
        border-bottom: 2px solid #0055A4;
    }
</style>
""", unsafe_allow_html=True)

# En-tête
st.markdown("""
<div class="header">
    <h1 style="margin:0; font-size:3rem;">🧠 NeuroIA</h1>
    <h2 style="margin:0.8rem 0; font-weight:300;">Système Multi-Agents d'Analyse de Tumeurs Cérébrales</h2>
    <p style="margin:0; font-size:1.1rem; opacity:0.9;">Pipeline IA séquentielle • VGG19 • Grad-CAM • Raisonnement Clinique</p>
</div>
""", unsafe_allow_html=True)

# Initialisation de l'état de session
def init_session_state():
    defaults = {
        'etape': 'upload',
        'agent_courant': 0,
        'resultats': {},
        'rapport_final': None,
        'image_path': None,
        'gradcam_path': None,
        'start_time': None
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value

init_session_state()

# Configuration des agents
AGENTS = [
    {
        "nom": "Agent de Classification d'Image",
        "tache": "Détection de tumeur par VGG19",
        "id": "classification",
        "icon": "🔍",
        "agent_obj": classifier_agent,
        "task_creator": lambda: create_classification_task(st.session_state.image_path)
    },
    {
        "nom": "Agent d'Explicabilité",
        "tache": "Génération de carte Grad-CAM",
        "id": "explicabilite",
        "icon": "🎨",
        "agent_obj": explainability_agent,
        "task_creator": lambda: create_explainability_task(st.session_state.image_path)
    },
    {
        "nom": "Agent de Connaissance Clinique",
        "tache": "Synthèse des données médicales",
        "id": "clinique",
        "icon": "📊",
        "agent_obj": clinical_analyst_agent,
        "task_creator": lambda: create_clinical_analysis_task(
            st.session_state.resultats.get("classification", ""),
            st.session_state.resultats.get("explicabilite", "")
        )
    },
    {
        "nom": "Agent de Recommandations",
        "tache": "Proposition thérapeutique et suivi",
        "id": "recommandations",
        "icon": "💊",
        "agent_obj": recommendations_agent,
        "task_creator": lambda: create_recommendations_task(
            st.session_state.resultats.get("clinique", "")
        )
    },
    {
        "nom": "Agent de Rédaction du Rapport",
        "tache": "Génération du rapport médical complet",
        "id": "rapport",
        "icon": "📋",
        "agent_obj": report_agent,
        "task_creator": lambda: create_report_task(
            classification_result=st.session_state.resultats.get("classification", ""),
            explainability_result=st.session_state.resultats.get("explicabilite", ""),
            clinical_result=st.session_state.resultats.get("clinique", ""),
            recommendations_result=st.session_state.resultats.get("recommandations", "")
        )
    }
]

def clean_result_text(result_str, agent_id):
    """Nettoie et formate le résultat de l'agent"""
    if agent_id == "classification":
        keywords = ["Diagnostic", "Confiance", "Type"]
    elif agent_id == "explicabilite":
        keywords = ["Localisation", "Activation", "temp/gradcam"]
    elif agent_id == "clinique":
        keywords = ["Type", "Grade", "Pronostic", "Caractéristiques"]
    elif agent_id == "recommandations":
        keywords = ["Urgence", "Traitement", "Suivi", "Prochaine"]
    else:
        return result_str
    
    lines = [l for l in result_str.split("\n") if any(k in l for k in keywords)]
    return "\n".join(lines) if lines else result_str

def execute_agent(agent_config):
    """Exécute un agent et retourne le résultat"""
    try:
        task = agent_config['task_creator']()
        result = agent_config['agent_obj'].execute_task(task=task)
        result_str = str(result)
        
        print(f"\n{'='*60}")
        print(f"AGENT: {agent_config['nom']}")
        print(f"RÉSULTAT BRUT:\n{result_str}")
        print(f"{'='*60}\n")
        
        # Nettoyage du résultat
        clean_text = clean_result_text(result_str, agent_config['id'])
        
        # ✅ CORRECTION: Récupération du chemin Grad-CAM améliorée
        if agent_config['id'] == "explicabilite":
            # Chercher le chemin dans plusieurs formats possibles
            patterns = [
                r"Chemin_Image:\s*(temp/gradcam_[^\s\n]+\.jpg)",  # Format standardisé
                r"Image Grad-CAM:\s*(temp/gradcam_[^\s\n]+\.jpg)",  # Format ancien
                r"(temp/gradcam_[^\s\n]+\.jpg)",  # N'importe où dans le texte
            ]
            
            gradcam_path = None
            for pattern in patterns:
                match = re.search(pattern, result_str)
                if match:
                    gradcam_path = match.group(1)
                    break
            
            if gradcam_path:
                print(f"✅ Grad-CAM trouvé: {gradcam_path}")
                if os.path.exists(gradcam_path):
                    st.session_state.gradcam_path = gradcam_path
                    print(f"✅ Fichier Grad-CAM vérifié et existant")
                else:
                    print(f"❌ ERREUR: Fichier Grad-CAM introuvable: {gradcam_path}")
            else:
                print(f"⚠️ ATTENTION: Aucun chemin Grad-CAM trouvé dans:\n{result_str}")
        
        return clean_text, None
    except Exception as e:
        import traceback
        error_detail = f"{str(e)}\n{traceback.format_exc()}"
        return None, error_detail
# === INTERFACE PRINCIPALE ===
col1, col2 = st.columns([1, 2.5])

with col1:
    st.markdown('<p class="section-title">📤 Téléversement de l\'IRM</p>', unsafe_allow_html=True)
    
    fichier = st.file_uploader(
        "Sélectionner une IRM cérébrale (PNG/JPG/JPEG)",
        type=['png', 'jpg', 'jpeg'],
        disabled=st.session_state.etape == "en_cours",
        help="Formats acceptés: PNG, JPG, JPEG"
    )

    if fichier:
        # Création du dossier temporaire
        os.makedirs("temp", exist_ok=True)
        chemin = f"temp/{fichier.name}"
        
        # Vérification si nouvelle image
        if st.session_state.image_path != chemin:
            Image.open(fichier).save(chemin)
            st.session_state.image_path = chemin
            # Reset complet
            st.session_state.etape = "upload"
            st.session_state.agent_courant = 0
            st.session_state.resultats = {}
            st.session_state.rapport_final = None
            st.session_state.gradcam_path = None

        # Affichage de l'image
        st.markdown('<div class="image-container">', unsafe_allow_html=True)
        st.image(st.session_state.image_path, caption="IRM Cérébrale Chargée", use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)

        # Affichage Grad-CAM si disponible
        if st.session_state.gradcam_path and os.path.exists(st.session_state.gradcam_path):
            st.markdown("---")
            st.markdown('<p class="section-title">🎨 Carte d\'Activation Grad-CAM</p>', unsafe_allow_html=True)
            st.markdown('<div class="image-container">', unsafe_allow_html=True)
            st.image(
                st.session_state.gradcam_path,
                caption="Zones rouges = forte activation du modèle (régions suspectes)",
                use_container_width=True
            )
            st.markdown('</div>', unsafe_allow_html=True)
            
            with open(st.session_state.gradcam_path, "rb") as f:
                st.download_button(
                    "📥 Télécharger Grad-CAM",
                    f,
                    file_name=f"gradcam_{datetime.now().strftime('%Y%m%d_%H%M%S')}.jpg",
                    mime="image/jpeg",
                    use_container_width=True
                )

        # Bouton de lancement
        if st.session_state.etape == "upload":
            st.markdown("---")
            if not os.path.exists("models/best_modelVGG19.keras"):
                st.error("⚠️ Modèle VGG19 manquant dans /models/")
            else:
                if st.button("🚀 Lancer l'Analyse Multi-Agents", type="primary", use_container_width=True):
                    st.session_state.etape = "en_cours"
                    st.session_state.start_time = time.time()
                    st.rerun()

with col2:
    st.markdown('<p class="section-title">⚙️ Progression de l\'Analyse</p>', unsafe_allow_html=True)

    if st.session_state.etape == "en_cours":
        # Barre de progression
        progress = st.session_state.agent_courant / len(AGENTS)
        st.markdown('<div class="progress-container">', unsafe_allow_html=True)
        st.progress(progress)
        
        col_prog1, col_prog2 = st.columns(2)
        with col_prog1:
            st.metric("Étape", f"{st.session_state.agent_courant + 1} / {len(AGENTS)}")
        with col_prog2:
            if st.session_state.start_time:
                elapsed = int(time.time() - st.session_state.start_time)
                st.metric("Temps écoulé", f"{elapsed}s")
        st.markdown('</div>', unsafe_allow_html=True)

        current_idx = st.session_state.agent_courant

        # Affichage de tous les agents
        for i, agent in enumerate(AGENTS):
            # Détermination du statut
            if i < current_idx:
                statut = "completed"
                badge_text = "✓ TERMINÉ"
                badge_class = "completed"
            elif i == current_idx:
                statut = "running"
                badge_text = "⚡ EN COURS"
                badge_class = "running"
            else:
                statut = "pending"
                badge_text = "⏳ EN ATTENTE"
                badge_class = "pending"

            # Carte de l'agent
            st.markdown(f"""
            <div class="agent-card agent-{statut}">
                <div style="display: flex; justify-content: space-between; align-items: center;">
                    <div>
                        <h4 style="margin:0; color:#003366;">
                            {agent['icon']} {agent['nom']}
                        </h4>
                        <p style="margin:5px 0; color:#666; font-size:0.9rem;">{agent['tache']}</p>
                    </div>
                    <span class="status-badge {badge_class}">
                        {badge_text}
                    </span>
                </div>
            </div>
            """, unsafe_allow_html=True)

            # Affichage du résultat si l'agent a terminé
            if i < current_idx and agent['id'] in st.session_state.resultats:
                res = st.session_state.resultats[agent['id']]
                st.markdown(
                    f"<div class='result-box'><strong>📄 Résultat :</strong><br><br>{res}</div>",
                    unsafe_allow_html=True
                )

            # Exécution de l'agent courant
            if i == current_idx:
                with st.spinner(f"⚙️ {agent['nom']} en cours d'exécution..."):
                    result_text, error = execute_agent(agent)
                    
                    if error:
                        st.error(f"❌ Erreur avec {agent['nom']}: {error}")
                        if st.button("🔄 Réinitialiser", key=f"reset_{i}"):
                            st.session_state.etape = "upload"
                            st.session_state.agent_courant = 0
                            st.rerun()
                        st.stop()
                    else:
                        # Sauvegarde du résultat
                        st.session_state.resultats[agent['id']] = result_text
                        
                        # Si c'est le dernier agent, on sauvegarde le rapport final
                        if i == len(AGENTS) - 1:
                            st.session_state.rapport_final = result_text
                            st.session_state.etape = "termine"
                        
                        # Passage à l'agent suivant
                        st.session_state.agent_courant += 1
                        time.sleep(0.5)  # Petite pause pour l'effet visuel
                        st.rerun()

    elif st.session_state.etape == "termine":
        st.success("✅ Analyse terminée avec succès!")
        st.balloons()
        
        # Temps total
        if st.session_state.start_time:
            total_time = int(time.time() - st.session_state.start_time)
            st.info(f"⏱️ Temps total d'analyse: {total_time} secondes")

        # Affichage des résultats par agent
        st.markdown("---")
        st.markdown('<p class="section-title">📊 Résultats Détaillés par Agent</p>', unsafe_allow_html=True)
        
        for agent in AGENTS:
            if agent['id'] in st.session_state.resultats:
                with st.expander(f"{agent['icon']} {agent['nom']}", expanded=False):
                    st.markdown(
                        f"<div class='result-box'>{st.session_state.resultats[agent['id']]}</div>",
                        unsafe_allow_html=True
                    )

        # Rapport final
        st.markdown("---")
        st.markdown('<p class="section-title">📋 Rapport Médical Complet</p>', unsafe_allow_html=True)
        st.markdown(
            f"<div class='result-box' style='font-size:1.05rem;'>{st.session_state.rapport_final}</div>",
            unsafe_allow_html=True
        )

        # Boutons d'action
        col_btn1, col_btn2 = st.columns(2)
        with col_btn1:
            st.download_button(
                label="📥 Télécharger le Rapport Complet",
                data=st.session_state.rapport_final,
                file_name=f"rapport_neuroia_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt",
                mime="text/plain",
                type="primary",
                use_container_width=True
            )
        with col_btn2:
            if st.button("🔄 Nouvelle Analyse", use_container_width=True):
                st.session_state.clear()
                st.rerun()

    else:
        st.info("👈 Téléversez une IRM cérébrale dans la colonne de gauche pour commencer l'analyse.")
