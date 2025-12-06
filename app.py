import os
import sys
from dotenv import load_dotenv

# Load environment variables BEFORE importing crew modules
load_dotenv()

# app.py - Application Streamlit avec CrewAI

import streamlit as st
import time
from PIL import Image
import os
from datetime import datetime

# Import des agents et crew
from crew.agents import (
    classifier_agent,
    explainability_agent,
    clinical_analyst_agent,
    recommendations_agent,
    report_agent
)
from crew.tasks import (
    create_classification_task,
    create_explainability_task,
    create_clinical_analysis_task,
    create_recommendations_task,
    create_report_task
)
from crewai import Crew, Process

# Configuration de la page
st.set_page_config(
    page_title="Analyse Tumeurs Cérébrales - Multi-Agents IA",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# CSS personnalisé
st.markdown("""
    <style>
    .main {
        background-color: #f8f9fa;
    }
    .agent-card {
        background: white;
        padding: 20px;
        border-radius: 12px;
        box-shadow: 0 2px 8px rgba(0,0,0,0.1);
        margin: 15px 0;
        transition: all 0.3s ease;
    }
    .agent-running {
        border-left: 6px solid #1f77b4;
        background: linear-gradient(to right, #e3f2fd 0%, white 100%);
        transform: scale(1.02);
    }
    .agent-done {
        border-left: 6px solid #4caf50;
        background: linear-gradient(to right, #e8f5e9 0%, white 100%);
    }
    .agent-pending {
        border-left: 6px solid #9e9e9e;
        opacity: 0.7;
    }
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        padding: 20px;
        border-radius: 10px;
        margin: 10px 0;
        box-shadow: 0 4px 6px rgba(0,0,0,0.1);
    }
    .stButton>button {
        width: 100%;
        border-radius: 8px;
        height: 50px;
        font-weight: 600;
    }
    .result-box {
        background: #f8f9fa;
        padding: 15px;
        border-radius: 8px;
        border-left: 4px solid #1f77b4;
        margin: 10px 0;
    }
    </style>
""", unsafe_allow_html=True)

# Titre principal
st.markdown("""
    <div style='text-align: center; padding: 20px; background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); border-radius: 12px; margin-bottom: 20px;'>
        <h1 style='color: white; margin: 0;'>🧠 Système Multi-Agents IA</h1>
        <p style='color: white; margin: 5px 0;'>Analyse de Tumeurs Cérébrales</p>
        <p style='color: #e3f2fd; font-size: 14px;'>Powered by CrewAI + LangChain + VGG19</p>
    </div>
""", unsafe_allow_html=True)

# Initialisation des states
if 'crew_running' not in st.session_state:
    st.session_state.crew_running = False
if 'current_agent_index' not in st.session_state:
    st.session_state.current_agent_index = -1
if 'agents_results' not in st.session_state:
    st.session_state.agents_results = {}
if 'temp_image_path' not in st.session_state:
    st.session_state.temp_image_path = None
if 'final_report' not in st.session_state:
    st.session_state.final_report = None

# Définition des agents avec leurs métadonnées
agents_metadata = [
    {
        'id': 'classifier',
        'name': '🔬 Agent Classificateur',
        'role': 'Radiologue IA Spécialisé',
        'description': 'Analyse l\'IRM avec VGG19 pour détecter les tumeurs',
        'icon': '🔬',
        'agent': classifier_agent
    },
    {
        'id': 'explainability',
        'name': '🔍 Agent Explicabilité',
        'role': 'Expert en IA Explicable',
        'description': 'Génère des visualisations Grad-CAM',
        'icon': '🔍',
        'agent': explainability_agent
    },
    {
        'id': 'clinical',
        'name': '📚 Agent Analyse Clinique',
        'role': 'Analyste Clinique',
        'description': 'Recherche GraphRAG de connaissances médicales',
        'icon': '📚',
        'agent': clinical_analyst_agent
    },
    {
        'id': 'recommendations',
        'name': '💊 Agent Recommandations',
        'role': 'Médecin Conseil',
        'description': 'Formule des recommandations thérapeutiques',
        'icon': '💊',
        'agent': recommendations_agent
    },
    {
        'id': 'report',
        'name': '📄 Agent Rapport Médical',
        'role': 'Rédacteur Médical',
        'description': 'Génère le rapport complet structuré',
        'icon': '📄',
        'agent': report_agent
    }
]

# Sidebar
with st.sidebar:
    st.header("ℹ️ Informations")
    
    st.markdown("""
    ### 🎯 Architecture Multi-Agents
    
    Ce système utilise **CrewAI** pour orchestrer 5 agents IA spécialisés qui travaillent ensemble:
    """)
    
    for idx, agent in enumerate(agents_metadata, 1):
        status_icon = "✅" if agent['id'] in st.session_state.agents_results else "⏳"
        if st.session_state.crew_running and st.session_state.current_agent_index == idx - 1:
            status_icon = "🔄"
        
        st.markdown(f"""
        **{idx}. {status_icon} {agent['name']}**  
        *{agent['role']}*
        """)
    
    st.divider()
    
    st.markdown("""
    ### 🛠️ Technologies
    - **CrewAI**: Orchestration des agents
    - **LangChain**: Framework LLM
    - **VGG19**: Classification CNN
    - **GraphRAG**: Base de connaissances
    - **Grad-CAM**: Explicabilité
    
    ### 📊 Progression
    """)
    
    if st.session_state.crew_running or st.session_state.agents_results:
        progress = len(st.session_state.agents_results) / len(agents_metadata)
        st.progress(progress, text=f"{len(st.session_state.agents_results)}/{len(agents_metadata)} agents complétés")
    else:
        st.info("En attente de l'image IRM...")
    
    st.divider()
    
    if st.session_state.crew_running:
        st.warning("🔄 Analyse en cours...")
        st.caption("Les agents travaillent séquentiellement")
    elif st.session_state.agents_results:
        st.success("✅ Analyse terminée!")
        if st.button("🔄 Nouvelle Analyse"):
            st.session_state.crew_running = False
            st.session_state.current_agent_index = -1
            st.session_state.agents_results = {}
            st.session_state.final_report = None
            st.session_state.temp_image_path = None
            st.rerun()

# Layout principal
col1, col2 = st.columns([1, 2.5])

with col1:
    st.markdown("### 📤 Upload IRM Cérébrale")
    
    uploaded_file = st.file_uploader(
        "Sélectionnez une image IRM",
        type=['png', 'jpg', 'jpeg'],
        help="Formats acceptés: PNG, JPG, JPEG",
        disabled=st.session_state.crew_running
    )
    
    if uploaded_file:
        image = Image.open(uploaded_file)
        st.image(image, caption="IRM uploadée", use_column_width=True)
        
        # Sauvegarder l'image temporairement
        if not os.path.exists("temp"):
            os.makedirs("temp")
        
        temp_path = f"temp/{uploaded_file.name}"
        image.save(temp_path)
        st.session_state.temp_image_path = temp_path
        
        st.info(f"📊 **Dimensions:** {image.size[0]}x{image.size[1]} px")
        
        if not st.session_state.crew_running and not st.session_state.agents_results:
            if st.button("🚀 Lancer l'Analyse Multi-Agents", type="primary"):
                st.session_state.crew_running = True
                st.session_state.current_agent_index = 0
                st.rerun()
    else:
        st.info("👆 Uploadez une image IRM pour commencer")
        st.markdown("""
        **Instructions:**
        1. Cliquez sur "Browse files"
        2. Sélectionnez une IRM cérébrale
        3. Lancez l'analyse multi-agents
        4. Observez chaque agent en action
        """)

with col2:
    st.markdown("### 🤖 Exécution des Agents CrewAI")
    
    if st.session_state.crew_running and st.session_state.temp_image_path:
        
        # Créer les tâches
        tasks = [
            create_classification_task(st.session_state.temp_image_path),
            create_explainability_task(st.session_state.temp_image_path),
            create_clinical_analysis_task(),
            create_recommendations_task(),
            create_report_task()
        ]
        
        # Afficher tous les agents
        for idx, agent_meta in enumerate(agents_metadata):
            agent_id = agent_meta['id']
            
            # Déterminer le statut de l'agent
            is_current = (idx == st.session_state.current_agent_index)
            is_done = agent_id in st.session_state.agents_results
            is_pending = idx > st.session_state.current_agent_index
            
            # CSS class selon le statut
            if is_current:
                card_class = "agent-running"
                status_emoji = "🔄"
                status_text = "EN COURS D'EXÉCUTION"
            elif is_done:
                card_class = "agent-done"
                status_emoji = "✅"
                status_text = "TERMINÉ"
            else:
                card_class = "agent-pending"
                status_emoji = "⏳"
                status_text = "EN ATTENTE"
            
            # Créer le container de l'agent
            with st.container():
                st.markdown(f"""
                    <div class="agent-card {card_class}">
                        <div style="display: flex; justify-content: space-between; align-items: center;">
                            <div>
                                <h3 style="margin: 0;">{agent_meta['icon']} {agent_meta['name']}</h3>
                                <p style="color: #666; margin: 5px 0;"><strong>{agent_meta['role']}</strong></p>
                                <p style="color: #888; margin: 0;">{agent_meta['description']}</p>
                            </div>
                            <div style="font-size: 32px;">{status_emoji}</div>
                        </div>
                    </div>
                """, unsafe_allow_html=True)
                
                # Si l'agent est en cours d'exécution
                if is_current:
                    with st.spinner(f"{agent_meta['icon']} {status_text}..."):
                        progress_container = st.container()
                        with progress_container:
                            progress_bar = st.progress(0)
                            status_text_elem = st.empty()
                            
                            # Simuler le travail de l'agent
                            for i in range(100):
                                time.sleep(0.03)  # Ajuster selon besoin
                                progress_bar.progress(i + 1)
                                status_text_elem.caption(f"⚙️ Traitement: {i+1}%")
                        
                        # Simuler l'exécution de la tâche CrewAI
                        # Dans une vraie implémentation, vous appelleriez:
                        # result = tasks[idx].execute()
                        
                        # Simulation de résultats
                        if agent_id == 'classifier':
                            result = {
                                'type': 'classification',
                                'prediction': 'Tumeur détectée',
                                'has_tumor': True,
                                'confidence': 94.3,
                                'tumor_prob': 94.3,
                                'no_tumor_prob': 5.7
                            }
                        elif agent_id == 'explainability':
                            result = {
                                'type': 'explainability',
                                'technique': 'Grad-CAM',
                                'regions': ['Zone frontale gauche', 'Région périventriculaire'],
                                'max_activation': 0.923
                            }
                        elif agent_id == 'clinical':
                            result = {
                                'type': 'clinical',
                                'studies_found': 5,
                                'tumor_types': ['Gliome', 'Méningiome', 'Astrocytome'],
                                'key_findings': [
                                    'Protocoles de diagnostic identifiés',
                                    'Options thérapeutiques documentées',
                                    'Facteurs pronostiques connus'
                                ]
                            }
                        elif agent_id == 'recommendations':
                            result = {
                                'type': 'recommendations',
                                'urgency': 'Élevée',
                                'treatment': 'Résection chirurgicale + Radiothérapie + Chimiothérapie',
                                'next_steps': [
                                    'IRM de contrôle avec gadolinium',
                                    'Consultation neurochirurgien urgent',
                                    'Biopsie stéréotaxique si nécessaire',
                                    'Tests neurologiques complets'
                                ]
                            }
                        elif agent_id == 'report':
                            result = {
                                'type': 'report',
                                'generated': True,
                                'timestamp': datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                                'sections': [
                                    'Résumé exécutif',
                                    'Données patient et imagerie',
                                    'Analyse IA et classification',
                                    'Explicabilité (Grad-CAM)',
                                    'Contexte clinique',
                                    'Recommandations thérapeutiques',
                                    'Références médicales'
                                ]
                            }
                        
                        st.session_state.agents_results[agent_id] = result
                        st.session_state.current_agent_index += 1
                        
                        if st.session_state.current_agent_index >= len(agents_metadata):
                            st.session_state.crew_running = False
                        
                        time.sleep(0.5)
                        st.rerun()
                
                # Si l'agent est terminé, afficher les résultats
                elif is_done:
                    result = st.session_state.agents_results[agent_id]
                    
                    with st.expander("📊 Voir les résultats détaillés", expanded=False):
                        if result['type'] == 'classification':
                            col_a, col_b, col_c = st.columns(3)
                            with col_a:
                                st.metric("Diagnostic", result['prediction'])
                            with col_b:
                                st.metric("Confiance", f"{result['confidence']:.1f}%")
                            with col_c:
                                st.metric("Statut", "🔴 Tumeur" if result['has_tumor'] else "🟢 Sain")
                            
                            st.markdown("**Probabilités:**")
                            st.progress(result['tumor_prob']/100, text=f"Tumeur: {result['tumor_prob']:.1f}%")
                            st.progress(result['no_tumor_prob']/100, text=f"Pas de tumeur: {result['no_tumor_prob']:.1f}%")
                        
                        elif result['type'] == 'explainability':
                            st.success(f"✅ Technique: **{result['technique']}**")
                            st.markdown("**Régions d'intérêt:**")
                            for region in result['regions']:
                                st.write(f"• {region}")
                            st.metric("Activation maximale", f"{result['max_activation']:.3f}")
                        
                        elif result['type'] == 'clinical':
                            st.info(f"📚 **{result['studies_found']}** études trouvées")
                            st.markdown("**Types de tumeurs possibles:**")
                            for tumor_type in result['tumor_types']:
                                st.write(f"• {tumor_type}")
                            st.markdown("**Conclusions clés:**")
                            for finding in result['key_findings']:
                                st.write(f"✓ {finding}")
                        
                        elif result['type'] == 'recommendations':
                            st.warning(f"⚠️ **Urgence:** {result['urgency']}")
                            st.markdown(f"**Traitement recommandé:**")
                            st.info(result['treatment'])
                            st.markdown("**Prochaines étapes:**")
                            for step in result['next_steps']:
                                st.write(f"→ {step}")
                        
                        elif result['type'] == 'report':
                            st.success("✅ Rapport complet généré")
                            st.write(f"**Date:** {result['timestamp']}")
                            st.markdown("**Sections incluses:**")
                            for section in result['sections']:
                                st.write(f"📄 {section}")
        
        # Message final quand tous les agents sont terminés
        if len(st.session_state.agents_results) == len(agents_metadata):
            st.balloons()
            st.success("🎉 **Analyse multi-agents terminée avec succès!**")
            
            # Bouton de téléchargement du rapport
            col_download, col_reset = st.columns(2)
            with col_download:
                st.download_button(
                    label="📥 Télécharger le Rapport Médical (PDF)",
                    data="Rapport médical complet généré par le système multi-agents...",
                    file_name=f"rapport_medical_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf",
                    mime="application/pdf",
                    type="primary"
                )
    
    elif not uploaded_file:
        st.info("👈 Uploadez une image IRM dans la colonne de gauche pour commencer")
    
    elif not st.session_state.crew_running and not st.session_state.agents_results:
        st.info("👆 Cliquez sur 'Lancer l'Analyse' pour démarrer le système multi-agents")

# Footer
st.divider()
st.markdown("""
<div style='text-align: center; color: #666; padding: 20px;'>
    <p><strong>Système Multi-Agents pour l'Analyse de Tumeurs Cérébrales</strong></p>
    <p>Développé avec CrewAI, LangChain, TensorFlow et Streamlit</p>
    <p style='font-size: 12px;'>⚠️ Cet outil est à usage de recherche uniquement. 
    Consultez toujours un professionnel de santé qualifié.</p>
</div>
""", unsafe_allow_html=True)