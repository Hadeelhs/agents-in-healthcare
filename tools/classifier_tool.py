# tools/classifier_tool.py
from crewai.tools import tool
import tensorflow as tf
import numpy as np
from PIL import Image
import os

MODEL_PATH = "models/best_modelVGG19.keras"
classifier = None

if os.path.exists(MODEL_PATH):
    try:
        print(f"[INFO] Chargement du modèle VGG19 depuis {MODEL_PATH}...")
        classifier = tf.keras.models.load_model(MODEL_PATH)
        print("Modèle chargé avec succès")
    except Exception as e:
        print(f"Erreur chargement modèle : {e}")
else:
    print(f"MODÈLE MANQUANT : {MODEL_PATH}")

def preprocess_image(image_path: str):
    img = Image.open(image_path).convert("RGB")
    img = img.resize((224, 224))
    arr = np.array(img) / 255.0
    return np.expand_dims(arr, axis=0)

@tool("classify_brain_mri")
def classify_brain_mri(image_path: str) -> str:
    """
    Classifie une image IRM cérébrale pour détecter la présence d'une tumeur à l'aide d'un modèle VGG19 entraîné.

    Args:
        image_path (str): Chemin vers l'image IRM (PNG, JPG ou JPEG)

    Returns:
        str: Résultat formaté avec diagnostic, confiance et probabilité de tumeur
    """
    if not os.path.exists(image_path):
        return f"ERREUR: Image introuvable → {image_path}"

    if classifier is None:
        return ("ERREUR: Modèle VGG19 non chargé. Placez 'best_modelVGG19.keras' dans le dossier 'models/'")

    try:
        img_array = preprocess_image(image_path)
        pred = float(classifier.predict(img_array, verbose=0)[0][0])
        has_tumor = pred > 0.5
        status = "Tumeur détectée" if has_tumor else "Aucune tumeur détectée"
        confidence = pred * 100 if has_tumor else (1 - pred) * 100

        return f"""Diagnostic: {status}
Confiance: {confidence:.1f}%
Probabilité tumeur: {pred * 100:.1f}%"""

    except Exception as e:
        return f"ERREUR prédiction: {str(e)}"