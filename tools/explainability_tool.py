# tools/explainability_tool.py - VERSION SIMPLIFIÉE
from crewai.tools import tool
import tensorflow as tf
from tensorflow.keras.models import Model
import numpy as np
import cv2
from PIL import Image
import os
from datetime import datetime

@tool("generate_gradcam")
def generate_gradcam(image_path: str) -> str:
    """
    Génère une carte d'activation Grad-CAM pour expliquer la décision du modèle VGG19.
    L'image résultante est sauvegardée dans le dossier temp/ avec superposition heatmap.

    Args:
        image_path (str): Chemin complet vers l'image IRM à analyser

    Returns:
        str: Résumé textuel avec localisation, niveau d'activation et chemin de l'image Grad-CAM
    """
    model_path = "models/best_modelVGG19.keras"
    if not os.path.exists(model_path):
        return "ERREUR: Modèle VGG19 manquant à models/best_modelVGG19.keras"
    if not os.path.exists(image_path):
        return f"ERREUR: Image introuvable → {image_path}"

    try:
        # Charger le modèle
        model = tf.keras.models.load_model(model_path)
        
        # Charger et prétraiter l'image
        img = Image.open(image_path).convert("RGB")
        img_resized = img.resize((224, 224))
        img_array = np.array(img_resized) / 255.0
        input_img = np.expand_dims(img_array, axis=0)

        # Nom de la dernière couche convolutionnelle (VGG19)
        layer_name = 'block5_conv4'
        
        # Créer le modèle Grad-CAM
        grad_model = Model(
            inputs=model.inputs,
            outputs=[model.get_layer(layer_name).output, model.output]
        )

        # Calculer le gradient
        with tf.GradientTape() as tape:
            conv_outputs, predictions = grad_model(input_img)
            # Convertir predictions en tensor si c'est une liste
            if isinstance(predictions, list):
                predictions = predictions[0]
            # Pour une classification binaire, prendre la première sortie
            loss = predictions[:, 0]

        # Obtenir les gradients
        grads = tape.gradient(loss, conv_outputs)
        
        # Vérifier que les gradients existent
        if grads is None:
            return "ERREUR: Impossible de calculer les gradients (la couche n'est pas connectée à la sortie)"
        
        # Pooling des gradients
        pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))

        # Générer la heatmap
        conv_outputs = conv_outputs[0]
        heatmap = conv_outputs @ pooled_grads[..., tf.newaxis]
        heatmap = tf.squeeze(heatmap)
        heatmap = np.maximum(heatmap, 0)
        heatmap /= tf.reduce_max(heatmap) + 1e-8
        heatmap = cv2.resize(heatmap.numpy(), (224, 224))

        # Appliquer la colormap
        heatmap_color = cv2.applyColorMap(np.uint8(255 * heatmap), cv2.COLORMAP_JET)
        
        # Superposer sur l'image originale
        orig_img = np.uint8(255 * img_array)
        superimposed_img = cv2.addWeighted(orig_img, 0.6, heatmap_color, 0.4, 0)

        # Sauvegarder l'image
        os.makedirs("temp", exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        base_name = os.path.splitext(os.path.basename(image_path))[0]
        output_path = f"temp/gradcam_{base_name}_{timestamp}.jpg"
        
        success = cv2.imwrite(output_path, cv2.cvtColor(superimposed_img, cv2.COLOR_RGB2BGR))
        
        if not success or not os.path.exists(output_path):
            return f"ERREUR: Impossible de créer l'image Grad-CAM à {output_path}"
        
        print(f"✅ Image Grad-CAM sauvegardée: {output_path}")

        # Analyser la localisation
        y, x = np.unravel_index(np.argmax(heatmap), heatmap.shape)
        v = "supérieure" if y < 75 else "moyenne" if y < 150 else "inférieure"
        h = "gauche" if x < 75 else "centrale" if x < 150 else "droite"
        localisation = f"Zone {v} {h}"

        niveau_val = np.max(heatmap) * 255
        niveau = "très forte" if niveau_val > 200 else "forte" if niveau_val > 130 else "modérée"

        # Retourner le résultat
        result = f"""=== GRAD-CAM GÉNÉRÉ AVEC SUCCÈS ===
Localisation: {localisation}
Activation: {niveau} (valeur: {niveau_val:.0f}/255)
Chemin_Image: {output_path}
Couche_Analysée: {layer_name}
Statut: SUCCESS
===================================="""
        
        print(result)
        return result

    except Exception as e:
        import traceback
        error_msg = f"""ERREUR Grad-CAM: {str(e)}

TRACEBACK COMPLET:
{traceback.format_exc()}"""
        print(error_msg)
        return error_msg
    
@tool("generate_integrated_gradients")
def generate_integrated_gradients(image_path: str) -> str:
    """
    Génère une carte d'attribution Integrated Gradients (IG)
    pour expliquer la prédiction du modèle VGG19.

    Args:
        image_path (str): chemin vers l'image IRM

    Returns:
        str: Résumé textuel + chemin de l'image IG générée
    """

    model_path = "models/best_modelVGG19.keras"

    # -------------------------
    # Vérifications
    # -------------------------
    if not os.path.exists(model_path):
        return "ERREUR: Modèle introuvable dans models/best_modelVGG19.keras"

    if not os.path.exists(image_path):
        return f"ERREUR: Image introuvable → {image_path}"

    try:
        # -------------------------
        # Chargement modèle & image
        # -------------------------
        model = tf.keras.models.load_model(model_path)

        img = Image.open(image_path).convert("RGB")
        img_resized = img.resize((224, 224))
        img_array = np.array(img_resized) / 255.0
        input_img = np.expand_dims(img_array, axis=0).astype(np.float32)

        # -------------------------
        # Préparer baseline
        # -------------------------
        baseline = np.zeros_like(input_img, dtype=np.float32)

        # -------------------------
        # Prédiction → déduire index de classe
        # -------------------------
        preds = model.predict(input_img)
        preds = np.array(preds)

        if preds.ndim == 2 and preds.shape[1] == 1:
            class_index = 0
        else:
            class_index = int(np.argmax(preds[0]))

        # -------------------------
        # Integrated Gradients
        # -------------------------
        steps = 50
        interpolated_inputs = [
            baseline + (float(i) / steps) * (input_img - baseline)
            for i in range(steps + 1)
        ]

        total_gradients = np.zeros_like(input_img, dtype=np.float32)

        for interpolated in interpolated_inputs:
            with tf.GradientTape() as tape:
                tape.watch(interpolated)
                prediction = model(interpolated)[:, class_index]

            grads = tape.gradient(prediction, interpolated)

            if grads is None:
                return "ERREUR: Impossible de calculer les gradients pour Integrated Gradients."

            total_gradients += grads.numpy()

        avg_gradients = total_gradients / steps
        integrated_gradients = (input_img - baseline) * avg_gradients

        # -------------------------
        # Traitement heatmap
        # -------------------------
        heatmap = np.mean(np.abs(integrated_gradients[0]), axis=-1)
        max_val = np.max(heatmap) + 1e-8
        heatmap = heatmap / max_val
        heatmap = cv2.resize(heatmap, (224, 224))

        heatmap_color = cv2.applyColorMap(np.uint8(255 * heatmap), cv2.COLORMAP_JET)
        orig_img = np.uint8(img_array * 255)
        superimposed_img = cv2.addWeighted(orig_img, 0.6, heatmap_color, 0.4, 0)

        # -------------------------
        # Sauvegarde
        # -------------------------
        os.makedirs("temp", exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        name = os.path.splitext(os.path.basename(image_path))[0]
        output_path = f"temp/integrated_gradients_{name}_{timestamp}.jpg"

        cv2.imwrite(output_path, cv2.cvtColor(superimposed_img, cv2.COLOR_RGB2BGR))

        # -------------------------
        # Analyse localisation
        # -------------------------
        y, x = np.unravel_index(np.argmax(heatmap), heatmap.shape)

        v = "supérieure" if y < 75 else "moyenne" if y < 150 else "inférieure"
        h = "gauche" if x < 75 else "centrale" if x < 150 else "droite"
        localisation = f"Zone {v} {h}"

        activation_score = np.max(heatmap) * 255
        niveau = (
            "très forte" if activation_score > 200 else
            "forte" if activation_score > 130 else
            "modérée"
        )

        # -------------------------
        # Résultat final
        # -------------------------
        return f"""
=== INTEGRATED GRADIENTS GÉNÉRÉ AVEC SUCCÈS ===
Classe ciblée: {class_index}
Localisation: {localisation}
Activation: {niveau} ({activation_score:.0f}/255)
Méthode: Integrated Gradients (50 steps)
Chemin_Image: {output_path}
Statut: SUCCESS
===============================================
"""

    except Exception as e:
        return f"ERREUR Integrated Gradients: {str(e)}"