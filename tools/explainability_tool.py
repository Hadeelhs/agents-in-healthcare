from crewai.tools import tool
import tensorflow as tf
import numpy as np
import cv2
from tensorflow.keras.models import Model

@tool("generate_gradcam")
def generate_gradcam(image_path: str, model_path: str = "models/best_modelVGG19.keras") -> str:
    """
    Generate Grad-CAM visualization to explain model prediction.
    Identifies regions of interest in the brain MRI.
    
    Args:
        image_path: Path to the brain MRI image
        model_path: Path to the trained model
    """
    from PIL import Image
    
    # Charger le modèle
    model = tf.keras.models.load_model(model_path)
    
    # Prétraiter l'image
    img = Image.open(image_path)
    img = img.resize((224, 224))
    img_array = np.array(img)
    
    if img_array.ndim == 2:
        img_array = np.stack([img_array] * 3, axis=-1)
    
    img_array = img_array / 255.0
    img_array = np.expand_dims(img_array, axis=0)
    
    # Trouver la dernière couche de convolution
    conv_layers = [layer.name for layer in model.layers if 'conv' in layer.name.lower()]
    last_conv_layer = conv_layers[-1]
    
    # Créer le modèle Grad-CAM
    grad_model = Model(
        inputs=model.input,
        outputs=[model.get_layer(last_conv_layer).output, model.output]
    )
    
    with tf.GradientTape() as tape:
        conv_outputs, predictions = grad_model(img_array)
        class_channel = predictions[:, 0]
    
    grads = tape.gradient(class_channel, conv_outputs)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
    
    conv_outputs = conv_outputs[0]
    heatmap = conv_outputs @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)
    heatmap = tf.maximum(heatmap, 0) / tf.math.reduce_max(heatmap)
    heatmap = heatmap.numpy()
    
    # Analyser les régions importantes
    threshold = np.percentile(heatmap, 80)
    important_regions = np.where(heatmap > threshold)
    
    # Description des régions
    regions = []
    if len(important_regions[0]) > 0:
        avg_row = np.mean(important_regions[0])
        avg_col = np.mean(important_regions[1])
        
        vertical = "supérieure" if avg_row < heatmap.shape[0]/3 else "centrale" if avg_row < 2*heatmap.shape[0]/3 else "inférieure"
        horizontal = "gauche" if avg_col < heatmap.shape[1]/3 else "centrale" if avg_col < 2*heatmap.shape[1]/3 else "droite"
        
        regions.append(f"Zone {vertical} {horizontal}")
    
    return f"""Grad-CAM Analysis:
- Technique: Grad-CAM (Gradient-weighted Class Activation Mapping)
- Last Conv Layer: {last_conv_layer}
- Regions of Interest: {', '.join(regions) if regions else 'Diffuse'}
- Max Activation: {float(np.max(heatmap)):.3f}
- Interpretation: {"Zones suspectes identifiées" if regions else "Pas de zone focale identifiée"}
"""
