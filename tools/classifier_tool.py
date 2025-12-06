from crewai.tools import tool
import tensorflow as tf
from tensorflow import keras
import numpy as np
from PIL import Image
import cv2

class VGG19Classifier:
    def __init__(self, model_path):
        self.model = keras.models.load_model(model_path)
        
    def preprocess_image(self, image_path):
        img = Image.open(image_path)
        img = img.resize((224, 224))
        img_array = np.array(img)
        
        if img_array.ndim == 2:
            img_array = np.stack([img_array] * 3, axis=-1)
        
        img_array = img_array / 255.0
        img_array = np.expand_dims(img_array, axis=0)
        
        return img_array
    
    def predict(self, image_path):
        img_array = self.preprocess_image(image_path)
        predictions = self.model.predict(img_array)
        
        has_tumor = predictions[0][0] > 0.5
        confidence = predictions[0][0] * 100 if has_tumor else (1 - predictions[0][0]) * 100
        
        return {
            'has_tumor': bool(has_tumor),
            'prediction': 'Tumeur détectée' if has_tumor else 'Pas de tumeur',
            'confidence': float(confidence),
            'tumor_probability': float(predictions[0][0] * 100),
            'no_tumor_probability': float((1 - predictions[0][0]) * 100)
        }

# Instance globale du classificateur
classifier = VGG19Classifier("models/best_modelVGG19.keras")

@tool("classify_brain_mri")
def classify_brain_mri(image_path: str) -> str:
    """
    Classify a brain MRI image to detect presence of tumor.
    Returns classification result with confidence score.
    
    Args:
        image_path: Path to the brain MRI image
    """
    result = classifier.predict(image_path)
    return f"""Classification Result:
- Status: {result['prediction']}
- Has Tumor: {result['has_tumor']}
- Confidence: {result['confidence']:.2f}%
- Tumor Probability: {result['tumor_probability']:.2f}%
- No Tumor Probability: {result['no_tumor_probability']:.2f}%
"""
