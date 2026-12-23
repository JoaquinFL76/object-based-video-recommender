"""API pública del recomendador basado en objetos.

Expone las dos redes preentrenadas: ImageClassifier (MobileNetV3, clases de ImageNet)
e InstanceSegmenter (Mask R-CNN, instancias de COCO con máscara).
"""

from .vision import ImageClassifier, InstanceSegmenter

# Nombres que se importan con «from video_recommender import *».
__all__ = ["ImageClassifier", "InstanceSegmenter"]
