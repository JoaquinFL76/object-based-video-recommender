"""Ejecuta los dos niveles del bonus; preparar primero prepare_transfer.py."""

from pathlib import Path
import sys

# Añade la raíz del proyecto a la ruta de importación.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from video_recommender.transfer import train_head, evaluate_videos

if __name__ == "__main__":
    # Primero se entrena la cabeza con recortes y después se aplica a los vídeos.
    train_head()
    evaluate_videos()
