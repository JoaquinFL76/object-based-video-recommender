"""Configuración explícita y artefactos ligados a una ejecución.

Cada ejecución vive en runs/<id> con su run.json. Las funciones de este módulo resuelven
esa carpeta, calculan huellas SHA-256 y rechazan artefactos que no correspondan a ella.
"""

from pathlib import Path
import hashlib
import json
import os
import re

# Carpeta raíz del proyecto: la que contiene el paquete video_recommender.
ROOT = Path(__file__).resolve().parents[1]
# Versión del formato de artefactos; una ejecución con otra versión se rechaza.
SCHEMA = "objects-v2.1"
# Categorías de UCF101 en el orden fijo que usan modelos, tablas y figuras.
CATEGORIES = ["Biking", "HorseRiding", "Rowing"]
# Configuración de visión: pesos, fps, tamaños y umbrales de MobileNet y Mask R-CNN.
VISION_CONFIG = dict(
    schema=SCHEMA,
    mobilenet_weights="IMAGENET1K_V2",
    mobilenet_fps=2,
    mobilenet_size=224,
    mask_weights="COCO_V1",
    mask_fps=1,
    mask_size=[320, 240],
    mask_min_size=240,
    mask_max_size=320,
    score_threshold=0.5,
    mask_threshold=0.5,
    detections_per_image=30,
    rpn_pre_nms=300,
    rpn_post_nms=100,
)


def digest_file(path):
    """Calcula SHA256 en bloques sin cargar el archivo completo en memoria."""
    h = hashlib.sha256()
    with Path(path).open("rb") as source:
        # iter con un valor centinela lee bloques de 1 MiB hasta llegar al final (b"").
        for block in iter(lambda: source.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def digest_json(value):
    """Obtiene una huella reproducible de una estructura serializable a JSON."""
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def write_json(path, value):
    """Publica JSON UTF-8 mediante sustitución de un archivo temporal hermano."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # Se escribe primero un temporal y después se renombra: un corte no deja un JSON a medias.
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(temporary, path)


def run_path(run_id="full-v2"):
    """Resuelve una ejecución bajo runs; rechaza identificadores con rutas."""
    # Sólo letras, cifras, guiones y guiones bajos: impide rutas como «../otra».
    if not re.fullmatch(r"[a-zA-Z0-9_-]+", run_id):
        raise ValueError("Identificador de ejecución inválido")
    return ROOT / "runs" / run_id


def load_run(run_id="full-v2"):
    """Carga y valida configuración, manifiesto y procedencia del extractor."""
    path = run_path(run_id)
    config = json.loads((path / "run.json").read_text(encoding="utf-8"))
    if (
        config["run_id"] != run_id
        or config["vision"] != VISION_CONFIG
        or config.get("schema") != SCHEMA
    ):
        raise ValueError("Configuración incompatible: crear una ejecución nueva")
    if config["manifest_sha256"] != digest_file(path / "manifest.csv"):
        raise ValueError("El manifiesto no coincide con esta ejecución")
    # Importación local para evitar una importación circular con source_provenance.
    from .source_provenance import verify_source

    # El extractor actual debe ser el que produjo los vectores, o una revisión registrada.
    verify_source("vision.py", config["extractor_sha256"])
    return path, config


def checked_json(path, run_id):
    """Lee un artefacto JSON y rechaza identificadores de otra ejecución."""
    obj = json.loads(Path(path).read_text(encoding="utf-8"))
    if obj["run_id"] != run_id:
        raise ValueError("Artefacto de otra ejecución")
    return obj
