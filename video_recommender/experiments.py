"""Ejecuciones aisladas, caché por vídeo y representaciones de objetos.

Una ejecución (runs/<id>) guarda su manifiesto, las predicciones por vídeo de cada red
y seis representaciones de longitud fija en features/<método>.npz. Cada vídeo procesado
deja un marcador complete.json: si el proceso se interrumpe, se reanuda sin repetirlo.
"""

from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo
import gc
import json
import time
import numpy as np
import pandas as pd
from .settings import (
    ROOT,
    SCHEMA,
    VISION_CONFIG,
    run_path,
    load_run,
    digest_file,
    digest_json,
    write_json,
)
from .vision import (
    ImageClassifier,
    InstanceSegmenter,
    frame_files,
    extract_frames,
    mobilenet_vectors,
)
from .data import build_manifest

# Seis representaciones de vídeo: cuatro de MobileNet y dos de Mask R-CNN.
METHODS = [
    "frequency",
    "confidence",
    "probabilities",
    "confidence_1fps",
    "mask_confidence",
    "mask_area",
]


def prepare(run_id="full-v2", pilot=False):
    """Prepara manifiesto y configuración de una ejecución nueva sin mezclar modos."""
    path = run_path(run_id)
    # Una ejecución existente no se rehace: sólo se comprueba que el modo coincide.
    if (path / "run.json").exists():
        _, config = load_run(run_id)
        if config["mode"] != ("pilot" if pilot else "full"):
            raise ValueError("No se puede cambiar el alcance de una ejecución existente")
        return path
    meta, duplicates = build_manifest(limit=10 if pilot else 0, minimum=10 if pilot else 100)
    path.mkdir(parents=True, exist_ok=True)
    meta.to_csv(path / "manifest.csv", index=False)
    duplicates.to_csv(path / "duplicates.csv", index=False)
    write_json(
        path / "run.json",
        dict(
            run_id=run_id,
            schema=SCHEMA,
            mode="pilot" if pilot else "full",
            created_at=datetime.now(ZoneInfo("Europe/Madrid")).isoformat(),
            seed=42,
            vision=VISION_CONFIG,
            manifest_sha256=digest_file(path / "manifest.csv"),
            # Huella del extractor: liga los vectores al código exacto que los produjo.
            extractor_sha256=digest_file(Path(__file__).with_name("vision.py")),
            evaluation_status="Retrospective comparison: the historical test was inspected in v1; selection uses validation only.",
        ),
    )
    return path


def signature(config, row, stage):
    """Liga una etapa de extracción a configuración, fuente y extractor histórico."""
    return digest_json(
        dict(
            vision=config["vision"],
            # Si cambia la configuración, el extractor o el vídeo, cambia la firma y se recalcula.
            extractor=config["extractor_sha256"],
            source=row.sha256,
            stage=stage,
        )
    )


def save_features(path, config, method, vectors, meta, labels):
    """Guarda vectores alineados al manifiesto y sus huellas de compatibilidad."""
    folder = path / "features"
    folder.mkdir(exist_ok=True)
    output = folder / (method + ".npz")
    # savez_compressed guarda varias matrices de NumPy en un único archivo comprimido .npz.
    np.savez_compressed(
        output,
        X=np.asarray(vectors, dtype=np.float32),
        video_ids=meta.video_id.to_numpy(dtype=str),
        labels=np.asarray(labels, dtype=str),
    )
    write_json(
        folder / (method + ".json"),
        dict(
            run_id=config["run_id"],
            method=method,
            manifest_sha256=config["manifest_sha256"],
            feature_sha256=digest_file(output),
            vision_signature=digest_json(config["vision"]),
            extractor_sha256=config["extractor_sha256"],
        ),
    )


def load_features(run_id="full-v2", method="confidence"):
    """Carga vectores y etiquetas verificando hashes, orden, dimensiones y valores.

    Devuelve metadatos, matriz, vocabulario y marcador; rechaza evidencia
    modificada o incompatible sin sustituirla por una caché alternativa.
    """
    path, config = load_run(run_id)
    marker = json.loads((path / "features" / (method + ".json")).read_text(encoding="utf-8"))
    feature_file = path / "features" / (method + ".npz")
    if (
        marker["run_id"] != run_id
        or marker["manifest_sha256"] != config["manifest_sha256"]
        or marker["vision_signature"] != digest_json(config["vision"])
        or marker["feature_sha256"] != digest_file(feature_file)
    ):
        raise ValueError("Características incompatibles o modificadas")
    # allow_pickle=False impide ejecutar objetos de Python incrustados en el archivo.
    with np.load(feature_file, allow_pickle=False) as saved:
        x, ids, labels = saved["X"], saved["video_ids"], saved["labels"].tolist()
    meta = pd.read_csv(path / "manifest.csv")
    if (
        x.shape != (len(meta), len(labels))
        or not np.array_equal(ids, meta.video_id.to_numpy())
        or not np.all(np.isfinite(x))
        # Los vectores son frecuencias, confianzas o áreas: nunca negativos.
        or np.any(x < 0)
    ):
        raise ValueError("Dimensiones, orden o valores de características inválidos")
    return meta, x, labels, marker


def extract_mobilenet(run_id="full-v2"):
    """Extrae o reutiliza predicciones compatibles y guarda cuatro representaciones."""
    path, config = load_run(run_id)
    meta = pd.read_csv(path / "manifest.csv")
    detector = ImageClassifier()
    all_vectors = {name: [] for name in METHODS if not name.startswith("mask_")}
    timing = []
    old_meta = (
        pd.read_csv(ROOT / "data/features/metadata.csv")
        if (ROOT / "data/features/metadata.csv").exists()
        else pd.DataFrame()
    )
    # Caché heredada de la versión 1: se reutiliza sólo si el SHA-256 del vídeo coincide.
    known_sources = old_meta.set_index("video_id").sha256.to_dict() if len(old_meta) else {}
    for number, row in enumerate(meta.itertuples(), 1):
        folder = path / "predictions/mobilenet" / row.video_id
        folder.mkdir(parents=True, exist_ok=True)
        marker_file = folder / "complete.json"
        expected = signature(config, row, "mobilenet")
        start = time.perf_counter()
        if (
            marker_file.exists()
            and (folder / "probabilities.npz").exists()
            and json.loads(marker_file.read_text())["signature"] == expected
        ):
            # Vídeo ya procesado con la misma firma: se leen sus probabilidades guardadas.
            with np.load(folder / "probabilities.npz") as saved:
                probabilities = saved["probabilities"]
            marker = json.loads(marker_file.read_text())
        else:
            legacy = ROOT / "data/frames" / row.category / row.video_id
            if known_sources.get(row.video_id) == row.sha256 and legacy.exists():
                files = frame_files(legacy)
            else:
                files = extract_frames(ROOT / row.path, path / "frames/mobilenet" / row.video_id)
            # Matriz fotogramas × 1.000 clases; argmax da la clase top-1 de cada fotograma.
            probabilities = detector.probabilities(files)
            ids = probabilities.argmax(1)
            pd.DataFrame(
                dict(
                    frame=[int(f.stem) for f in files],
                    **{"class": [detector.labels[i] for i in ids]},
                    confidence=probabilities.max(1),
                )
            ).to_csv(folder / "predictions.csv", index=False)
            np.savez_compressed(folder / "probabilities.npz", probabilities=probabilities)
            marker = dict(
                signature=expected,
                n_frames=len(files),
                seconds=time.perf_counter() - start,
                frame_folder=str(files[0].parent.relative_to(ROOT)),
            )
            write_json(marker_file, marker)
        # Un vector de longitud fija por representación, sea cual sea la duración del vídeo.
        for name, vector in mobilenet_vectors(probabilities).items():
            all_vectors[name].append(vector)
        timing.append(dict(video_id=row.video_id, **marker))
        print(f"MobileNet {number}/{len(meta)} {row.video_id}", flush=True)
    for method, values in all_vectors.items():
        save_features(path, config, method, values, meta, detector.labels)
    pd.DataFrame(timing).to_csv(path / "mobilenet_timing.csv", index=False)
    write_json(path / "mobilenet_labels.json", detector.labels)
    # Libera la red antes de cargar Mask R-CNN; gc.collect fuerza la liberación de memoria.
    del detector
    gc.collect()


def extract_masks(run_id="full-v2"):
    """Extrae instancias y agrega confianza y superficie desde máscaras reales."""
    path, config = load_run(run_id)
    meta = pd.read_csv(path / "manifest.csv")
    detector = InstanceSegmenter()
    counts, areas, timing = [], [], []
    # Primer vídeo de cada grupo de test: se guardan sus máscaras para las figuras.
    examples = set(meta.loc[meta.split == "test"].groupby(["category", "group"]).first().video_id)
    for number, row in enumerate(meta.itertuples(), 1):
        folder = path / "predictions/maskrcnn" / row.video_id
        folder.mkdir(parents=True, exist_ok=True)
        marker_file = folder / "complete.json"
        expected = signature(config, row, "maskrcnn")
        start = time.perf_counter()
        if marker_file.exists() and json.loads(marker_file.read_text())["signature"] == expected:
            with np.load(folder / "vectors.npz") as saved:
                count, area = saved["confidence"], saved["area"]
            marker = json.loads(marker_file.read_text())
        else:
            files = extract_frames(
                # Mask R-CNN usa 1 fps y 320 × 240 porque es mucho más lenta que MobileNet en CPU.
                ROOT / row.path, path / "frames/maskrcnn" / row.video_id, fps=1, size=(320, 240)
            )
            overlays = path / "mask_examples" / row.video_id if row.video_id in examples else None
            predictions, index, count, area = detector.predict_directory(files[0].parent, overlays)
            predictions.to_csv(folder / "objects.csv", index=False)
            index.to_csv(folder / "frame_index.csv", index=False)
            np.savez_compressed(folder / "vectors.npz", confidence=count, area=area)
            marker = dict(
                signature=expected,
                n_frames=len(files),
                n_objects=len(predictions),
                seconds=time.perf_counter() - start,
                frame_folder=str(files[0].parent.relative_to(ROOT)),
            )
            write_json(marker_file, marker)
        counts.append(count)
        areas.append(area)
        timing.append(dict(video_id=row.video_id, **marker))
        print(
            f'Mask R-CNN {number}/{len(meta)} {row.video_id} {marker["n_objects"]} objetos, {marker["seconds"]:.2f}s',
            flush=True,
        )
    save_features(path, config, "mask_confidence", counts, meta, detector.labels)
    save_features(path, config, "mask_area", areas, meta, detector.labels)
    pd.DataFrame(timing).to_csv(path / "maskrcnn_timing.csv", index=False)
    write_json(path / "maskrcnn_labels.json", detector.labels)


def run_extraction(run_id="full-v2", pilot=False):
    """Prepara la ejecución y completa las dos etapas sin entrenar sus CNN."""
    prepare(run_id, pilot)
    extract_mobilenet(run_id)
    extract_masks(run_id)
