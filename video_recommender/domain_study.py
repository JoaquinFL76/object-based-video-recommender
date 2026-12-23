"""Evaluación del aviso de fuera de dominio con vídeos de clases ajenas.

El aviso salta cuando el vecino de entrenamiento más próximo de una consulta tiene un
coseno menor que el mínimo observado en validación. Aquí se mide con 30 clips de tres
clases de UCF101 que no están en el catálogo, sin ajustar el umbral.
"""

import json
import numpy as np
import pandas as pd
from .event_study import reviewed_links
from .experiments import load_features
from .grouped_cv import load_final_model
from .inference import domain_check, related_catalogue
from .settings import digest_file, load_run, write_json

# Carpeta de resultados del estudio.
FOLDER = "reports/domain_warning_v1"
# Kayaking comparte agua y embarcación con Rowing: es el negativo difícil.
CLASSES = ("Kayaking", "SkateBoarding", "PlayingGuitar")
# Un clip (c01) de cada uno de los diez primeros grupos de cada clase ajena.
GROUPS = range(1, 11)


def evaluate(run_id="full-v2"):
    """Aplica el aviso vigente a los negativos y al test histórico; no ajusta el umbral."""
    path, _ = load_run(run_id)
    folder = path / FOLDER
    meta, x, _, _ = load_features(run_id, "probabilities")
    # Une las fuentes relacionadas revisadas para aplicar las mismas exclusiones que la CLI.
    meta = related_catalogue(meta, [row["groups"] for row in reviewed_links(path)])
    negatives = pd.read_csv(folder / "negatives.csv")
    with np.load(folder / "negatives.npz", allow_pickle=False) as data:
        vectors = data["X"]
    model = load_final_model(run_id)["estimator"]
    # domain_check compara cada vector con el catálogo de entrenamiento y decide si avisa.
    checks = [domain_check(vector, meta, x, None) for vector in vectors]
    probabilities = model.predict_proba(vectors)
    detail = negatives.assign(
        nearest_cosine=[c["nearest_train_cosine"] for c in checks],
        warned=[c["outside_validation_range"] for c in checks],
        predicted=model.classes_[probabilities.argmax(1)],
        max_probability=probabilities.max(1),
    )
    # Falsas alarmas: avisos en los vídeos de test, que sí pertenecen al dominio.
    test = np.flatnonzero(meta.split.eq("test").to_numpy())
    alarms = sum(domain_check(x[i], meta, x, meta.group.iloc[i])["outside_validation_range"] for i in test)
    # agg con tuplas (columna, función) crea varias columnas resumen a la vez.
    by_class = detail.groupby("category", sort=False).agg(
        videos=("warned", "size"), warned=("warned", "sum"),
        median_cosine=("nearest_cosine", "median"), median_max_probability=("max_probability", "median"),
    ).reset_index()
    summary = dict(
        run_id=run_id, threshold=checks[0]["validation_minimum_cosine"],
        threshold_fixed_before_download=True, negatives=len(detail), warned=int(detail.warned.sum()),
        test_videos=len(test), test_false_alarms=int(alarms),
        median_max_probability=float(detail.max_probability.median()),
    )
    return detail, by_class, summary


def prepare_negatives(run_id="full-v2"):
    """Extrae los vectores de los 30 clips ajenos descargados en data/external_negatives."""
    import tempfile
    from pathlib import Path
    from .settings import ROOT
    from .vision import ImageClassifier, extract_frames, mobilenet_vectors

    path, _ = load_run(run_id)
    folder = path / FOLDER
    folder.mkdir(parents=True, exist_ok=True)
    detector, rows, vectors = ImageClassifier(), [], []
    for category in CLASSES:
        for group in GROUPS:
            video = ROOT / "data/external_negatives" / f"v_{category}_g{group:02d}_c01.avi"
            # Los fotogramas se extraen en una carpeta temporal que se borra al terminar.
            with tempfile.TemporaryDirectory() as temporary:
                files = extract_frames(video, Path(temporary) / "frames", fps=2)
                vectors.append(mobilenet_vectors(detector.probabilities(files))["probabilities"])
            rows.append(dict(video_id=video.stem, category=category, frames=len(files), sha256=digest_file(video)))
    pd.DataFrame(rows).to_csv(folder / "negatives.csv", index=False)
    np.savez_compressed(folder / "negatives.npz", X=np.asarray(vectors))


def run_domain_study(run_id="full-v2"):
    """Guarda el detalle, el resumen por clase y las huellas."""
    path, _ = load_run(run_id)
    folder = path / FOLDER
    detail, by_class, summary = evaluate(run_id)
    detail.to_csv(folder / "detail.csv", index=False)
    by_class.to_csv(folder / "by_class.csv", index=False)
    write_json(folder / "summary.json", summary)
    write_json(folder / "artifacts.json", {
        f.name: digest_file(f) for f in sorted(folder.iterdir()) if f.name != "artifacts.json"
    })
    return summary


def validate_domain_study(run_id="full-v2"):
    """Comprueba huellas y recalcula el resumen desde los vectores guardados."""
    path, _ = load_run(run_id)
    folder = path / FOLDER
    for name, expected in json.loads((folder / "artifacts.json").read_text(encoding="utf-8")).items():
        if digest_file(folder / name) != expected:
            raise ValueError("Artefacto del estudio de dominio modificado: " + name)
    _, _, summary = evaluate(run_id)
    stored = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
    for key in ["negatives", "warned", "test_videos", "test_false_alarms"]:
        if summary[key] != stored[key]:
            raise ValueError("El estudio de dominio no se reproduce: " + key)
    return {"status": "passed", **stored}
