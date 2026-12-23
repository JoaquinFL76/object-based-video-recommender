"""Test externo con vídeos de Wikimedia Commons: acta previa, una predicción y validación.

Se rige por su propia acta (reports/external_test_v1/protocol.json): fuentes, licencias,
autores, segmentos, huellas y etiquetas se fijan antes de predecir y después no se ajusta
nada. external_evaluation_protocol.json es sólo la propuesta inicial; las diferencias con
ella están en external_test_v1_desviaciones.json. Las etiquetas las confirmó el autor,
no un revisor independiente.
"""

import json
import subprocess
import tempfile
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import pandas as pd
from .settings import ROOT, digest_file, load_run, write_json

# Carpeta de resultados, vídeos descargados y lista de candidatos con etiquetas confirmadas.
FOLDER = "reports/external_test_v1"
VIDEOS = ROOT / "data/external_test"
LIST = ROOT / "descargas_propuestas/videos_externos_candidatos.csv"


def freeze(run_id="full-v2"):
    """Escribe el acta con todo lo que no puede cambiar tras ver predicciones."""
    from .grouped_cv import FOLDER as CV

    path, _ = load_run(run_id)
    folder = path / FOLDER
    # Regla de parada: si el acta existe, el test ya se ejecutó y no se repite.
    if (folder / "protocol.json").exists():
        raise ValueError("El acta ya existe: el test externo se ejecuta una sola vez")
    folder.mkdir(parents=True)
    rows = pd.read_csv(LIST, dtype={"label_confirmed": str})
    if not rows.label_confirmed.eq("si").all():
        raise ValueError("Faltan etiquetas confirmadas")
    # La huella de cada vídeo descargado queda fijada en el acta antes de predecir.
    rows["sha256"] = [digest_file(VIDEOS / name) for name in rows.file_expected]
    keep = ["category", "title", "page", "license", "artist", "author", "duration", "segment_start", "segment_end",
            "file_expected", "download", "sha256"]
    rows[keep].to_csv(folder / "videos.csv", index=False)
    write_json(folder / "protocol.json", dict(
        run_id=run_id, created_at=datetime.now(timezone.utc).isoformat(), status="frozen_before_predictions",
        source="Wikimedia Commons, licencias libres; selección por reglas fijadas (descargas_propuestas/seleccionar_externos.py)",
        videos=len(rows), per_category=rows.category.value_counts().to_dict(),
        independent_authors=rows.groupby("category").author.nunique().to_dict(),
        labels="Confirmadas por el autor mirando el segmento, antes de cualquier predicción; no por un revisor independiente",
        segment_rule="10 s desde el segundo 2; vídeos de 5 a 14 s completos",
        model="Modelo final de la CLI (validación cruzada agrupada), sin cambios",
        model_sha256=digest_file(path / CV / "final_model.joblib"),
        catalogue="Los 433 vídeos de UCF101 del catálogo; los vídeos externos no se añaden",
        metrics=["exactitud y F1 macro", "matriz de confusión", "P@10 por categoría con el catálogo de 433",
                 "intervalo bootstrap por autor", "avisos de fuera de dominio"],
        stop_rule="No se ajustan modelo, umbral, inclusión ni segmentos después de ver predicciones; se informan todos los fallos",
        list_sha256=digest_file(folder / "videos.csv"),
    ))
    return folder


def vectors(rows):
    """Recorta cada segmento y calcula el vector Probabilidades 2 fps con MobileNetV3."""
    from .vision import ImageClassifier, extract_frames, mobilenet_vectors

    detector, out = ImageClassifier(), []
    for row in rows.itertuples():
        with tempfile.TemporaryDirectory() as temporary:
            clip = Path(temporary) / "segmento.mp4"
            # FFmpeg recorta el segmento fijado: -ss es el inicio, -t la duración y -an quita el audio.
            subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", str(row.segment_start), "-t",
                            str(row.segment_end - row.segment_start), "-i", str(VIDEOS / row.file_expected),
                            "-an", "-c:v", "libx264", "-preset", "veryfast", "-crf", "18", str(clip)], check=True)
            files = extract_frames(clip, Path(temporary) / "frames", fps=2)
            out.append(mobilenet_vectors(detector.probabilities(files))["probabilities"])
    return np.asarray(out, dtype=np.float32)


def author_bootstrap(rows, values, iterations=2000, seed=42):
    """IC percentil remuestreando autores dentro de cada categoría."""
    data = rows.assign(v=np.asarray(values, dtype=float))
    # Valores agrupados por categoría y autor: se remuestrean autores completos, no vídeos sueltos.
    buckets = {c: [g.v.to_numpy() for _, g in part.groupby("author")] for c, part in data.groupby("category")}
    # Generador aleatorio con semilla fija: el intervalo es reproducible.
    rng = np.random.default_rng(seed)
    estimates = [np.concatenate([b[j] for b in buckets.values() for j in rng.integers(0, len(b), len(b))]).mean()
                 for _ in range(iterations)]
    # Percentiles 2,5 y 97,5 de las 2.000 réplicas: intervalo del 95 %.
    return [float(v) for v in np.quantile(estimates, [0.025, 0.975])]


def evaluate(path, rows, x):
    """Clasifica, recomienda y avisa con el modelo final; no modifica nada."""
    from sklearn.metrics import confusion_matrix, f1_score
    from .core import neighbors
    from .experiments import load_features
    from .grouped_cv import load_final_model
    from .inference import domain_check

    bundle = load_final_model(path.name)
    model = bundle["estimator"]
    probabilities = model.predict_proba(x)
    # La clase predicha es la de mayor probabilidad de cada vídeo.
    predicted = model.classes_[probabilities.argmax(1)]
    meta, catalogue, _, _ = load_features(path.name, "probabilities")
    p10, warned, nearest = [], [], []
    for vector, row in zip(x, rows.itertuples()):
        # Diez vecinos en el catálogo de 433 vídeos; los externos no se añaden al catálogo.
        hits = neighbors(vector, catalogue, meta)
        p10.append(float(hits.category.eq(row.category).mean()))
        check = domain_check(vector, meta, catalogue, None)
        warned.append(check["outside_validation_range"])
        nearest.append(check["nearest_train_cosine"])
    detail = rows[["category", "title", "author"]].assign(
        predicted=predicted, confidence=probabilities.max(1), p10=p10, warned=warned, nearest_cosine=nearest)
    correct = detail.category.eq(detail.predicted).to_numpy()
    labels = list(model.classes_)
    summary = dict(
        videos=len(detail), accuracy=float(correct.mean()), accuracy_ci95_by_author=author_bootstrap(rows, correct),
        f1_macro=float(f1_score(detail.category, predicted, labels=labels, average="macro")),
        per_category=detail.assign(c=correct).groupby("category").c.mean().to_dict(),
        confusion_matrix=confusion_matrix(detail.category, predicted, labels=labels).tolist(), labels=labels,
        p10=float(np.mean(p10)), p10_ci95_by_author=author_bootstrap(rows, p10),
        # Referencias: P@10 esperada al azar y exactitud de predecir siempre la clase más frecuente.
        random_p10=float(np.mean([meta.category.eq(c).mean() for c in detail.category])),
        majority_accuracy=float(detail.category.eq(detail.category.mode().iloc[0]).mean()),
        domain_warnings=int(np.sum(warned)), errors=detail.loc[~correct, ["title", "category", "predicted"]].values.tolist(),
    )
    return detail, summary


def run_external_test(run_id="full-v2"):
    """Congela el acta, extrae vectores y predice una sola vez."""
    folder = freeze(run_id)
    path = folder.parents[1]
    rows = pd.read_csv(folder / "videos.csv")
    x = vectors(rows)
    # Se guardan los vectores para poder validar sin volver a procesar los vídeos.
    np.savez_compressed(folder / "features.npz", X=x, sha256=rows.sha256.to_numpy().astype(str))
    detail, summary = evaluate(path, rows, x)
    detail.to_csv(folder / "predictions.csv", index=False)
    write_json(folder / "summary.json", dict(run_id=run_id, retrospective=False, **summary))
    write_json(folder / "artifacts.json", {
        f.name: digest_file(f) for f in sorted(folder.iterdir()) if f.name not in ("artifacts.json",)
    })
    return validate_external_test(run_id)


def validate_external_test(run_id="full-v2"):
    """Comprueba el acta y compara cada predicción y métrica con las recalculadas."""
    from .contracts import require_same
    from .grouped_cv import FOLDER as CV

    path, _ = load_run(run_id)
    folder = path / FOLDER
    for name, expected in json.loads((folder / "artifacts.json").read_text(encoding="utf-8")).items():
        if digest_file(folder / name) != expected:
            raise ValueError("Artefacto del test externo modificado: " + name)
    # El acta debe seguir ligada al modelo y a la lista actuales.
    protocol = json.loads((folder / "protocol.json").read_text(encoding="utf-8"))
    if protocol["model_sha256"] != digest_file(path / CV / "final_model.joblib"):
        raise ValueError("El modelo actual no es el fijado en el acta externa")
    if protocol["list_sha256"] != digest_file(folder / "videos.csv"):
        raise ValueError("La lista de vídeos no es la fijada en el acta externa")
    rows = pd.read_csv(folder / "videos.csv")
    with np.load(folder / "features.npz", allow_pickle=False) as data:
        x = data["X"]
        if not np.array_equal(data["sha256"], rows.sha256.to_numpy()):
            raise ValueError("Vectores y vídeos desalineados")
    detail, summary = evaluate(path, rows, x)
    stored = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
    # Todas las métricas y predicciones recalculadas deben coincidir con las guardadas.
    require_same(summary, stored, "test externo")
    require_same(detail.to_dict("list"), pd.read_csv(folder / "predictions.csv").to_dict("list"), "predicciones externas")
    return {"status": "passed", **{k: stored[k] for k in ["videos", "accuracy", "accuracy_ci95_by_author", "f1_macro", "p10", "domain_warnings"]}}
