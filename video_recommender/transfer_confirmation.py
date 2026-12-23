"""Test de confirmación de la cabeza del bonus con 200 recortes COCO nuevos.

La cabeza, el extractor y la regla de recorte no cambian. Las imágenes proceden de
train2017, así que no comparten fuente con los 256 recortes de val2017 usados para
entrenar, validar y probar. La selección se fijó antes de descargar y de predecir.
"""

import hashlib
import json
import subprocess
import zipfile
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import confusion_matrix, f1_score
from .settings import ROOT, digest_file, load_run, write_json

FOLDER = "reports/transfer_confirmation_v1"
IMAGES = ROOT / "data/transfer_coco_confirmacion"
# Identificadores de COCO de los cuatro objetos, 50 recortes por objeto y sal del sorteo.
CLASSES = {"person": 1, "bicycle": 2, "boat": 9, "horse": 18}
PER_CLASS = 50
SALT = "confirmacion-2026"


def wilson(correct, total, z=1.959964):
    """Intervalo de Wilson al 95 % para una proporción de aciertos."""
    p = correct / total
    # Fórmula de Wilson: más fiable que p ± z·√(p(1−p)/n) con muestras pequeñas.
    centre = (p + z * z / (2 * total)) / (1 + z * z / total)
    margin = z * np.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / (1 + z * z / total)
    return [float(centre - margin), float(centre + margin)]


def select(annotations_zip):
    """Misma elegibilidad que el bonus; orden por SHA-256 con una sal propia de esta confirmación."""
    # Se leen las anotaciones de COCO directamente desde el ZIP oficial.
    data = json.loads(zipfile.ZipFile(annotations_zip).read("annotations/instances_train2017.json"))
    images = {i["id"]: i for i in data["images"]}
    licenses = {i["id"]: i["name"] for i in data["licenses"]}
    rows, used = [], set()
    for label in ["boat", "horse", "bicycle", "person"]:
        candidates = {}
        for a in data["annotations"]:
            # Se excluyen anotaciones de multitudes y las imágenes ya usadas por otro objeto.
            if a["category_id"] != CLASSES[label] or a["iscrowd"] or a["image_id"] in used:
                continue
            image = images[a["image_id"]]
            x, y, w, h = a["bbox"]
            # Mismo filtro que el bonus: lado mínimo de 40 píxeles y al menos el 2 % de la imagen.
            if min(w, h) < 40 or w * h < 0.02 * image["width"] * image["height"]:
                continue
            best = candidates.get(a["image_id"])
            if best is None or w * h > best["bbox"][2] * best["bbox"][3]:
                candidates[a["image_id"]] = a
        # Orden pseudoaleatorio pero reproducible: el SHA-256 de la sal, el objeto y la imagen.
        order = sorted(candidates, key=lambda k: hashlib.sha256(f"{SALT}:{label}:{k}".encode()).hexdigest())
        for key in order[:PER_CLASS]:
            used.add(key)
            image, a = images[key], candidates[key]
            rows.append(dict(label=label, image_id=key, annotation_id=a["id"], file_name=image["file_name"],
                             url="https://s3.amazonaws.com/images.cocodataset.org/train2017/" + image["file_name"],
                             bbox=json.dumps([round(v, 1) for v in a["bbox"]]), license=licenses[image["license"]]))
    return pd.DataFrame(rows)


def crop(row):
    """Aplica la misma regla de recorte que el bonus original."""
    x, y, w, h = json.loads(row.bbox)
    target = IMAGES / "crops" / f"crop_{row.annotation_id}.jpg"
    target.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(IMAGES / row.file_name) as image:
        # crop recibe (izquierda, arriba, derecha, abajo); se redondea hacia fuera la caja de COCO.
        image.convert("RGB").crop((int(x), int(y), int(x + w + 0.999), int(y + h + 0.999))).save(target, quality=95)
    return target


def head(path):
    """Carga la cabeza guardada del bonus, comprobando su huella."""
    import torch

    result = json.loads((path / "transfer/results.json").read_text(encoding="utf-8"))
    if digest_file(path / "transfer/head.pt") != result["head_sha256"]:
        raise ValueError("La cabeza entrenada ha cambiado")
    layer = torch.nn.Linear(960, 4)
    # weights_only=True carga sólo tensores: no ejecuta código guardado en el archivo.
    layer.load_state_dict(torch.load(path / "transfer/head.pt", map_location="cpu", weights_only=True))
    return layer.eval(), torch


def score(path, features, labels):
    """Predice con la cabeza guardada y resume exactitud, F1, intervalo y confusión."""
    from .transfer import LABELS

    layer, torch = head(path)
    with torch.inference_mode():
        # softmax convierte los cuatro logits en probabilidades que suman 1.
        probabilities = layer(torch.from_numpy(features)).softmax(1).numpy()
    predicted = np.array(LABELS)[probabilities.argmax(1)]
    correct = int((predicted == labels).sum())
    summary = dict(
        crops=len(labels), correct=correct, accuracy=correct / len(labels), accuracy_wilson95=wilson(correct, len(labels)),
        f1_macro=float(f1_score(labels, predicted, labels=LABELS, average="macro")),
        per_class={c: float((predicted[labels == c] == c).mean()) for c in LABELS},
        confusion_matrix=confusion_matrix(labels, predicted, labels=LABELS).tolist(), labels=LABELS,
    )
    return predicted, probabilities, summary


def run_confirmation(run_id="full-v2"):
    """Descarga lo que falte, recorta, extrae vectores congelados y puntúa una sola vez."""
    from .transfer import TransferClassifier

    path, _ = load_run(run_id)
    folder = path / FOLDER
    folder.mkdir(parents=True, exist_ok=True)
    selection = select(ROOT / "data/transfer_coco/annotations_trainval2017.zip")
    previous = json.loads((path / "transfer/dataset.json").read_text(encoding="utf-8"))["rows"]
    if set(selection.image_id) & {r["image_id"] for r in previous}:
        raise ValueError("La confirmación repite una imagen del bonus")
    IMAGES.mkdir(parents=True, exist_ok=True)
    for row in selection.itertuples():
        if not (IMAGES / row.file_name).is_file():
            # curl descarga cada imagen que falte; -f hace fallar la orden ante un error HTTP.
            subprocess.run(["curl", "-sfS", "--max-time", "120", "-o", str(IMAGES / row.file_name), row.url], check=True)
    selection["source_sha256"] = [digest_file(IMAGES / name) for name in selection.file_name]
    if set(selection.source_sha256) & {r["source_sha256"] for r in previous} or selection.source_sha256.duplicated().any():
        raise ValueError("Imagen duplicada respecto al bonus o dentro de la confirmación")
    files = [crop(row) for row in selection.itertuples()]
    classifier = TransferClassifier(run_id)
    from .transfer import embeddings

    # Vectores de 960 valores del extractor congelado; la cabeza no se reentrena.
    features = embeddings(files, classifier.encoder, classifier.transform, classifier.device, classifier.torch)
    labels = selection.label.to_numpy()
    predicted, probabilities, summary = score(path, features, labels)
    selection.to_csv(folder / "selection.csv", index=False)
    np.savez_compressed(folder / "features.npz", X=features, annotation_id=selection.annotation_id.to_numpy())
    selection[["annotation_id", "label"]].assign(predicted=predicted, confidence=probabilities.max(1)).to_csv(
        folder / "predictions.csv", index=False)
    historical = json.loads((path / "transfer/results.json").read_text(encoding="utf-8"))["metrics"]["test"]
    write_json(folder / "summary.json", dict(
        run_id=run_id, source="COCO train2017, imágenes no usadas en el bonus", selection_salt=SALT,
        selected_before_download=True, head_retrained=False, **summary,
        historical_test=dict(crops=historical["n"], accuracy=historical["accuracy"],
                             accuracy_wilson95=wilson(round(historical["accuracy"] * historical["n"]), historical["n"])),
        limitation="Los recortes centran el objeto; no miden el salto a escenas de vídeo. Mask R-CNN se entrenó con COCO train2017, pero ni MobileNet ni la cabeza.",
    ))
    write_json(folder / "artifacts.json", {
        f.name: digest_file(f) for f in sorted(folder.iterdir()) if f.name != "artifacts.json"
    })
    return validate_confirmation(run_id)


def validate_confirmation(run_id="full-v2"):
    """Comprueba huellas y compara cada predicción y métrica con las recalculadas, sin imágenes."""
    from .contracts import require_same

    path, _ = load_run(run_id)
    folder = path / FOLDER
    for name, expected in json.loads((folder / "artifacts.json").read_text(encoding="utf-8")).items():
        if digest_file(folder / name) != expected:
            raise ValueError("Artefacto de la confirmación modificado: " + name)
    selection = pd.read_csv(folder / "selection.csv")
    previous = json.loads((path / "transfer/dataset.json").read_text(encoding="utf-8"))["rows"]
    if set(selection.image_id) & {r["image_id"] for r in previous}:
        raise ValueError("La confirmación repite una imagen del bonus")
    with np.load(folder / "features.npz", allow_pickle=False) as data:
        features = data["X"]
        if not np.array_equal(data["annotation_id"], selection.annotation_id.to_numpy()):
            raise ValueError("Vectores y selección desalineados")
    predicted, probabilities, summary = score(path, features, selection.label.to_numpy())
    stored = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
    saved = pd.read_csv(folder / "predictions.csv")
    require_same(summary, stored, "confirmación")
    expected = selection[["annotation_id", "label"]].assign(predicted=predicted, confidence=probabilities.max(1))
    require_same(expected.to_dict("list"), saved.to_dict("list"), "predicciones de la confirmación")
    historical = json.loads((path / "transfer/results.json").read_text(encoding="utf-8"))["metrics"]["test"]
    require_same(dict(crops=historical["n"], accuracy=historical["accuracy"],
                      accuracy_wilson95=wilson(round(historical["accuracy"] * historical["n"]), historical["n"])),
                 stored["historical_test"], "test original")
    return {"status": "passed", **{k: stored[k] for k in ["crops", "correct", "accuracy", "accuracy_wilson95", "f1_macro"]}}
