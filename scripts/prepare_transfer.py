"""Construye un subconjunto de objetos COCO con etiquetas humanas y fuentes únicas."""

from pathlib import Path
import sys
import json
import hashlib
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
import pandas as pd
from PIL import Image

# Añade la raíz del proyecto a la ruta de importación.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from video_recommender.settings import ROOT, write_json, digest_file

CLASSES = {"person": 1, "bicycle": 2, "boat": 9, "horse": 18}


def download(url, target):
    """Descarga un archivo de COCO si no existe; escribe a .part y renombra al terminar."""
    # Bucket S3 oficial de COCO, con el punto de acceso por ruta que tiene un certificado TLS válido.
    url = url.replace(
        "https://images.cocodataset.org/", "https://s3.amazonaws.com/images.cocodataset.org/"
    )
    target = Path(target)
    if target.exists():
        return target
    temporary = target.with_suffix(target.suffix + ".part")
    # User-Agent propio y honesto del proyecto; urlopen abre la conexión con un límite de 120 s.
    request = urllib.request.Request(
        url, headers={"User-Agent": "MasterDeepLearningAcademicProject/1.0"}
    )
    with urllib.request.urlopen(request, timeout=120) as response, temporary.open("wb") as output:
        import shutil

        # copyfileobj copia la respuesta al disco por bloques.
        shutil.copyfileobj(response, output)
    temporary.replace(target)
    return target


def main():
    """Fija el protocolo, elige 64 recortes por objeto y guarda dataset.json con sus huellas."""
    folder = ROOT / "runs/full-v2/transfer"
    folder.mkdir(exist_ok=True)
    raw = ROOT / "data/transfer_coco"
    raw.mkdir(exist_ok=True)
    # Protocolo escrito antes de descargar: semilla, clases, reparto 40/12/12 y entrenamiento.
    protocol = dict(
        seed=42,
        classes=CLASSES,
        per_class=64,
        split_counts=[40, 12, 12],
        source="COCO 2017 validation, curated object crops; not original photographs",
        selection="One largest eligible annotation per source image; globally unique image IDs; SHA256 order seed 42",
        eligibility="noncrowd, bbox sides >=40px, bbox area >=2% image",
        optimizer="Adam lr=0.003 weight_decay=0.0001; full batch; 60 epochs",
        head="Linear(960,4); ImageNet MobileNetV3-Large V2 features frozen and eval",
        checkpoint="minimum validation cross entropy; first epoch wins ties; no test selection",
        video_evaluation="Exploratory four-object mean-probability vectors on historical UCF split; C by validation, no replacement of historical winner",
        limitations="Crops are object-centered; video frames have multiple objects and domain shift. No claim of independent pretraining provenance.",
    )
    if (folder / "protocol.json").exists():
        if json.loads((folder / "protocol.json").read_text(encoding="utf-8")) != protocol:
            if (folder / "dataset.json").exists() or (folder / "results.json").exists():
                raise ValueError("Protocolo existente diferente tras preparar o entrenar")
            write_json(
                folder / "protocol_before_feasibility.json",
                json.loads((folder / "protocol.json").read_text(encoding="utf-8")),
            )
            write_json(folder / "protocol.json", protocol)
    else:
        write_json(folder / "protocol.json", protocol)
    annotations = raw / "instances_val2017.json"
    if not annotations.exists():
        archive = download(
            "https://images.cocodataset.org/annotations/annotations_trainval2017.zip",
            raw / "annotations_trainval2017.zip",
        )
        # Del ZIP de anotaciones sólo se extrae el archivo de validación 2017.
        with zipfile.ZipFile(archive) as saved:
            annotations.write_bytes(saved.read("annotations/instances_val2017.json"))
    data = json.loads(annotations.read_text(encoding="utf-8"))
    images = {i["id"]: i for i in data["images"]}
    licenses = {i["id"]: i for i in data["licenses"]}
    chosen = []
    used = set()
    # Primero las clases más escasas. Una imagen no puede entrar en dos clases ni en dos particiones.
    for label in ["boat", "horse", "bicycle", "person"]:
        candidates = {}
        for a in data["annotations"]:
            if a["category_id"] != CLASSES[label] or a["iscrowd"] or a["image_id"] in used:
                continue
            image = images[a["image_id"]]
            x, y, w, h = a["bbox"]
            if min(w, h) < 40 or w * h < 0.02 * image["width"] * image["height"]:
                continue
            if (
                a["image_id"] not in candidates
                or w * h
                > candidates[a["image_id"]]["bbox"][2] * candidates[a["image_id"]]["bbox"][3]
            ):
                candidates[a["image_id"]] = a
        # Orden reproducible por SHA-256 con semilla 42; se toman las 64 primeras imágenes.
        ordered = sorted(
            candidates, key=lambda key: hashlib.sha256(f"42:{label}:{key}".encode()).hexdigest()
        )[:64]
        if len(ordered) != 64:
            raise ValueError(f"Menos de 64 imágenes elegibles para {label}: {len(ordered)}")
        for n, key in enumerate(ordered):
            image = images[key]
            a = candidates[key]
            used.add(key)
            chosen.append(
                dict(
                    image_id=key,
                    annotation_id=a["id"],
                    label=label,
                    # 40 de entrenamiento, 12 de validación y 12 de test por objeto.
                    split="train" if n < 40 else "validation" if n < 52 else "test",
                    bbox=a["bbox"],
                    url=image["coco_url"].replace("http:", "https:"),
                    flickr_url=image.get("flickr_url", ""),
                    license=licenses[image["license"]],
                    image_name=image["file_name"],
                )
            )

    def materialize(row):
        """Descarga la imagen, guarda el recorte de la caja y añade sus huellas a la fila."""
        image = download(row["url"], raw / row["image_name"])
        row["source_sha256"] = digest_file(image)
        crop = raw / ("crop_" + str(row["annotation_id"]) + ".jpg")
        x, y, w, h = row["bbox"]
        with Image.open(image) as original:
            original.convert("RGB").crop(
                (int(x), int(y), int(x + w + 0.999), int(y + h + 0.999))
            ).save(crop, quality=95)
        row["crop_sha256"] = digest_file(crop)
        row["crop_path"] = str(crop.relative_to(ROOT)).replace("\\", "/")
        return row

    # ThreadPoolExecutor descarga seis imágenes en paralelo; map conserva el orden de las filas.
    with ThreadPoolExecutor(max_workers=6) as pool:
        rows = list(pool.map(materialize, chosen))
    # Tampoco las imágenes duplicadas exactas pueden cruzar particiones.
    frame = pd.DataFrame(rows)
    if frame.groupby("source_sha256").split.nunique().max() > 1:
        raise ValueError("Duplicado exacto entre particiones; revisar selección antes de entrenar")
    write_json(
        folder / "dataset.json",
        dict(
            annotation_sha256=digest_file(annotations),
            protocol_sha256=digest_file(folder / "protocol.json"),
            rows=rows,
        ),
    )
    print(frame.groupby(["label", "split"]).size().to_string(), flush=True)


if __name__ == "__main__":
    main()
