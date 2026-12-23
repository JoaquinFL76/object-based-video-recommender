"""Inferencia de CNN y segmentación de instancias, sin entrenar sus pesos."""

from pathlib import Path
import subprocess
import shutil
import tempfile
import uuid
import numpy as np
import pandas as pd
from PIL import Image
from .settings import ROOT, VISION_CONFIG


def frame_files(folder):
    """Obtiene los JPG numéricos ordenados; rechaza directorios vacíos o nombres inválidos."""
    # glob devuelve los archivos que encajan con el patrón; se ordenan por número, no por texto.
    files = list(Path(folder).glob("*.jpg"))
    if not files or any(not f.stem.isdigit() for f in files):
        raise ValueError("Se requieren JPG con nombres numéricos")
    return sorted(files, key=lambda p: int(p.stem))


def extract_frames(video, folder, fps=2, size=(224, 224)):
    """Extrae JPG 1..N en un temporal y publica con recuperación ante fallos.

    Conserva el destino anterior si FFmpeg, la validación o la sustitución
    fallan. Mantiene otros archivos del destino; no admite enlaces simbólicos.
    La publicación presupone un único escritor por directorio.
    """
    folder = Path(folder)
    width, height = size
    if folder.is_symlink():
        raise ValueError("El destino de fotogramas no puede ser un enlace")
    folder.parent.mkdir(parents=True, exist_ok=True)
    # Se extrae en una carpeta temporal y sólo se publica si todo sale bien.
    with tempfile.TemporaryDirectory(prefix=".frames-", dir=folder.parent) as temporary:
        staged = Path(temporary) / "frames"
        staged.mkdir()
        # FFmpeg: fps= toma N fotogramas por segundo; scale y pad reducen la imagen sin deformarla
        # y rellenan con bandas negras hasta 224 × 224; -q:v 3 fija la calidad del JPG.
        # check=True lanza un error si FFmpeg falla.
        subprocess.run(
            [
                "ffmpeg",
                "-hide_banner",
                "-loglevel",
                "error",
                "-y",
                "-i",
                str(video),
                "-vf",
                f"fps={fps},scale={width}:{height}:force_original_aspect_ratio=decrease,pad={width}:{height}:(ow-iw)/2:(oh-ih)/2",
                "-q:v",
                "3",
                str(staged / "%06d.jpg"),
            ],
            check=True,
            capture_output=True,
        )
        files = frame_files(staged)
        if [p.name for p in files] != [f"{i:06d}.jpg" for i in range(1, len(files) + 1)]:
            raise ValueError("La extracción no contiene una secuencia consecutiva 1..N")
        # La carpeta anterior se aparta con un nombre único (uuid4) para restaurarla si falla el cambio.
        backup = folder.with_name(".frames-backup-" + uuid.uuid4().hex)
        if backup.resolve().parent != folder.parent.resolve():
            raise ValueError("El respaldo debe permanecer dentro del directorio padre")
        existed = folder.exists()
        if existed:
            for old in folder.iterdir():
                if old.suffix == ".jpg":
                    continue
                if old.is_symlink():
                    raise ValueError("El destino contiene un enlace simbólico")
                target = staged / old.name
                if old.is_dir():
                    shutil.copytree(old, target, symlinks=True)
                else:
                    shutil.copy2(old, target)
            folder.rename(backup)
        try:
            staged.rename(folder)
        except OSError:
            if existed:
                backup.rename(folder)
            raise
        if existed:
            shutil.rmtree(backup)
    return frame_files(folder)


def torch_runtime():
    """Configura PyTorch y su caché local y elige CUDA si está disponible."""
    import torch

    # Cuatro hilos de CPU y caché de pesos dentro del proyecto, no en la carpeta del usuario.
    torch.set_num_threads(4)
    torch.hub.set_dir(str(ROOT / "models/torch_hub"))
    return torch, "cuda" if torch.cuda.is_available() else "cpu"


class ImageClassifier:
    """MobileNet: API de directorio con las tres columnas obligatorias."""

    def __init__(self):
        """Carga pesos oficiales y transformaciones, y sitúa el modelo en evaluación."""
        from torchvision.models import mobilenet_v3_large, MobileNet_V3_Large_Weights

        self.torch, self.device = torch_runtime()
        # Los pesos oficiales traen las 1.000 etiquetas de ImageNet y su transformación de entrada.
        weights = MobileNet_V3_Large_Weights.IMAGENET1K_V2
        self.labels = weights.meta["categories"]
        self.transform = weights.transforms()
        # eval() fija el modo de inferencia: BatchNorm y Dropout dejan de comportarse como en entrenamiento.
        self.model = mobilenet_v3_large(weights=weights).to(self.device).eval()

    def probabilities(self, files):
        """Infiere probabilidades ImageNet por lotes de fotogramas sin entrenar."""
        if not files:
            raise ValueError("No hay fotogramas")
        output = []
        with self.torch.inference_mode():
            # Lotes de 32 fotogramas: limita la memoria usada.
            for start in range(0, len(files), 32):
                batch = []
                for file in files[start : start + 32]:
                    with Image.open(file) as image:
                        batch.append(self.transform(image.convert("RGB")))
                # stack apila las imágenes en un tensor (lote, 3, 224, 224); softmax(1) da probabilidades por fila.
                tensor = self.torch.stack(batch).to(self.device)
                output.append(self.model(tensor).softmax(1).cpu().numpy())
        return np.concatenate(output).astype(np.float32)

    def predict_directory(self, directory):
        """Devuelve frame, class y confidence para los JPG numéricos del directorio."""
        files = frame_files(directory)
        probabilities = self.probabilities(files)
        # argmax(1) es la clase más probable de cada fotograma y max(1) su confianza.
        ids = probabilities.argmax(1)
        return pd.DataFrame(
            dict(
                frame=[int(f.stem) for f in files],
                **{"class": [self.labels[i] for i in ids]},
                confidence=probabilities.max(1),
            )
        )


class InstanceSegmenter:
    """Mask R-CNN COCO. Los umbrales se fijan antes de evaluar el test."""

    def __init__(self):
        """Carga pesos oficiales y transformaciones, y sitúa el modelo en evaluación."""
        from torchvision.models.detection import (
            maskrcnn_resnet50_fpn,
            MaskRCNN_ResNet50_FPN_Weights,
        )

        self.torch, self.device = torch_runtime()
        # Mask R-CNN preentrenada en COCO (91 identificadores, 80 objetos); umbrales fijados en settings.
        weights = MaskRCNN_ResNet50_FPN_Weights.COCO_V1
        self.labels = weights.meta["categories"]
        self.transform = weights.transforms()
        self.model = (
            maskrcnn_resnet50_fpn(
                weights=weights,
                weights_backbone=None,
                min_size=VISION_CONFIG["mask_min_size"],
                max_size=VISION_CONFIG["mask_max_size"],
                box_score_thresh=VISION_CONFIG["score_threshold"],
                box_detections_per_img=VISION_CONFIG["detections_per_image"],
                rpn_pre_nms_top_n_test=VISION_CONFIG["rpn_pre_nms"],
                rpn_post_nms_top_n_test=VISION_CONFIG["rpn_post_nms"],
            )
            .to(self.device)
            .eval()
        )

    def infer_image(self, file):
        """Devuelve etiquetas, cajas, máscaras y confianza de una imagen en CPU."""
        with Image.open(file) as image:
            tensor = self.transform(image.convert("RGB")).to(self.device)
        with self.torch.inference_mode():
            prediction = self.model([tensor])[0]
        return {k: v.cpu().numpy() for k, v in prediction.items()}

    def predict_directory(self, directory, overlay_folder=None):
        """Infiere el directorio numérico y devuelve sus predicciones y agregaciones."""
        files = frame_files(directory)
        rows, frame_rows = [], []
        counts = np.zeros(len(self.labels), dtype=np.float64)
        area = counts.copy()
        for file in files:
            number = int(file.stem)
            pred = self.infer_image(file)
            # Las máscaras son probabilidades por píxel; el umbral las convierte en máscaras binarias.
            masks = pred["masks"][:, 0] >= VISION_CONFIG["mask_threshold"]
            per_class = {}
            frame_start = len(rows)
            for instance, (class_id, score, mask, box) in enumerate(
                zip(pred["labels"], pred["scores"], masks, pred["boxes"]), 1
            ):
                class_id, score = int(class_id), float(score)
                # El identificador 0 es el fondo; también se descartan las instancias poco seguras.
                if score < VISION_CONFIG["score_threshold"] or class_id == 0:
                    continue
                # mean de una máscara binaria = fracción de la imagen que ocupa el objeto.
                fraction = float(mask.mean())
                rows.append(
                    dict(
                        frame=number,
                        instance=instance,
                        class_id=class_id,
                        **{"class": self.labels[class_id]},
                        confidence=score,
                        area_fraction=fraction,
                        area_percent=100 * fraction,
                        x1=float(box[0]),
                        y1=float(box[1]),
                        x2=float(box[2]),
                        y2=float(box[3]),
                    )
                )
                counts[class_id] += score
                weighted = mask.astype(np.float32) * score
                # Unión de máscaras de una misma clase: dos instancias solapadas no cuentan el área dos veces.
                per_class[class_id] = np.maximum(
                    per_class.get(class_id, np.zeros_like(weighted)), weighted
                )
            for class_id, coverage in per_class.items():
                area[class_id] += float(coverage.mean())
            frame_rows.append(dict(frame=number, n_instances=len(rows) - frame_start))
            # Para las figuras se guardan las máscaras del primer, el central y el último fotograma.
            if overlay_folder and number in {1, max(1, len(files) // 2), len(files)}:
                folder = Path(overlay_folder)
                folder.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(
                    folder / f"{number:06d}.npz",
                    masks=masks,
                    labels=pred["labels"],
                    scores=pred["scores"],
                    boxes=pred["boxes"],
                )
        columns = [
            "frame",
            "instance",
            "class_id",
            "class",
            "confidence",
            "area_fraction",
            "area_percent",
            "x1",
            "y1",
            "x2",
            "y2",
        ]
        return (
            pd.DataFrame(rows, columns=columns),
            pd.DataFrame(frame_rows),
            counts / len(files),
            area / len(files),
        )


def mobilenet_vectors(probabilities):
    """Ablación sobre idénticos fotogramas; el top-k no es detección múltiple."""
    p = np.asarray(probabilities)
    ids = p.argmax(1)
    n = len(p)
    weighted = np.bincount(ids, weights=p.max(1), minlength=p.shape[1]) / n
    # p[::2] toma un fotograma de cada dos: simula 1 fps con los mismos fotogramas.
    sampled = p[::2]
    return dict(
        frequency=np.bincount(ids, minlength=p.shape[1]) / n,
        confidence=weighted,
        # mean(0) promedia las 1.000 probabilidades de todos los fotogramas: el método elegido.
        probabilities=p.mean(0),
        confidence_1fps=np.bincount(sampled.argmax(1), weights=sampled.max(1), minlength=p.shape[1])
        / len(sampled),
    )
