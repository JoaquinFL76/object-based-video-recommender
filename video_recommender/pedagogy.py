"""Arquitectura, lectura de entrenamiento y activaciones ilustrativas verificables.

Material didáctico de la memoria y el cuaderno: tabla de arquitectura, lectura de la
curva de la cabeza nueva y mapas de activación de tres fotogramas conocidos.
"""

import json
from pathlib import Path
import numpy as np
import pandas as pd
from .settings import digest_file, write_json
from .report_utils import es, number, percent

# Tres fotogramas de test conocidos, uno por categoría, elegidos para ilustrar.
CASES = ("v_Biking_g01_c01", "v_HorseRiding_g01_c02", "v_Rowing_g01_c01")


def training_reading(path):
    """Interpreta la curva existente sin ajustar el presupuesto ni consultar test."""
    curve = pd.read_csv(path / "transfer/learning_curve.csv")
    result = json.loads((path / "transfer/results.json").read_text(encoding="utf-8"))
    last = curve.iloc[-1]
    selected = curve.loc[curve.epoch == result["selected_epoch"]].iloc[0]
    # Fila de diez épocas antes del final, para medir cuánto baja aún la pérdida.
    reference = curve.iloc[max(0, len(curve) - 11)]
    return (
        f"En la época elegida ({int(selected.epoch)}), la entropía cruzada es "
        f"{number(selected.train_loss, 5)} en entrenamiento y {number(selected.validation_loss, 5)} "
        f"en validación; las exactitudes son {percent(selected.train_accuracy)} y "
        f"{percent(selected.validation_accuracy)}. Entre las épocas "
        f"{int(reference.epoch)} y {int(last.epoch)}, la pérdida de validación baja "
        f"{number(reference.validation_loss-last.validation_loss, 5)}. "
        "El checkpoint guarda la menor pérdida de validación; el bucle no implementa "
        "early stopping. Alcanzar la última época del presupuesto no demuestra convergencia. "
        "Se usa una cabeza lineal pequeña, Adam con weight_decay=0,0001 y lote completo. "
        "No se ensayaron dropout ni aumentación: no se atribuye superioridad a su ausencia. "
        "Una comparación con aumentación requeriría vistas nuevas sólo en entrenamiento, "
        "validación determinista y selección por validación en una ejecución separada. "
        "Se conserva la cabeza de referencia de 60 épocas y su evaluación histórica. "
        "El diagnóstico posterior de 240 épocas guarda candidatos separados, "
        "sin sustituir esta cabeza ni calcular métricas de prueba para los candidatos."
    )


def architecture_rows(path):
    """Filas de la tabla de arquitectura, con los recuentos de parámetros guardados."""
    result = json.loads((path / "transfer/results.json").read_text(encoding="utf-8"))
    return [
        ["Entrada", "RGB; transform oficial de los pesos; 3×224×224"],
        ["CNN principal", "MobileNetV3 ImageNet V2; 1.000 clases; sólo inferencia"],
        [
            "Extractor del bonus",
            f"extractor (features) + promedio espacial; 960 valores; {number(result['frozen_parameters'], 0)} parámetros congelados",
        ],
        [
            "Cabeza del bonus",
            f"Linear(960,4); 960×4+4 = {number(result['trainable_parameters'], 0)} parámetros entrenables",
        ],
        ["Salida de la cabeza", "Cuatro logits para CrossEntropyLoss; softmax sólo al inferir"],
        ["Vídeo", "Agregación temporal; clasificador de categoría o diez vecinos por coseno"],
    ]


def frame_labels(path, video_id):
    """Resume las clases top-1 guardadas de un vídeo, de la más a la menos frecuente."""
    # value_counts cuenta cuántas veces aparece cada clase top-1.
    counts = pd.read_csv(path / "predictions/mobilenet" / video_id / "predictions.csv")[
        "class"
    ].value_counts()
    return ", ".join(f"{count} {label}" for label, count in counts.items()), int(counts.sum())


def activation_reading(path=None):
    """Texto que interpreta los mapas de activación; con ``path`` añade las clases del vídeo."""
    detail = ""
    if path is not None:
        labels, total = frame_labels(path, "v_HorseRiding_g01_c02")
        detail = (
            f" Sus {total} fotogramas guardados se reparten así: {labels}. "
            "El contexto de agua y paisaje pesa en el promedio del vídeo."
        )
    return (
        "Se ilustran tres primeros fotogramas de fuentes de test conocidas, elegidas "
        "para mostrar casos concretos, no como muestra aleatoria ni evaluación nueva. "
        "Se representa la entrada exacta tras el transform y la media absoluta de los "
        "canales iniciales (16×112×112) y finales (960×7×7). Cada mapa usa su propia escala. "
        "Los bordes de las bandas negras de relleno también producen respuestas en los mapas "
        "iniciales. No son máscaras, Grad-CAM ni pruebas causales de la decisión. En "
        "HorseRiding_g01_c02, el clasificador de vídeo confunde equitación con remo, "
        "aunque la etiqueta del primer fotograma es sorrel (caballo): no cabe atribuir "
        "el error a que todos sus fotogramas fallen." + detail + " En Rowing_g01_c01, el primer "
        "fotograma obtiene lakeside: ImageNet también representa contexto, aunque la "
        "categoría final del vídeo sea correcta. La agregación pierde el orden temporal "
        "y no modela movimiento; una RNN sería otra hipótesis y no un requisito del "
        "recomendador de objetos. La figura y sus fuentes se verifican en "
        "reports/pedagogy/activations.json."
    )


def generate_figures(c, architecture_only=False):
    """Ejecuta tres inferencias en eval y comprueba parámetros y buffers antes/después."""
    import matplotlib.pyplot as plt
    import shutil
    from matplotlib.patches import FancyBboxPatch
    from PIL import Image
    from .vision import ImageClassifier
    from .transfer import state_digest

    path = c["path"]
    figures = path / "reports/documentos/assets/figures"
    figures.mkdir(parents=True, exist_ok=True)
    # Esquema de la arquitectura: cajas y flechas dibujadas a mano con Matplotlib.
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.set(xlim=(0, 12), ylim=(0, 5))
    ax.axis("off")
    boxes = [
        (0.1, 2.6, 2.1, 1.0, "Imagen RGB\nTransformación oficial"),
        (2.8, 2.6, 3.0, 1.0, "MobileNetV3\nextractor + promedio: 960"),
        (6.5, 3.5, 2.6, 1.0, "Clasificador original\n1.000 clases ImageNet"),
        (6.5, 1.9, 2.6, 1.0, "Bonus: Linear(960,4)\n3.844 entrenables"),
        (
            3.3,
            0.2,
            6.7,
            1.0,
            "Agregación temporal de objetos por vídeo\nCategoría: regresión logística | Recomendación: coseno top-10",
        ),
    ]
    for x, y, w, h, text in boxes:
        ax.add_patch(
            FancyBboxPatch(
                (x, y), w, h, boxstyle="round,pad=0.07", facecolor="#edf4fb", edgecolor="#46749f"
            )
        )
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=10)
    for a, b in [
        ((2.2, 3.1), (2.8, 3.1)),
        ((5.8, 3.2), (6.5, 4.0)),
        ((5.8, 2.9), (6.5, 2.4)),
        ((9.2, 3.9), (9.8, 1.2)),
        ((7.8, 1.9), (7.8, 1.2)),
    ]:
        ax.annotate("", xy=b, xytext=a, arrowprops=dict(arrowstyle="->", color="#315a7e", lw=1.8))
    ax.text(
        0.2,
        1.5,
        "En los seis métodos históricos:\nCNN sin entrenamiento.\nEn el bonus: extractor congelado;\nsólo se entrena la cabeza nueva.",
        fontsize=10,
    )
    fig.tight_layout()
    fig.savefig(figures / "architecture_details.png", dpi=150)
    plt.close(fig)

    # Modo rápido: sólo se redibuja el esquema y se actualiza su huella.
    if architecture_only:
        record_path = path / "reports/pedagogy/activations.json"
        record = json.loads(record_path.read_text(encoding="utf-8"))
        record["figures"]["architecture_details.png"] = digest_file(figures / "architecture_details.png")
        write_json(record_path, record)
        return

    cnn = ImageClassifier()
    # Huella de pesos y buffers antes de visualizar; debe ser idéntica al terminar.
    before = state_digest(cnn.model)
    saved = {}

    def capture(name):
        """Crea un «hook» que guarda la salida de una capa cada vez que la red se ejecuta."""

        def hook(module, inputs, output):
            saved[name] = output.detach().cpu().numpy()[0].copy()

        return hook

    # Se registran hooks en la primera y la última capa convolucional.
    handles = [
        cnn.model.features[0].register_forward_hook(capture("early")),
        cnn.model.features[-1].register_forward_hook(capture("late")),
    ]
    fig, axes = plt.subplots(3, 3, figsize=(11, 10))
    rows = []
    try:
        for i, vid in enumerate(CASES):
            source = path / "reports/documentos/assets/thumbs" / (vid + "_first.jpg")
            if not source.exists():
                from .figures import image_path

                row = c["meta"].loc[c["meta"].video_id == vid].iloc[0]
                source.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(image_path(path, row, False), source)
            with Image.open(source) as im:
                # unsqueeze(0) añade la dimensión de lote: la red espera (lote, canales, alto, ancho).
                tensor = cnn.transform(im.convert("RGB")).unsqueeze(0).to(cnn.device)
            # inference_mode desactiva el cálculo de gradientes: más rápido y sin modificar la red.
            with cnn.torch.inference_mode():
                probs = cnn.model(tensor).softmax(1).cpu().numpy()[0]
            label = cnn.labels[int(probs.argmax())]
            expected = pd.read_csv(path / "predictions/mobilenet" / vid / "predictions.csv").iloc[0]
            if label != expected["class"] or not np.isclose(
                probs.max(), expected.confidence, atol=1e-6
            ):
                raise ValueError(
                    "La miniatura no reproduce la primera predicción histórica: " + vid
                )
            # Se deshace la normalización para mostrar la imagen tal como entra en la red.
            rgb = tensor.cpu().numpy()[0].transpose(1, 2, 0) * np.array(
                cnn.transform.std
            ) + np.array(cnn.transform.mean)
            axes[i, 0].imshow(np.clip(rgb, 0, 1))
            axes[i, 0].set_title(f"{vid}\nTop-1: {label} = {es(label, 'object')} ({number(probs.max(), 3)})", fontsize=10)
            for j, name in enumerate(["early", "late"], 1):
                # Media del valor absoluto sobre los canales: un mapa por capa.
                values = np.abs(saved[name]).mean(0)
                axes[i, j].imshow(
                    values, cmap="magma", vmin=0, vmax=float(np.percentile(values, 99))
                )
                axes[i, j].set_title(
                    f"{dict(early='Capa inicial', late='Capa final')[name]}: media absoluta\n"
                    f"canales × alto × ancho: {' × '.join(map(str, saved[name].shape))}", fontsize=10
                )
            for axis in axes[i]:
                axis.axis("off")
            rows.append(
                dict(
                    video_id=vid,
                    source=source.relative_to(path).as_posix(),
                    source_sha256=digest_file(source),
                    top1=label,
                    confidence=float(probs.max()),
                    early_shape=list(saved["early"].shape),
                    late_shape=list(saved["late"].shape),
                )
            )
    # finally se ejecuta siempre, también si hay error: los hooks no quedan registrados.
    finally:
        for handle in handles:
            handle.remove()
    after = state_digest(cnn.model)
    if before != after:
        raise ValueError("La visualización cambió parámetros o buffers")
    fig.suptitle("Entrada real y activaciones de MobileNetV3", fontsize=13)
    fig.text(
        0.04,
        0.015,
        "Escalas independientes; no es segmentación ni explicación causal.\nTres casos conocidos elegidos para ilustrar, no una evaluación nueva.",
        fontsize=10,
    )
    fig.tight_layout(rect=[0, 0.06, 1, 0.96])
    fig.savefig(figures / "activation_maps.png", dpi=145)
    plt.close(fig)
    write_json(
        path / "reports/pedagogy/activations.json",
        dict(
            run_id=c["config"]["run_id"],
            model="MobileNetV3-Large IMAGENET1K_V2",
            state_sha256_before=before,
            state_sha256_after=after,
            selection="Three known test cases; illustrative, not random; not a new evaluation",
            cases=rows,
            figures={
                name: digest_file(figures / name)
                for name in ["architecture_details.png", "activation_maps.png"]
            },
        ),
    )


def validate_artifacts(path):
    """Verifica evidencia portable sin cargar pesos descargables ni escribir archivos."""
    report = path / "reports/pedagogy/activations.json"
    if not report.exists():
        return {"status": "not_available"}
    record = json.loads(report.read_text(encoding="utf-8"))
    if record["state_sha256_before"] != record["state_sha256_after"]:
        raise ValueError("Cambió el estado del modelo durante la visualización")
    if tuple(row["video_id"] for row in record["cases"]) != CASES:
        raise ValueError("Casos ilustrativos distintos de los declarados")
    for name, sha in record["figures"].items():
        if Path(name).name != name or digest_file(path / "reports/documentos/assets/figures" / name) != sha:
            raise ValueError("Figura pedagógica modificada")
    for row in record["cases"]:
        source = path / "reports/documentos/assets/thumbs" / (row["video_id"] + "_first.jpg")
        expected = pd.read_csv(
            path / "predictions/mobilenet" / row["video_id"] / "predictions.csv"
        ).iloc[0]
        if (
            digest_file(source) != row["source_sha256"]
            or row["top1"] != expected["class"]
            or not np.isclose(row["confidence"], expected.confidence, atol=1e-6)
        ):
            raise ValueError("Fuente o predicción de activaciones inconsistente")
    return {
        "status": "passed",
        "illustrative_frames": len(record["cases"]),
        "figures_verified": len(record["figures"]),
        "new_evaluation": False,
    }
