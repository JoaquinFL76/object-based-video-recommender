"""Evidencia visual de los experimentos adicionales: esquemas, casos extremos y bonus.

También registra los tiempos que mide el cuaderno al ejecutarse, sin presentarlos
como la latencia de un servicio desplegado.
"""

import json
import re
import numpy as np
import matplotlib

# «Agg» dibuja en memoria sin abrir ventanas, como en figures.py.
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402
from PIL import Image  # noqa: E402
from .figures import image_path, METHOD_LABELS, spanish_ticks  # noqa: E402
from .report_utils import es, number, percent  # noqa: E402


def _seconds(text):
    """Convierte una cifra escrita en español («1.234,5») en número de Python."""
    return float(text.replace(".", "").replace(",", "."))


def record_demonstration(path):
    """Extrae tiempos de las salidas ejecutadas, sin inventar un benchmark de servicio."""
    from .settings import write_json, digest_file

    notebook = path / "reports/documentos/Practica_Deep_Learning.ipynb"
    nb = json.loads(notebook.read_text(encoding="utf-8"))
    # Se unen todos los textos impresos por las celdas de código del cuaderno ejecutado.
    streams = "\n".join(
        "".join(o.get("text", []))
        for c in nb["cells"]
        if c["cell_type"] == "code"
        for o in c.get("outputs", [])
        if o.get("output_type") == "stream"
    )
    # Expresiones regulares que localizan cada tiempo impreso; admiten coma decimal.
    patterns = dict(
        extraction_seconds=r"Extracción/preparación: ([0-9.,]+) s",
        mobile_load_and_inference_seconds=r"Carga e inferencia MobileNet: ([0-9.,]+) s",
        mask_load_and_single_frame_seconds=r"Carga e inferencia de un fotograma Mask R-CNN: ([0-9.,]+) s",
        catalogue_p50_ms=r"p50: ([0-9.,]+) ms",
        catalogue_p95_ms=r"p95: ([0-9.,]+) ms",
    )
    values = {}
    for key, pattern in patterns.items():
        match = re.search(pattern, streams)
        if not match:
            raise ValueError("Falta tiempo ejecutado: " + key)
        values[key] = _seconds(match.group(1))
    values["demo_frames"] = int(re.search(r"Fotogramas: (\d+)", streams).group(1))
    values["real_extraction"] = "Extracción real desde:" in streams
    write_json(
        path / "reports/demonstration_timing.json",
        dict(
            status="measured_not_service_benchmark",
            notebook_sha256=digest_file(notebook),
            values=values,
            catalogue_repetitions=20,
            scope="One real clip extraction; model load plus inference; one Mask frame; by-ID retrieval including disk and provenance checks",
            limits="Different workloads; no SLA; no steady-state inference latency claim; cache and startup affect timings",
        ),
    )


def make_extra_figures(c):
    """Dibuja el esquema del flujo, los casos de mayor y menor P@10 y las figuras del bonus."""
    path = c["path"]
    folder = path / "reports/documentos/assets/figures"
    folder.mkdir(parents=True, exist_ok=True)

    # Esquema del flujo: seis cajas con esquinas redondeadas unidas por flechas.
    fig, ax = plt.subplots(figsize=(11, 4.8))
    ax.set(xlim=(0, 11), ylim=(0, 5))
    ax.axis("off")
    nodes = [
        (0.15, 3.3, "Vídeos y procedencia\nSHA256 + grupos"),
        (3.9, 3.3, "Fotogramas\n2 fps / 1 fps"),
        (7.65, 3.3, "CNN congeladas\nImageNet / COCO"),
        (3.9, 0.8, "Vector por vídeo\nClases de objetos"),
        (0.15, 0.8, "Clasificar\nLogística + validación"),
        (7.65, 0.8, "Recomendar 10\nCoseno + exclusiones"),
    ]
    for x, y, label in nodes:
        ax.add_patch(
            FancyBboxPatch(
                (x, y),
                3.1,
                1.05,
                boxstyle="round,pad=0.08",
                facecolor="#e7f0fa",
                edgecolor="#3a658c",
            )
        )
        ax.text(x + 1.55, y + 0.525, label, ha="center", va="center", fontsize=11, color="#17334f")
    for start, end in [
        ((3.3, 3.82), (3.75, 3.82)),
        ((7.05, 3.82), (7.5, 3.82)),
        ((9.2, 3.2), (5.45, 1.95)),
        ((3.75, 1.32), (3.3, 1.32)),
        ((7.05, 1.32), (7.5, 1.32)),
    ]:
        # annotate sin texto dibuja sólo la flecha entre dos puntos.
        ax.annotate(
            "", xy=end, xytext=start, arrowprops=dict(arrowstyle="->", lw=1.7, color="#3a658c")
        )
    ax.text(
        5.5,
        0.1,
        "Entrenamiento y selección: entrenamiento y validación. Test histórico: evaluación retrospectiva.",
        ha="center",
        fontsize=10,
    )
    fig.tight_layout()
    fig.savefig(folder / "pipeline.png", dpi=160)
    plt.close(fig)

    by_id = c["meta"].set_index("video_id", drop=False)
    queries = c["retrieval"]["queries"]
    # Los extremos deterministas ilustran el rendimiento; no son una muestra representativa.
    selected = [
        ("mayor", sorted(queries, key=lambda q: (-q["precision_at_10"], q["video_id"]))[0]),
        ("menor", sorted(queries, key=lambda q: (q["precision_at_10"], q["video_id"]))[0]),
    ]
    for name, query in selected:
        fig, axes = plt.subplots(3, 4, figsize=(11, 7))
        axes = axes.flat
        ids = [query["video_id"]] + query["recommendations"]
        for i, ax in enumerate(axes):
            ax.axis("off")
            if i >= len(ids):
                continue
            row = by_id.loc[ids[i]]
            with Image.open(image_path(path, row, True)) as image:
                ax.imshow(image)
            title = "Consulta" if i == 0 else f"n.º {i} | coseno {number(query['similarities'][i-1], 3)}"
            ax.set_title(title + "\n" + ids[i] + "\n" + es(row.category), fontsize=11)
        fig.suptitle(
            f"Caso de {name} P@10: {percent(query['precision_at_10'], 0)} | {METHOD_LABELS[c['selection']['recommender']]}",
            fontsize=13,
        )
        fig.tight_layout()
        fig.savefig(folder / ("top10_" + name + ".png"), dpi=160)
        plt.close(fig)

    transfer = path / "transfer"
    if (transfer / "results.json").exists():
        import pandas as pd

        # Curvas de pérdida y exactitud por época, con la época elegida marcada.
        curve = pd.read_csv(transfer / "learning_curve.csv")
        results = json.loads((transfer / "results.json").read_text())
        fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
        for split, label in [("train", "Entrenamiento"), ("validation", "Validación")]:
            axes[0].plot(curve.epoch, curve[split + "_loss"], label=label)
            axes[1].plot(curve.epoch, curve[split + "_accuracy"], label=label)
        for ax in axes:
            ax.axvline(results["selected_epoch"], ls=":", color="gray", label="Época elegida")
            ax.set_xlabel("Época")
            ax.legend(fontsize=8)
        axes[0].set_ylabel("Entropía cruzada")
        axes[1].set_ylabel("Exactitud")
        axes[1].set_ylim(0, 1.02)
        fig.tight_layout()
        spanish_ticks(fig).savefig(folder / "transfer_learning.png", dpi=160)
        plt.close(fig)

        # Matriz de confusión de la cabeza en los 48 recortes de test, con objetos en español.
        matrix = np.asarray(results["metrics"]["test"]["confusion_matrix"])
        shown = [es(label, "object") for label in results["labels"]]
        fig, ax = plt.subplots(figsize=(5, 4))
        ax.imshow(matrix, cmap="Blues")
        ax.set_xticks(range(4), shown, rotation=25)
        ax.set_yticks(range(4), shown)
        ax.set(
            xlabel="Predicción",
            ylabel="Objeto anotado",
            title="Cabeza transferida: 48 recortes de prueba",
        )
        for i in range(4):
            for j in range(4):
                ax.text(j, i, str(matrix[i, j]), ha="center", va="center")
        fig.tight_layout()
        fig.savefig(folder / "transfer_confusion.png", dpi=160)
        plt.close(fig)
