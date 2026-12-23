"""Figuras científicas y hojas de inspección visual reproducibles.

Todas las figuras se calculan a partir de artefactos guardados de la ejecución
(manifiesto, vectores, métricas y predicciones); ninguna vuelve a entrenar modelos.
Los textos visibles están en español: las categorías y objetos se traducen con ``es``.
"""

import json
import numpy as np
import pandas as pd
import matplotlib

# «Agg» dibuja en memoria sin abrir ventanas: permite generar PNG en scripts y servidores.
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402
from PIL import Image  # noqa: E402
from .settings import ROOT, CATEGORIES, load_run, checked_json  # noqa: E402
from .experiments import load_features  # noqa: E402
from .report_utils import METHOD_NAMES, es, number, percent  # noqa: E402

# Nombre visible de cada representación, compartido con la memoria y el cuaderno.
METHOD_LABELS = METHOD_NAMES
# Estilo común: tipografía legible y sin los bordes superior y derecho de los ejes.
plt.rcParams.update(
    {
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
    }
)


def image_path(path, row, middle=False):
    """Devuelve el primer fotograma (o el central) de un vídeo, o su miniatura incluida en el ZIP."""
    marker = path / "predictions/mobilenet" / row.video_id / "complete.json"
    if marker.exists():
        # El marcador de finalización indica en qué carpeta se guardaron los fotogramas.
        folder = ROOT / json.loads(marker.read_text(encoding="utf-8"))["frame_folder"]
        files = sorted(folder.glob("*.jpg"))
        if files:
            return files[len(files) // 2 if middle else 0]
    # La entrega portable no incluye todos los fotogramas, pero sí dos miniaturas por vídeo.
    fallback = (
        path / "reports/documentos/assets/thumbs" / (row.video_id + ("_middle.jpg" if middle else "_first.jpg"))
    )
    if fallback.exists():
        return fallback
    raise FileNotFoundError(f"Falta una imagen de {row.video_id}; reconstruir las características")


class SpanishFormatter(matplotlib.ticker.ScalarFormatter):
    """Marcas numéricas de los ejes con coma decimal, como en el texto de la memoria."""

    def __call__(self, x, pos=None):
        """Formatea la marca con el formateador estándar y sustituye el punto decimal."""
        return super().__call__(x, pos).replace(".", ",")


def spanish_ticks(fig):
    """Aplica coma decimal a los ejes numéricos de una figura antes de guardarla."""
    for ax in fig.axes:
        for axis in (ax.xaxis, ax.yaxis):
            # Sólo se sustituye el formateador numérico por defecto; los ejes de texto no cambian.
            if type(axis.get_major_formatter()) is matplotlib.ticker.ScalarFormatter:
                axis.set_major_formatter(SpanishFormatter())
    return fig


def save_figure(fig, folder, name):
    """Guarda la figura en PNG a 160 ppp y libera la memoria que ocupaba."""
    folder.mkdir(parents=True, exist_ok=True)
    spanish_ticks(fig).savefig(folder / name, dpi=160, bbox_inches="tight")
    plt.close(fig)


def object_ranking(meta, x, labels, category):
    """Siete etiquetas con mayor valor medio en los vídeos de una categoría, de menor a mayor."""
    importance = x[(meta.category == category).to_numpy()].mean(0)
    order = np.argsort(importance)[-7:]
    return [es(label, "object") for label in np.array(labels)[order]], importance[order]


def make_figures(run_id="full-v2"):
    """Genera las figuras principales de la memoria y del cuaderno."""
    path, config = load_run(run_id)
    meta = pd.read_csv(path / "manifest.csv")
    folder = path / "reports/documentos/assets/figures"
    selection = checked_json(path / "selection.json", run_id)
    comparison = pd.read_csv(path / "reports/comparison.csv")
    names = [es(category) for category in CATEGORIES]

    # Figura 1: vídeos por categoría e histograma de duraciones.
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))
    counts = meta.category.value_counts().reindex(CATEGORIES)
    bars = axes[0].bar(names, counts.values, color=["#2171b5", "#238b45", "#756bb1"])
    axes[0].bar_label(bars, fontsize=12)
    axes[0].set_ylim(0, counts.max() * 1.2)
    axes[0].set_title("Vídeos únicos por categoría")
    axes[0].set_ylabel("Vídeos")
    for category, rows in meta.groupby("category"):
        axes[1].hist(rows.duration, bins=15, alpha=0.5, label=es(category))
    axes[1].set_title("Duraciones de los clips")
    axes[1].set_xlabel("Segundos")
    axes[1].set_ylabel("Vídeos")
    for axis in axes:
        axis.tick_params(labelsize=12)
        axis.title.set_fontsize(13)
        axis.xaxis.label.set_size(12)
        axis.yaxis.label.set_size(12)
    axes[1].legend(fontsize=11)
    fig.tight_layout()
    save_figure(fig, folder, "dataset.png")

    # Figura 2: exactitud y P@10 de las seis representaciones en cada partición.
    fig, axes = plt.subplots(1, 2, figsize=(10, 5.2))
    positions = np.arange(len(comparison))
    width = 0.24
    for offset, (column, title, color) in enumerate(
        [
            ("train_accuracy", "Entrenamiento", "#9e9e9e"),
            ("validation_accuracy", "Validación", "#31a354"),
            ("test_accuracy", "Test histórico", "#2171b5"),
        ]
    ):
        # Cada serie se desplaza un ancho de barra para dibujarlas agrupadas por representación.
        axes[0].bar(
            positions + (offset - 1) * width, comparison[column], width, label=title, color=color
        )
    for offset, (column, title, color) in enumerate(
        [("validation_p10", "Validación", "#31a354"), ("test_p10", "Test histórico", "#2171b5")]
    ):
        axes[1].bar(
            positions + (offset - 0.5) * 0.32, comparison[column], 0.32, label=title, color=color
        )
    for axis, title in zip(
        axes, ["Clasificación: exactitud", "Recuperación: Precision@10 por categoría"]
    ):
        axis.set_xticks(
            positions,
            [
                "Frec.\n2 fps",
                "Conf.\n2 fps",
                "Prob.\n2 fps",
                "Conf.\n1 fps",
                "Másc.\nconf.",
                "Másc.\nárea",
            ],
        )
        axis.tick_params(labelsize=12)
        axis.set_ylim(0, 1.08)
        axis.set_title(title, fontsize=13)
        axis.legend(loc="lower left", fontsize=11)
        axis.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    save_figure(fig, folder, "comparison.png")

    # Figura 3: matriz de confusión del modelo final en el test histórico.
    report = checked_json(
        path / "reports" / (selection["classifier"] + "_classification.json"), run_id
    )
    fig, axis = plt.subplots(figsize=(6, 4.8))
    matrix = np.array(report["test"]["confusion_matrix"])
    errors = pd.read_csv(path / "reports" / (selection["classifier"] + "_test_predictions.csv"))
    title = METHOD_LABELS[selection["classifier"]]
    if (path / "reports/grouped_cv_v1/test.json").is_file():
        # Importación local: estas dependencias sólo hacen falta si existe el modelo final.
        from sklearn.metrics import confusion_matrix
        from .reports import final_test_predictions

        # El modelo final sustituye al histórico en la matriz y en los ejemplos de error.
        errors = final_test_predictions(run_id).merge(
            meta.drop(columns=["category", "group"]), on="video_id"
        )
        matrix = confusion_matrix(errors.category, errors.predicted, labels=report["labels"])
        title = "Modelo final, test histórico"
    axis.imshow(matrix, cmap="Blues")
    for i in range(3):
        for j in range(3):
            # El número va en blanco sobre las celdas oscuras para que se lea.
            axis.text(
                j,
                i,
                str(matrix[i, j]),
                ha="center",
                va="center",
                color="white" if matrix[i, j] > matrix.max() / 2 else "black",
                fontsize=16,
            )
    shown = [es(label) for label in report["labels"]]
    axis.set_xticks(range(3), shown, rotation=20)
    axis.set_yticks(range(3), shown)
    axis.set_xlabel("Predicción")
    axis.set_ylabel("Categoría real")
    axis.set_title("Matriz de confusión\n" + title)
    fig.tight_layout()
    save_figure(fig, folder, "confusion.png")

    # Figura 4: P@10 por categoría y su distribución entre consultas.
    retrieval = checked_json(
        path / "reports" / (selection["recommender"] + "_retrieval.json"), run_id
    )
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))
    categories = [es(category) for category in retrieval["per_category"]]
    values = list(retrieval["per_category"].values())
    bars = axes[0].bar(categories, values, color="#2171b5")
    axes[0].bar_label(bars, labels=[number(v) for v in values], fontsize=12)
    axes[0].set_ylim(0, 1.12)
    axes[0].set_title("Precision@10 por categoría (aproximación)")
    axes[1].hist(
        [q["precision_at_10"] for q in retrieval["queries"]],
        bins=np.linspace(0, 1, 11),
        color="#238b45",
        edgecolor="white",
    )
    axes[1].set_title("Distribución entre consultas")
    axes[1].set_xlabel("Precision@10")
    axes[1].set_ylabel("Consultas")
    for axis in axes:
        axis.tick_params(labelsize=12)
        axis.title.set_fontsize(13)
        axis.xaxis.label.set_size(12)
        axis.yaxis.label.set_size(12)
    fig.tight_layout()
    save_figure(fig, folder, "retrieval.png")

    # Figura 5: objetos dominantes por categoría con MobileNet y con Mask R-CNN.
    fig, axes = plt.subplots(3, 2, figsize=(13, 10))
    for i, category in enumerate(CATEGORIES):
        for j, method in enumerate(["probabilities", "mask_area"]):
            _, x, labels, _ = load_features(run_id, method)
            shown, importance = object_ranking(meta, x, labels, category)
            axes[i, j].barh(shown, importance, color="#2171b5" if j == 0 else "#238b45")
            axes[i, j].set_title(
                es(category)
                + " · "
                + ("ImageNet, probabilidad media" if j == 0 else "COCO, confianza × cobertura")
            )
    fig.tight_layout()
    save_figure(fig, folder, "objects.png")
    for method, name, title in [
        ("probabilities", "objects_mobilenet.png", "MobileNet: probabilidad media"),
        ("mask_area", "objects_masks.png", "Mask R-CNN: confianza y cobertura"),
    ]:
        _, x, labels, _ = load_features(run_id, method)
        fig, axes = plt.subplots(3, 1, figsize=(9, 9))
        for axis, category in zip(axes, CATEGORIES):
            shown, importance = object_ranking(meta, x, labels, category)
            axis.barh(
                shown,
                importance,
                color="#2171b5" if method == "probabilities" else "#238b45",
            )
            axis.set_title(es(category) + " · " + title, fontsize=14)
            axis.tick_params(labelsize=13)
        fig.tight_layout()
        save_figure(fig, folder, name)
    make_mask_examples(run_id, folder)

    # Figura 6: primeros fotogramas de hasta seis errores del modelo final.
    errors = errors.loc[errors.category != errors.predicted]
    if len(errors):
        chosen = errors.head(6)
        columns = min(3, len(chosen))
        rows = (len(chosen) + columns - 1) // columns
        fig, axes = plt.subplots(rows, columns, figsize=(4 * columns, 3.7 * rows), squeeze=False)
        for axis, (_, row) in zip(axes.flat, chosen.iterrows()):
            with Image.open(image_path(path, row)) as image:
                axis.imshow(image)
            axis.set_title(
                f"{row.video_id}\nReal: {es(row.category)} / Pred.: {es(row.predicted)}", fontsize=9
            )
            axis.axis("off")
        # Los huecos sobrantes de la cuadrícula se dejan en blanco.
        for axis in list(axes.flat)[len(chosen) :]:
            axis.axis("off")
        fig.tight_layout()
        save_figure(fig, folder, "errors.png")
    make_review_sheets(run_id)


def make_mask_examples(run_id, folder):
    """Dibuja fotogramas de test con las máscaras de Mask R-CNN superpuestas."""
    path, _ = load_run(run_id)
    meta = pd.read_csv(path / "manifest.csv")
    labels = json.loads((path / "maskrcnn_labels.json").read_text(encoding="utf-8"))
    examples = []
    for category in CATEGORIES:
        candidates = meta.loc[(meta.category == category) & (meta.split == "test")]
        if category == "Rowing":
            # En remo se elige el vídeo con más instancias para ver la multiinstancia.
            counts = {
                row.video_id: sum(
                    len(np.load(f)["labels"])
                    for f in (path / "mask_examples" / row.video_id).glob("*.npz")
                )
                for row in candidates.itertuples()
            }
            chosen = sorted(counts, key=lambda key: (-counts[key], key))[0]
            examples.append(
                (
                    es(category) + " · ejemplo con detecciones seleccionado",
                    candidates.loc[candidates.video_id == chosen].iloc[0],
                    True,
                )
            )
        else:
            examples.append((es(category), candidates.iloc[0], False))
    # Se añade también un caso sin detecciones para no mostrar sólo ejemplos favorables.
    examples.append(
        (
            es("Rowing") + " · caso sin detecciones en la imagen",
            meta.loc[meta.video_id == "v_Rowing_g01_c01"].iloc[0],
            False,
        )
    )
    fig, axes = plt.subplots(4, 2, figsize=(10, 14))
    for i, (category, row, favorable) in enumerate(examples):
        available = sorted((path / "mask_examples" / row.video_id).glob("*.npz"))
        if not available:
            continue
        # Ejemplo favorable: el fotograma con más objetos; si no, el fotograma central.
        saved = (
            max(available, key=lambda f: (len(np.load(f)["labels"]), f.name))
            if favorable
            else available[len(available) // 2]
        )
        source = path / "frames/maskrcnn" / row.video_id / (saved.stem + ".jpg")
        with Image.open(source) as image:
            pixels = np.array(image.convert("RGB"))
        axes[i, 0].imshow(pixels)
        axes[i, 1].imshow(pixels)
        descriptions = []
        per_class = {}
        with np.load(saved) as objects:
            for index, (mask, label, score) in enumerate(
                zip(objects["masks"], objects["labels"], objects["scores"])
            ):
                # Capa RGBA: el color de la instancia con transparencia proporcional a la máscara.
                rgba = np.zeros((*mask.shape, 4))
                rgba[:, :, :3] = plt.get_cmap("tab10")(index % 10)[:3]
                rgba[:, :, 3] = mask * 0.38
                axes[i, 1].imshow(rgba)
                key = int(label)
                if key not in per_class:
                    per_class[key] = dict(mask=np.zeros_like(mask), score=0.0, count=0)
                # La unión de máscaras evita contar dos veces los píxeles solapados.
                per_class[key]["mask"] |= mask
                per_class[key]["score"] = max(per_class[key]["score"], float(score))
                per_class[key]["count"] += 1
        for label, entry in sorted(per_class.items(), key=lambda item: -item[1]["mask"].sum()):
            descriptions.append(
                f"{es(labels[label], 'object')} ({entry['count']}): conf. máx. {number(entry['score'])}, "
                f"cobertura {percent(entry['mask'].mean(), 1)}"
            )
        axes[i, 0].set_title(category.replace(" · ", "\n") + "\n" + row.video_id, fontsize=11)
        axes[i, 1].set_title("Máscaras de instancias", fontsize=14)
        axes[i, 1].set_xlabel(
            (
                "\n".join(descriptions[:3])
                if descriptions
                else "Sin detecciones por encima del umbral 0,5"
            ),
            fontsize=10,
        )
        for axis in axes[i]:
            axis.set_xticks([])
            axis.set_yticks([])
        # Cada pareja se guarda también por separado para insertarla en la memoria.
        single, pair_axes = plt.subplots(1, 2, figsize=(10, 3.4))
        for j, axis in enumerate(pair_axes):
            for picture in axes[i, j].images:
                axis.imshow(picture.get_array())
            axis.set_xticks([])
            axis.set_yticks([])
        pair_axes[0].set_title(category.split(" · ")[0] + "\n" + row.video_id, fontsize=11)
        pair_axes[1].set_title("Máscaras de instancias", fontsize=13)
        pair_axes[1].set_xlabel(axes[i, 1].get_xlabel(), fontsize=10)
        single.tight_layout()
        save_figure(single, folder, f"mask_example_{i}.png")
    fig.tight_layout(h_pad=3.0)
    save_figure(fig, folder, "mask_examples.png")


def make_review_sheets(run_id):
    """Una consulta por grupo de test y categoría, con criterio prefijado."""
    path, _ = load_run(run_id)
    meta = pd.read_csv(path / "manifest.csv")
    lookup = meta.set_index("video_id", drop=False)
    methods = ["confidence", "probabilities", "mask_area"]
    reports = {m: checked_json(path / "reports" / (m + "_retrieval.json"), run_id) for m in methods}
    # Primera consulta de cada grupo de test: la regla no depende de los resultados.
    queries = (
        meta.loc[meta.split == "test"]
        .groupby(["category", "group"], sort=True)
        .first()
        .video_id.tolist()
    )
    review_path = path / "qualitative"
    review_path.mkdir(exist_ok=True)
    records = []
    for position, query in enumerate(queries, 1):
        # Hoja de 7 × 5: consulta y criterio arriba; dos filas de candidatos por método.
        fig, axes = plt.subplots(7, 5, figsize=(15, 17))
        for axis in axes.flat:
            axis.axis("off")
        for j, middle in enumerate([False, True]):
            with Image.open(image_path(path, lookup.loc[query], middle)) as image:
                axes[0, j].imshow(image)
            axes[0, j].set_title("CONSULTA " + query, fontsize=9)
        axes[0, 2].text(
            0,
            0.8,
            "Criterio visual\n0: objetos incompatibles\n1: mismo objeto principal\n2: objeto, configuración\ny contexto comparables",
            fontsize=11,
            va="top",
        )
        for method_number, method in enumerate(methods):
            query_report = next(q for q in reports[method]["queries"] if q["video_id"] == query)
            for rank, video in enumerate(query_report["recommendations"], 1):
                axis = axes[1 + method_number * 2 + (rank - 1) // 5, (rank - 1) % 5]
                with Image.open(image_path(path, lookup.loc[video], True)) as image:
                    axis.imshow(image)
                axis.set_title(f"{METHOD_LABELS[method]} · n.º {rank}\n{video}", fontsize=8)
                # Plantilla vacía de valoración; los campos de datos se conservan en inglés.
                records.append(
                    dict(
                        query_id=query,
                        candidate_id=video,
                        method=method,
                        rank=rank,
                        relevance="",
                        reason="",
                        assessor="Visual review; not independent human ratings",
                    )
                )
        fig.suptitle(f"Inspección {position:02d} · consulta {query}", fontsize=15)
        fig.tight_layout()
        save_figure(fig, review_path, f"query_{position:02d}.png")
    pd.DataFrame(records).to_csv(review_path / "judgments_template.csv", index=False)
    write = review_path / "protocol.json"
    from .settings import write_json

    write_json(
        write,
        dict(
            run_id=run_id,
            queries=queries,
            methods=methods,
            rubric={
                "0": "incompatible dominant objects",
                "1": "same dominant object, different configuration/context",
                "2": "same dominant object, comparable configuration and context",
            },
            selection="first video of each test group, all categories",
            limitation="Stills only; assessor sees method names; exploratory content review, not a user study.",
        ),
    )
