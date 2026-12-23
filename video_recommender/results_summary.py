"""Respuesta principal al enunciado y conclusiones calculadas desde los artefactos."""

import json
import pandas as pd
from .settings import load_run, checked_json
from .report_utils import METHOD_NAMES, es, number, percent  # noqa: F401  (METHOD_NAMES se reexporta)

# Única declaración de límites: la memoria y el cuaderno la insertan una vez y remiten a ella.
LIMITS_NOTE = (
    "**Límites de la evaluación.** Se declaran aquí una sola vez y valen para todo el documento. "
    "El test histórico ya se inspeccionó en la versión inicial: sus cifras son retrospectivas, "
    "aunque ninguna selección utiliza el test. Puede haber relaciones de evento entre particiones, "
    "que se estudian con sensibilidades aparte. Precision@10 por categoría mide si los vecinos "
    "comparten actividad, no la similitud percibida por personas. La evaluación humana tiene el "
    'formulario preparado y cero valoraciones: piloto top-5 de seis consultas por conveniencia, '
    'con dos fotogramas estáticos por pareja y métodos ocultos al evaluador, sin doble ciego. '
    'El test externo con 69 vídeos nuevos tiene etiquetas confirmadas por el autor, '
    "no por un revisor independiente."
)


PORTABLE_NOTE = (
    'El cuaderno combina inferencias de demostración, recálculos desde vectores y lectura de '
    'resultados pregenerados. En el ZIP usa imágenes incluidas cuando faltan los vídeos; las '
    'demostraciones pueden diferir de las salidas guardadas. Extraer vídeos exige sus '
    'originales y FFmpeg; las redes necesitan los pesos oficiales. Reejecutarlo no repite todo '
    'el experimento.'
)


def results_summary(run_id="full-v2"):
    """Lee resultados guardados sin recalcular redes ni modificar evidencias."""
    path, config = load_run(run_id)
    selection = checked_json(path / "selection.json", run_id)
    classification = checked_json(
        path / "reports" / (selection["classifier"] + "_classification.json"), run_id
    )
    retrieval = checked_json(
        path / "reports" / (selection["recommender"] + "_retrieval.json"), run_id
    )
    baseline = checked_json(path / "reports/baseline.json", run_id)
    meta = pd.read_csv(path / "manifest.csv")
    mobile = pd.read_csv(path / "mobilenet_timing.csv")
    # size cuenta los vídeos de cada categoría.
    counts = meta.groupby("category").size()
    classifier = METHOD_NAMES.get(selection["classifier"], selection["classifier"])
    final = path / "reports/grouped_cv_v1"
    final_test = None
    # Si existe el modelo final de la validación cruzada, sustituye al histórico en el resumen.
    if (final / "test.json").is_file():
        final_test = json.loads((final / "test.json").read_text(encoding="utf-8"))["final"]["all"]
        final_selection = json.loads((final / "selection.json").read_text(encoding="utf-8"))
        classifier = METHOD_NAMES[final_selection["classifier"]]
    recommender = METHOD_NAMES.get(selection["recommender"], selection["recommender"])
    # Una fila por paso del enunciado: qué se obtuvo y dónde comprobarlo.
    rows = [
        [
            "Datos",
            "; ".join(f"{es(label)}: {count}" for label, count in counts.items()),
            "manifest.csv",
        ],
        [
            "Fotogramas",
            f"{number(mobile.n_frames.sum(), 0)}; {config['vision']['mobilenet_fps']} fps; {config['vision']['mobilenet_size']} x {config['vision']['mobilenet_size']}; nombres consecutivos",
            "vision.extract_frames",
        ],
        [
            "CNN y DataFrame",
            "MobileNetV3; frame, class, confidence",
            "ImageClassifier.predict_directory",
        ],
        [
            "Clasificación de vídeos",
            f"{classifier}; F1 test {percent((final_test or classification['test'])['f1_macro'])}",
            "reports/grouped_cv_v1" if final_test else "selection.json y modelos guardados",
        ],
        [
            "Recomendación",
            f"10 vecinos por coseno; P@10 test {percent(retrieval['precision_at_10'])}",
            "inference.recommend",
        ],
    ]
    transfer = path / "transfer/results.json"
    transfer_text = ""
    # Las filas de los bonus sólo aparecen si sus resultados existen.
    if transfer.exists():
        result = json.loads(transfer.read_text(encoding="utf-8"))
        n_crops = len(
            json.loads((path / "transfer/dataset.json").read_text(encoding="utf-8"))["rows"]
        )
        rows.append(
            [
                "Bonus cabeza nueva",
                f"{n_crops} recortes; extractor congelado; exactitud test {percent(result['metrics']['test']['accuracy'])}",
                "transfer/head.pt y results.json",
            ]
        )
        videos = path / "transfer/video_results.json"
        if videos.exists():
            video_p10 = json.loads(videos.read_text(encoding="utf-8"))["test_p10"]
            transfer_text = (
                f"La cabeza transferida alcanza {percent(result['metrics']['test']['accuracy'])} "
                f"en recortes, pero su P@10 de vídeo es {percent(video_p10)}: "
                "el cambio de recortes a escenas completas resta información y no sustituye al método elegido. "
            )
    mask = path / "maskrcnn_timing.csv"
    if mask.exists():
        total = int(pd.read_csv(mask).n_objects.sum())
        rows.append(
            [
                "Bonus multiinstancia",
                f"{number(total, 0)} instancias; área desde máscaras, no cajas",
                "InstanceSegmenter y objects.csv",
            ]
        )
    comparison_file = path / "reports/comparison.csv"
    mask_text = ""
    if comparison_file.exists():
        comparison = pd.read_csv(comparison_file)
        # idxmax devuelve la fila con la mayor P@10 en test, para explicar por qué no se elige.
        best = comparison.loc[comparison.test_p10.idxmax()]
        if best.method != selection["recommender"]:
            mask_text = (
                f"{METHOD_NAMES.get(best.method, best.method)} obtiene la mayor P@10 en el test histórico "
                f"({percent(best.test_p10)}), pero no se elige porque la selección se hace con validación. "
            )
    accuracy = classification["test"]["accuracy"]
    external_text = ""
    external = path / "reports/external_test_v1/summary.json"
    if external.exists():
        ext = json.loads(external.read_text(encoding="utf-8"))
        external_text = (
            f"En {ext['videos']} vídeos externos nuevos, sin ajustar nada, el modelo final acierta el {percent(ext['accuracy'])} "
            f"y su P@10 es {percent(ext['p10'])}: es la primera estimación no retrospectiva y la más baja. "
        )
    base_accuracy = baseline["test"]["accuracy"]
    origin, historical_text = "por sus resultados de validación. ", ""
    if final_test:
        origin = "por validación cruzada agrupada en desarrollo. "
        historical_text = (
            f"El modelo histórico, elegido con una sola validación, alcanza {percent(accuracy)}. "
            "Conservo el final aunque acierte menos en ese test, porque cambiarlo sería elegir con el test. "
        )
        accuracy = final_test["accuracy"]
    # El texto de conclusiones se compone con cifras leídas de los artefactos, nunca escritas a mano.
    conclusion = (
        f"Elijo {classifier} para clasificar y {recommender} para recomendar, "
        + origin
        + f"La exactitud del clasificador en el test histórico es {percent(accuracy)}, "
        f"frente a {percent(base_accuracy)} de la referencia mayoritaria "
        f"({number(100*(accuracy-base_accuracy))} puntos porcentuales de diferencia). "
        + historical_text
        + f"La P@10 por categoría es {percent(retrieval['precision_at_10'])}, frente a "
        f"{percent(retrieval['random_expected_precision'])} esperado al azar; "
        "indica recuperación de la misma actividad, no similitud fina demostrada por personas. "
        + mask_text
        + transfer_text
        + external_text
        + "Estas cifras se leen con los límites de la evaluación declarados al inicio."
    )
    return (
        pd.DataFrame(
            rows,
            columns=["Paso del enunciado", "Resultado principal", "Implementación o evidencia"],
        ),
        conclusion,
    )
