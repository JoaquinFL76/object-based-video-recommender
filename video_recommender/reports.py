"""Vistas de datos, tablas y redacción de la memoria, el anexo y los paneles del informe."""

import json
from pathlib import Path
import pandas as pd
from jinja2 import Environment, FileSystemLoader, StrictUndefined
from .domain_study import FOLDER as DOMAIN_FOLDER
from .event_study import STUDY_FOLDER
from .experiments import load_features
from .grouped_cv import FOLDER as CV_FOLDER, development, load_final_model
from .modeling import predict_operational
from .nested_evaluation import FOLDER as NESTED_FOLDER
from .report_utils import es, markdown_table, markdown_table as _table, number, percent
from .results_summary import LIMITS_NOTE, METHOD_NAMES, PORTABLE_NOTE, results_summary
from .settings import CATEGORIES

# Mismo diccionario que figures.METHOD_LABELS; importarlo de allí fijaría el backend de matplotlib.
METHOD_LABELS = METHOD_NAMES


# ---------------------------------------------------------------- Plantillas Jinja

TEMPLATES = Path(__file__).with_name("report_templates")
# Jinja2 rellena las plantillas .j2; StrictUndefined hace fallar cualquier dato ausente.
ENVIRONMENT = Environment(
    loader=FileSystemLoader(TEMPLATES), undefined=StrictUndefined,
    autoescape=False, keep_trailing_newline=True,
)
# Las plantillas pueden llamar a number() y percent() para dar formato español.
ENVIRONMENT.globals.update(number=number, percent=percent)


def render_template(name, **data):
    """Falla ante un dato requerido ausente, evitando omisiones silenciosas."""
    return ENVIRONMENT.get_template(name).render(**data)


def render_source(source, **data):
    """Resuelve los campos de una celda, conservando su código en formato multilínea."""
    return ENVIRONMENT.from_string(source).render(**data)


# ---------------------------------------------------------------- Modelo final y aviso de dominio

def final_test_predictions(run_id):
    """Predicciones del modelo final en el test histórico, para figuras y errores."""
    bundle = load_final_model(run_id)
    meta, x, _, _ = load_features(run_id, bundle["method"])
    test = meta.split.eq("test").to_numpy()
    return meta.loc[test, ["video_id", "category", "group"]].assign(
        predicted=predict_operational(bundle["estimator"], x[test])
    )


def final_view(path):
    """Prepara tablas y cifras; devuelve None en ejecuciones sin validación cruzada."""
    folder = path / CV_FOLDER
    if not (folder / "test.json").is_file():
        return None
    read = lambda file: json.loads(file.read_text(encoding="utf-8"))  # noqa: E731
    run_id = path.name
    selection, test, protocol = (read(folder / f"{n}.json") for n in ["selection", "test", "protocol"])
    classification = pd.read_csv(folder / "classification.csv")
    best = classification.sort_values(["f1_mean", "C"], ascending=[False, True]).drop_duplicates("method")
    recommendation = pd.read_csv(folder / "recommendation.csv").set_index("method")
    cv = pd.DataFrame([
        [METHOD_NAMES[r.method], number(r.C, 1), percent(r.f1_mean), percent(r.f1_sd),
         percent(recommendation.p10_mean[r.method]), percent(recommendation.coverage[r.method])]
        for r in best.itertuples()
    ], columns=["Representación", "Mejor C", "F1 medio", "Desv. entre pliegues", "P@10 medio", "Cobertura"])
    chosen = classification.loc[classification.method.eq(selection["classifier"])]
    grid = pd.DataFrame([
        [number(r.C, 1), percent(r.f1_mean), percent(r.f1_sd), number(r.log_loss, 3)] for r in chosen.itertuples()
    ], columns=["C", "F1 medio", "Desv. entre pliegues", "Pérdida logarítmica"])
    rows = []
    for label, key in [("Final: validación cruzada, 347 vídeos", "final"),
                       ("Histórico: una validación, 247 vídeos", "historical")]:
        for scope, name in [("all", "completo"), ("without_related_sources", "sin fuentes relacionadas")]:
            r = test[key][scope]
            rows.append([label, f"{name} ({r['videos']})", percent(r["accuracy"]), percent(r["f1_macro"]),
                         len(r["errors"]), number(r["log_loss"], 3)])
    comparison = pd.DataFrame(rows, columns=["Modelo", "Test histórico", "Exactitud", "F1 macro", "Errores",
                                             "Pérdida logarítmica"])
    predictions = final_test_predictions(run_id)
    wrong = predictions.loc[predictions.category.ne(predictions.predicted), ["video_id", "category", "predicted"]]
    # Las categorías se muestran en español; los identificadores de vídeo no cambian.
    wrong = wrong.assign(category=wrong.category.map(es), predicted=wrong.predicted.map(es))
    wrong.columns = ["Vídeo", "Real", "Predicción"]
    frames = dict(cv=cv, grid=grid, comparison=comparison, errors=wrong.reset_index(drop=True))
    domain = None
    if (path / DOMAIN_FOLDER / "summary.json").is_file():
        domain = read(path / DOMAIN_FOLDER / "summary.json")
        classes = pd.read_csv(path / DOMAIN_FOLDER / "by_class.csv")
        frames["domain"] = pd.DataFrame([
            [es(r.category), f"{r.warned} de {r.videos}", number(r.median_cosine, 3), percent(r.median_max_probability)]
            for r in classes.itertuples()
        ], columns=["Clase ajena", "Avisos", "Coseno mediano", "Probabilidad máxima mediana"])
        domain["by_class"] = classes.set_index("category").warned.to_dict()
    _, meta, dev = development(run_id)
    return dict(
        selection=selection, protocol=protocol, test=test, frames=frames, domain=domain,
        tables={k: markdown_table(f.columns.tolist(), f.values.tolist()) for k, f in frames.items()},
        label=METHOD_NAMES[selection["classifier"]], recommender_label=METHOD_NAMES[selection["recommender"]],
        videos=int(dev.sum()), components=int(meta.loc[dev, "group"].nunique()),
        f1_cv=float(best.f1_mean.iloc[0]), f1_low_C=float(chosen.f1_mean.iloc[0]),
        error_groups=predictions.loc[predictions.category.ne(predictions.predicted), "group"].value_counts().to_dict(),
    )


# ---------------------------------------------------------------- Comparación por eventos

def event_view(path):
    """Carga resultados ya calculados y separa sus poblaciones de evaluación."""
    folder = path / STUDY_FOLDER
    if not (folder / "summary.json").is_file():
        return None
    summary = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
    protocol = json.loads((folder / "protocol.json").read_text(encoding="utf-8"))
    meta = pd.read_csv(folder / "manifest.csv")
    comparison = pd.read_csv(folder / "comparison.csv")
    old = summary["historical"]
    overview = pd.DataFrame([
        ["Histórico", summary["historical_test_videos"],
         METHOD_NAMES[old["classifier"]], percent(old["accuracy"]), percent(old["f1"])],
        ["Eventos conocidos separados", summary["partition_videos"]["test"],
         METHOD_NAMES[summary["classifier"]], percent(summary["classification"]["accuracy"]),
         percent(summary["classification"]["f1_macro"])],
    ], columns=["Comparación", "Vídeos de test", "Clasificador", "Exactitud", "F1 macro"])
    old_rank = json.loads((path / "reports" / (old["recommender"] + "_retrieval.json")).read_text(encoding="utf-8"))
    retrieval_table = pd.DataFrame([
        ["Histórico", summary["historical_test_videos"], METHOD_NAMES[old["recommender"]],
         percent(old["p10"]), percent(old_rank["random_expected_precision"])],
        ["Eventos conocidos separados", summary["partition_videos"]["test"],
         METHOD_NAMES[summary["recommender"]], percent(summary["retrieval"]["precision_at_10"]),
         percent(summary["retrieval"]["random_expected_precision"])],
    ], columns=["Comparación", "Vídeos de test", "Recomendador", "P@10", "Azar"])
    counts = []
    for split in ["train", "validation", "test"]:
        part = meta.loc[meta.split.eq(split)]
        counts.append([es(split, "split"), len(part), part.group.nunique(), part.original_group.nunique()])
    partitions = pd.DataFrame(counts, columns=["Partición", "Vídeos", "Componentes", "Grupos originales"])
    relations = []
    for row in protocol["relations"]:
        part = meta.loc[meta.original_group.isin(row["groups"])]
        relations.append([
            " / ".join(row["groups"]), row["basis"],
            " / ".join(es(split, "split") for split in sorted(part.historical_split.unique())),
            es(part.split.iloc[0], "split"),
        ])
    relation_table = pd.DataFrame(relations, columns=["Relación", "Criterio", "Antes", "Ahora"])
    detail = comparison[["method", "selected_C", "validation_f1", "validation_p10",
                         "test_accuracy", "test_f1", "test_p10"]].copy()
    detail["method"] = detail.method.map(METHOD_NAMES)
    detail["selected_C"] = detail.selected_C.map(lambda value: number(value, 1))
    for column in detail.columns[2:]:
        detail[column] = detail[column].map(percent)
    detail.columns = ["Método", "C", "F1 validación", "P@10 validación",
                      "Exactitud en test", "F1 en test", "P@10 en test"]
    frames = dict(overview=overview, retrieval=retrieval_table, partitions=partitions,
                  relations=relation_table, methods=detail)
    return dict(
        summary=summary, protocol=protocol, frames=frames,
        tables={key: markdown_table(frame.columns.tolist(), frame.values.tolist())
                for key, frame in frames.items()},
        classifier_label=METHOD_NAMES[summary["classifier"]],
        recommender_label=METHOD_NAMES[summary["recommender"]],
        classifier_ties=[METHOD_NAMES[name] for name in comparison.loc[
            comparison.validation_f1.eq(comparison.validation_f1.max()), "method"
        ]],
    )


def event_markdown(path):
    view = event_view(path)
    # Todos los datos se pasan a la plantilla por nombre; la plantilla sólo redacta.
    return render_template("events.md.j2", **view) if view else ""


def event_html(path):
    view = event_view(path)
    if not view:
        return ""
    tables = {key: frame.to_html(index=False, escape=True) for key, frame in view["frames"].items()}
    return render_template("events.html.j2", **view, html_tables=tables)


# ---------------------------------------------------------------- Evaluación anidada y diversidad

def quality_view(path):
    """Distingue evaluación del procedimiento y rendimiento del modelo final guardado."""
    folder = path / NESTED_FOLDER
    if not (folder / "summary.json").is_file():
        return None
    summary = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
    c = summary["classification"]
    classification = pd.DataFrame([
        ["Exactitud por clip", percent(c["accuracy"])],
        ["F1 macro de predicciones externas", percent(c["f1_macro"])],
        ["Exactitud media por componente", percent(c["component_mean_accuracy"])],
        ["Referencia mayoritaria elegida dentro de cada pliegue", percent(c["majority_accuracy"])],
        ["Pérdida logarítmica externa", number(c["log_loss"], 3)],
    ], columns=["Medida anidada", "Resultado"])
    predictions = pd.read_csv(folder / "outer_predictions.csv")
    selections = json.loads((folder / "selections.json").read_text(encoding="utf-8"))
    rows = []
    for selection in selections:
        part = predictions.loc[predictions.outer_fold.eq(selection["outer_fold"])]
        rows.append([selection["outer_fold"] + 1, len(part), part.group.nunique(),
                     METHOD_NAMES[selection["classifier"]], number(selection["C"], 1),
                     percent(part.category.eq(part.predicted).mean()), METHOD_NAMES[selection["recommender"]]])
    folds = pd.DataFrame(rows, columns=["Pliegue", "Vídeos", "Componentes", "Clasificador", "C", "Exactitud", "Recomendador"])
    diversity = pd.DataFrame([
        [label, percent(values["p10"]), percent(values["component_mean_p10"]),
         number(values["mean_distinct_groups"]), percent(values["coverage"])]
        for key, label in [("base", "Top-10 base"), ("diversified", "Máximo un clip por componente")]
        for values in [summary["retrieval"][key]]
    ], columns=["Variante", "P@10 por clip", "P@10 por componente", "Fuentes distintas", "Cobertura"])
    frequencies = pd.DataFrame(selections).groupby(["classifier", "C"]).size()
    stability = "; ".join(
        METHOD_NAMES[method] + ", C = " + number(c, 0) + ": " + str(count) + " de " + str(len(selections))
        for (method, c), count in frequencies.items()
    )
    errors = predictions.loc[predictions.category.ne(predictions.predicted)]
    error_groups = errors.groupby("group").size().to_dict()
    error_reading = "; ".join(str(count) + " de " + str(len(errors)) + " en " + group
                              for group, count in sorted(error_groups.items())) or "Sin errores"
    compact = pd.DataFrame([
        ["Exactitud anidada", percent(c["accuracy"])],
        ["F1 macro anidado", percent(c["f1_macro"])],
        ["P@10 base / fuentes distintas", percent(summary["retrieval"]["base"]["p10"]) + " / "
         + number(summary["retrieval"]["base"]["mean_distinct_groups"])],
        ["P@10 diversificada / fuentes distintas", percent(summary["retrieval"]["diversified"]["p10"]) + " / "
         + number(summary["retrieval"]["diversified"]["mean_distinct_groups"])],
    ], columns=["Medida en desarrollo", "Resultado"])
    error_frame = errors[["video_id", "category", "predicted", "group"]].copy()
    error_frame["category"] = error_frame.category.map(es)
    error_frame["predicted"] = error_frame.predicted.map(es)
    error_frame.columns = ["Vídeo", "Real", "Predicción", "Componente"]
    grid_file = path / "reports/grouped_cv_v1/classification.csv"
    c_reading = ""
    if grid_file.is_file():
        grid = pd.read_csv(grid_file)
        grid = grid.loc[grid.method.eq("probabilities") & grid.C.ge(1)].sort_values("C")
        c_reading = ("En la validación cruzada de desarrollo, entre C = 1 y C = 1.000, el F1 medio va de "
                     + percent(grid.f1_mean.min()) + " a " + percent(grid.f1_mean.max())
                     + ". Es una zona de rendimiento próximo, no una equivalencia estadística demostrada. "
                     + "La pérdida logarítmica pasa de " + number(grid.log_loss.iloc[0], 3)
                     + " a " + number(grid.log_loss.iloc[-1], 3)
                     + ". C = 100 es el máximo de F1 según la regla fijada, no un óptimo universal; "
                     + "la pérdida logarítmica no se usa para sustituir esa regla.")
    frames = dict(classification=classification, folds=folds, diversity=diversity,
                  compact=compact, errors=error_frame)
    return dict(summary=summary, stability=stability, error_reading=error_reading, c_reading=c_reading, frames=frames,
                tables={key: markdown_table(frame.columns.tolist(), frame.values.tolist()) for key, frame in frames.items()})


def quality_markdown(path):
    """La redacción permanece en una plantilla compartida con la memoria."""
    view = quality_view(path)
    return render_template("quality.md.j2", **view) if view else ""


def quality_html(path):
    """Vista abreviada del mismo cálculo para el informe navegable."""
    view = quality_view(path)
    if not view:
        return ""
    return ('<section class="panel"><h2>Evaluación anidada y diversidad por fuente</h2>'
            '<p>Selección en pliegues internos; evaluación en componentes externas. '
            'Sólo desarrollo: no sustituye al test externo ni cambia el modelo final.</p>'
            + view["frames"]["classification"].to_html(index=False, escape=True)
            + view["frames"]["diversity"].to_html(index=False, escape=True)
            + '<p>Los intervalos y las selecciones por pliegue se explican en la memoria y el cuaderno. '
            'P@10 sigue siendo una aproximación por categoría, no similitud juzgada por personas.</p></section>')


# ---------------------------------------------------------------- Análisis complementarios de robustez

def section(context):
    """Sección de análisis complementarios del anexo; vacía si faltan sus artefactos."""
    from .report_utils import markdown_table, percent
    from .report_utils import number
    from .figures import METHOD_LABELS

    path = context["path"]
    folder = path / "reports/post_audit"
    if not (folder / "transfer_diagnostics.json").exists():
        return ""
    sensitivity = pd.read_csv(path / "reports/sensitivity_comparison.csv")
    selected = context["selection"]["classifier"]
    chosen = sensitivity.loc[sensitivity.method.eq(selected)]
    text = """## Análisis complementarios de robustez

Estos análisis se añadieron tras una revisión técnica que reprodujo
las métricas y las salidas de inferencia guardadas y señaló dos reservas: posibles
relaciones de evento con el test y redundancia del catálogo. No modifican los modelos
históricos ni constituyen una evaluación confirmatoria. La revisión de imágenes y de
posibles duplicados no la hizo un evaluador humano independiente.

**Independencia por evento.** El cribado complementario usa embeddings MobileNetV3
de 960 dimensiones sobre la primera y la miniatura central de cada clip. Se ordenan
todas las parejas entre particiones por el máximo coseno de sus cuatro combinaciones.
Es un mecanismo de búsqueda de candidatos, sin umbral validado de duplicación.
HorseRiding g23/g24 muestra caballo blanco, jinete y playa visualmente coherentes:
es una probable fuente o evento compartido. Rowing g03/g17 comparte indicios de emisión
y contexto de regata, pero el logotipo no demuestra que sea la misma competición.
Otros candidatos de alto coseno permanecen sin resolver; no se afirma exhaustividad.

![Parejas ilustrativas: coincidencia Biking; probable fuente HorseRiding; posible emisión Rowing.](assets/figures/semantic_events.png)

La sensibilidad semantic_events excluye HorseRiding g23 de entrenamiento y, además, Rowing g03
del catálogo de recuperación. cumulative_events añade las exclusiones anteriores de
Biking g11 y HorseRiding g10. C se sigue eligiendo por validación. Se conservan sus consultas
de validación y test: quitar un grupo del catálogo no crea un test ciego ni elimina toda
posible dependencia entre validación y prueba. Estos resultados son exploratorios.

"""
    text += (
        markdown_table(
            ["Sensibilidad", "Vídeos de entrenamiento", "Exactitud test", "F1 test", "P@10 test"],
            [
                [
                    r.scenario,
                    str(r.train_videos),
                    percent(r.test_accuracy),
                    percent(r.test_f1_macro),
                    percent(r.test_p10),
                ]
                for r in chosen.itertuples()
            ],
        )
        + "\n\n"
    )
    variants = pd.read_csv(folder / "retrieval_variants.csv")
    test = variants.loc[variants.split.eq("test")]
    text += """**Diversidad y empates.** El catálogo contiene 433 clips y 73 grupos efectivos.
Un grupo no equivale necesariamente a una única grabación original; tampoco los clips
equivalen a 433 eventos independientes. Hay cinco grupos de test por categoría.
La variante diversificada permite un máximo de un clip por grupo relacionado y se activa
con la opción recommend --diversify. Las dos variantes de esta tabla aplican la misma exclusión
conservadora de grupos relacionados; por ello la base de la tabla puede diferir del histórico.
No se utiliza la categoría para ordenar. Se informa cobertura y todos los ceros cuentan.

"""
    text += (
        markdown_table(
            ["Método", "Variante", "P@10 test", "Grupos/top-10", "Cobertura"],
            [
                [
                    METHOD_LABELS[r.method],
                    "1/grupo" if r.diversify else "Base",
                    percent(r.p10),
                    number(r.mean_groups),
                    percent(r.coverage),
                ]
                for r in test.itertuples()
            ],
        )
        + "\n\n"
    )
    text += (
        markdown_table(
            ["Método", "Consultas con empates en top-10", "Porcentaje sobre cubiertas"],
            [
                [
                    METHOD_LABELS[r.method],
                    f"{r.tied_queries}/{r.covered_queries}",
                    percent(r.tied_queries / r.covered_queries),
                ]
                for r in test.loc[~test.diversify].itertuples()
            ],
        )
        + "\n\n"
    )
    text += """Se consideran empates diferencias de coseno menores o iguales a 1e-12 entre
vecinos consecutivos. Se mantiene explícitamente el orden del catálogo como desempate
histórico reproducible. Los vectores dispersos pueden tener coseno 1 sin garantizar una
similitud visual fina; no es confianza calibrada. Desempatar con otro vector sería un
método híbrido nuevo que requeriría evaluación separada.

**Incertidumbre de diferencias.** Se comparan diferencias emparejadas de P@10 en
validación, con 2.000 remuestreos de grupos dentro de cada categoría, conservando todos
los clips de cada grupo muestreado. Son sólo 15 grupos. Los intervalos de métodos
individuales no sustituyen al intervalo de su diferencia. No se cambia el ganador histórico.

"""
    paired = json.loads((folder / "paired_bootstrap.json").read_text(encoding="utf-8"))["comparisons"]
    text += (
        markdown_table(
            ["Diferencia del elegido frente a", "Delta P@10", "IC 95 % por grupos"],
            [
                [
                    METHOD_LABELS[r["alternative"]],
                    f"{number(100*r['delta_p10'])} pp",
                    f"[{number(100*r['ci95'][0])}; {number(100*r['ci95'][1])}] pp",
                ]
                for r in paired
            ],
        )
        + "\n\n"
    )
    diagnostics = json.loads((folder / "transfer_diagnostics.json").read_text(encoding="utf-8"))
    classification_gap = json.loads((folder / "classification_paired_bootstrap.json").read_text(encoding="utf-8"))
    low_gap, high_gap = classification_gap["ci95"]
    text += (
        f"En clasificación, {METHOD_LABELS[classification_gap['selected']]} frente al segundo por validación, "
        f"{METHOD_LABELS[classification_gap['runner_up']]}, presenta una diferencia de F1 macro de "
        f"{number(100*classification_gap['delta_f1_macro'])} pp, IC 95 % "
        f"[{number(100*low_gap)}; {number(100*high_gap)}] pp, con los mismos 15 grupos de validación. "
        "Se remuestrean predicciones emparejadas sin reentrenar: el intervalo no incluye "
        "variabilidad de entrenamiento ni acredita superioridad universal.\n\n"
    )
    means = pd.read_csv(folder / "transfer_category_means.csv")
    text += (
        "**Diagnóstico de la cabeza transferida.** Probabilidad media por categoría de vídeo:\n\n"
    )
    text += (
        markdown_table(
            ["Categoría", "persona", "bicicleta", "barco", "caballo"],
            [
                [
                    es(r.category),
                    *[
                        number(getattr(r, label), 3)
                        for label in ["person", "bicycle", "boat", "horse"]
                    ],
                ]
                for r in means.itertuples()
            ],
        )
        + "\n\n"
    )
    low, high = diagnostics["accuracy_wilson95"]
    text += (
        f"La exactitud del test de recortes es {diagnostics['crop_test_correct']}/{diagnostics['crop_test_n']} "
        f"({percent(diagnostics['accuracy'])}), con IC de Wilson 95 % [{percent(low)}; {percent(high)}]. "
        "Este intervalo corresponde a exactitud, no a F1 macro. "
        f"El coseno medio del décimo vecino de vídeo es {number(diagnostics['mean_tenth_cosine'], 3)}: "
        "el espacio de cuatro objetos tiene poca resolución para ordenar escenas dentro de una actividad. "
        "La softmax obliga a elegir entre cuatro objetos incluso ante fondo u objetos desconocidos. "
        "Una clase de fondo o una salida multietiqueta exigirían nuevos ejemplos y anotaciones; "
        "no se añaden sin un experimento específico.\n\n"
    )
    cache = folder / "frame_cache_full_audit.json"
    if cache.exists():
        audit = json.loads(cache.read_text(encoding="utf-8"))
        text += (
            f"**Procedencia de fotogramas.** Se reextrajeron los {audit['videos']} clips con el extractor v2 "
            f"y se compararon los {number(audit['frames'], 0)} fotogramas, su numeración y sus píxeles decodificados. "
            f"Estado: {'superada' if audit['status'] == 'passed' else audit['status']}. Se conserva la ruta histórica de la caché para mantener su procedencia; "
            "no se ha sustituido una verificación por un cambio de marcadores. Esto verifica equivalencia "
            "de entrada; no se presenta como otra inferencia CNN de todo el catálogo.\n\n"
        )
    text += """**Entrega y límites de uso.** La validación del evaluador es de sólo lectura;
las consultas escriben en session, fuera de los archivos originales del manifiesto.
La secuencia completa de uso se comprueba antes y después con el verificador de integridad.
La validación técnica certifica las comprobaciones ejecutadas, no independencia científica.
La CLI sigue asignando una de las tres categorías a un vector no nulo; sus probabilidades
no están calibradas y la probabilidad máxima no separa consultas ajenas. Como aviso, classify y
recommend comparan el coseno con el vecino de entrenamiento más próximo con el mínimo observado
en validación, sin usar el test. Es una señal descriptiva, no un detector calibrado: medir su
cobertura y sus errores requiere negativos externos etiquetados.
Las tablas completas, candidatos, revisiones y métodos reproducibles se incluyen en
reports/post_audit y sensitivity_summary.json.

"""
    return text


def html_panel(context):
    import base64
    from nbconvert.filters import markdown2html

    rendered = markdown2html(section(context))
    image = context["path"] / "reports/documentos/assets/figures/semantic_events.png"
    if image.exists():
        rendered = rendered.replace(
            "assets/figures/semantic_events.png",
            "data:image/png;base64," + base64.b64encode(image.read_bytes()).decode(),
        )
    return (
        "<details><summary>Análisis complementarios: eventos, diversidad e incertidumbre</summary>"
        + rendered
        + "</details>"
    )


# ---------------------------------------------------------------- Memoria y anexo

def _json(path):
    """Lee un JSON si existe; devuelve None para las secciones opcionales."""
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None



def external_reference(path, metadata=None):
    """Referencia constante elegida sólo en desarrollo; el test sólo se usa para puntuar.

    La proporción de la clase más frecuente del test se devuelve por separado como
    descripción de su composición, no como una referencia entrenada en desarrollo.
    """
    source = path / "reports/external_test_v1/videos.csv"
    if not source.is_file():
        return None
    meta = pd.read_csv(path / "manifest.csv") if metadata is None else metadata
    development = meta.loc[meta.split.isin(["train", "validation"])]
    if development.empty:
        raise ValueError("La referencia externa necesita vídeos de desarrollo")
    majority = development.category.mode().iloc[0]
    external = pd.read_csv(source)
    if external.empty:
        raise ValueError("El test externo está vacío")
    return dict(
        development_class=str(majority), development_label=es(majority),
        development_videos=len(development),
        development_accuracy=float(external.category.eq(majority).mean()),
        test_majority_share=float(external.category.value_counts().max() / len(external)),
    )


def main_tables(c):
    """Prepara las tablas obligatorias desde los mismos artefactos canónicos."""
    meta = c["meta"]
    # unstack pasa las particiones a columnas: una fila por categoría.
    counts = meta.groupby(["category", "split"]).size().unstack(fill_value=0)
    errors = pd.read_csv(c["path"] / "reports" / (c["selection"]["classifier"] + "_test_predictions.csv"))
    errors = errors.loc[errors.category.ne(errors.predicted)]
    primary, conclusion = results_summary(c["config"]["run_id"])
    tables = dict(
        response=_table(primary.columns.tolist(), primary.values.tolist()),
        data=_table(["Categoría", "Entrenamiento", "Validación", "Test", "Total"], [
            [es(category), *[int(counts.loc[category, split]) for split in ["train", "validation", "test"]],
             int(meta.category.eq(category).sum())] for category in CATEGORIES
        ]),
        methods=_table(["Método", "F1 val.", "F1 test", "P@10 val.", "P@10 test", "Vectores nulos"], [
            [METHOD_LABELS[row.method], percent(row.validation_f1_macro), percent(row.test_f1_macro),
             percent(row.validation_p10), percent(row.test_p10), row.zero_vectors]
            for row in c["comparison"].itertuples()
        ]),
        partitions=_table(["Partición", "Vídeos", "Exactitud", "F1 macro"], [
            [es(split, "split"), len(meta.loc[meta.split.eq(split)]), percent(c["classifier"][split]["accuracy"]),
             percent(c["classifier"][split]["f1_macro"])] for split in ["train", "validation", "test"]
        ]),
        errors=_table(["Vídeo", "Real", "Predicción"], [
            [row.video_id, es(row.category), es(row.predicted)] for row in errors.itertuples()
        ]) if len(errors) else "No hubo errores en este test pequeño; esto no implica perfección fuera de él.",
    )
    q = c["qualitative"]
    tables["qualitative"] = _table(["Método", "nDCG@10 del pool", "P@10 estricta", "P@10 aceptable"], [
        [METHOD_LABELS[method], number(row["ndcg_at_10"], 3), percent(row["strict_precision_at_10"]),
         percent(row["acceptable_precision_at_10"])] for method, row in q.get("methods", {}).items()
    ])
    return tables, conclusion, len(errors)


def bonus_data(path, tables, reference):
    """Carga el bonus sólo cuando se ejecutó; mantiene separados recortes y vídeos."""
    result = _json(path / "transfer/results.json")
    video = _json(path / "transfer/video_results.json")
    if not result:
        return None, None, {}, ""
    from .pedagogy import architecture_rows, training_reading
    dataset = pd.DataFrame(_json(path / "transfer/dataset.json")["rows"])
    sizes = dataset.groupby(["split", "label"]).size()
    facts = dict(
        crops=len(dataset), classes=dataset.label.nunique(),
        per_class=int(dataset.groupby("label").size().min()),
        train_per_class=int(sizes.loc["train"].min()),
        validation_per_class=int(sizes.loc["validation"].min()),
        test_per_class=int(sizes.loc["test"].min()),
    )
    tables["architecture"] = _table(["Etapa", "Configuración comprobada"], architecture_rows(path))
    tables["transfer"] = _table(["Partición de objetos", "Recortes", "Exactitud", "F1 macro"], [
        [es(split, "split"), data["n"], percent(data["accuracy"]), percent(data["f1_macro"])]
        for split, data in result["metrics"].items()
    ])
    if video:
        tables["transfer_video"] = _table(["Representación", "F1 val. vídeos", "F1 test vídeos", "P@10 test vídeos"], [
            ["Cabeza de cuatro objetos", percent(video["classification"]["validation"]["f1_macro"]),
             percent(video["classification"]["test"]["f1_macro"]), percent(video["test_p10"])],
            ["Probabilidades ImageNet (histórico)", percent(reference["classifier"]["validation"]["f1_macro"]),
             percent(reference["classifier"]["test"]["f1_macro"]), percent(reference["retrieval"]["precision_at_10"])],
        ])
        errors = pd.read_csv(path / "transfer/video_test_predictions.csv")
        errors = errors.loc[errors.category.ne(errors.predicted)]
        facts["video_errors"] = len(errors)
        tables["transfer_errors"] = _table(["Vídeo", "Real", "Predicción"], [
            [row.video_id, es(row.category), es(row.predicted)] for row in errors.head(5).itertuples()
        ])
    return result, video, facts, training_reading(path)


def study_data(path, tables):
    """Calcula lecturas de cobertura y presupuesto sin modificar sus resultados."""
    folder = path / "reports/revision_profesor_20261118"
    study = _json(folder / "study.json")
    if not study:
        return None, {}
    candidate = study["development_refit"]
    tables["development"] = _table(
        ["Ajuste", "Vídeos de desarrollo usados", "Exactitud de prueba histórica", "F1 macro de prueba histórica"],
        [["Referencia", candidate["historical_train_videos"], percent(candidate["historical_accuracy"]), percent(candidate["historical_f1_macro"])],
         ["Receta fijada, desarrollo completo", candidate["train_videos"], percent(candidate["accuracy"]), percent(candidate["f1_macro"])]],
    )
    curve = pd.read_csv(folder / "head_curve.csv")
    candidates = pd.read_csv(folder / "head_candidates.csv")
    # Cuánto baja la pérdida de validación en las diez últimas épocas de cada candidato.
    drops = [float(part.validation_loss.iloc[-11] - part.validation_loss.iloc[-1])
             for _, part in curve.groupby("weight_decay")]
    return study, dict(
        last_epoch=int(curve.epoch.max()), at_limit=bool(candidates.best_epoch.eq(curve.epoch.max()).all()),
        minimum_drop=min(drops), maximum_drop=max(drops),
        original_loss=float(curve.loc[curve.weight_decay.eq(0.0001) & curve.epoch.eq(60), "validation_loss"].iloc[0]),
    )


def make_memory(c, template="memory.md.j2"):
    """Renderiza la memoria o el anexo con datos requeridos y opcionales explícitos."""
    path, meta = c["path"], c["meta"]
    tables, conclusion, errors = main_tables(c)
    transfer, transfer_video, crop, training = bonus_data(path, tables, c)
    study, budget = study_data(path, tables)
    timing = _json(path / "reports/demonstration_timing.json")
    if timing:
        timing = timing["values"]
        tables["timing"] = _table(["Camino medido en el cuaderno", "Tiempo"], [
            [("Extraer" if timing["real_extraction"] else "Preparar") + f" {timing['demo_frames']} fotogramas de demostración", f"{number(timing['extraction_seconds'])} s"],
            ["Cargar MobileNet y clasificar ese directorio", f"{number(timing['mobile_load_and_inference_seconds'])} s"],
            ["Cargar Mask R-CNN e inferir un fotograma", f"{number(timing['mask_load_and_single_frame_seconds'])} s"],
            ["Recomendar por ID (20 repeticiones), p50 / p95", f"{number(timing['catalogue_p50_ms'])} / {number(timing['catalogue_p95_ms'])} ms"],
        ])
    activation = ""
    if (path / "reports/pedagogy/activations.json").is_file():
        from .pedagogy import activation_reading
        activation = activation_reading(path)
    from .reports import quality_markdown, quality_view
    from .reports import section
    facts = dict(
        clips=len(meta), candidates=len(meta) + len(pd.read_csv(path / "duplicates.csv")),
        duplicates=len(pd.read_csv(path / "duplicates.csv")), test_clips=int(meta.split.eq("test").sum()),
        test_groups=meta.loc[meta.split.eq("test")].group.nunique(), errors=errors,
        mobile_frames=int(c["mobile_timing"].n_frames.sum()), mask_frames=int(c["mask_timing"].n_frames.sum()),
        mask_instances=int(c["mask_timing"].n_objects.sum()),
        mobile_minutes=float(c["mobile_timing"].seconds.sum()/60), mask_minutes=float(c["mask_timing"].seconds.sum()/60),
    )
    return render_template(
        template, c=c, external=_json(path / "reports/external_test_v1/summary.json"),
        external_protocol=_json(path / "reports/external_test_v1/protocol.json"), confirmation=_json(path / "reports/transfer_confirmation_v1/summary.json"), quality_section=quality_markdown(path), quality=quality_view(path), final=final_view(path), facts=facts, tables=tables, classifier=c["classifier"],
        retrieval=c["retrieval"], selection=c["selection"], labels=METHOD_LABELS,
        limits_note=LIMITS_NOTE, portable_note=PORTABLE_NOTE, external_reference=external_reference(path, meta),
        conclusion=conclusion, qual=c["qualitative"],
        transfer=transfer, transfer_video=transfer_video, crop=crop,
        training_reading=training, activation_reading=activation,
        study=study, budget=budget, timing=timing,
        cache=_json(path / "reports/frame_cache_audit.json"),
        near=_json(path / "reports/near_duplicates_summary.json"),
        robustness_section=section(c), event_section=event_markdown(path), event=event_view(path),
    )
