"""Clasificación y recomendación desde modelos guardados, sin reentrenar."""

from pathlib import Path
import numpy as np
from .settings import ROOT, load_run, digest_file, write_json
from .vision import ImageClassifier, InstanceSegmenter, extract_frames, mobilenet_vectors
from .experiments import load_features
from .modeling import load_model, selected_method
from .core import neighbors


def related_catalogue(meta, links):
    """Une fuentes relacionadas transitivamente sin modificar el catálogo recibido.

    Conserva las uniones ya presentes y produce etiquetas estables independientes
    del orden de parejas. Los grupos desconocidos no añaden filas al catálogo.
    """
    result = meta.copy()
    # Estructura «unión-búsqueda»: cada grupo apunta a un representante; los unidos comparten raíz.
    parents = {}

    def find(group):
        """Obtiene el representante estable de un grupo conocido o nuevo."""
        parents.setdefault(group, group)
        # Se sube hasta la raíz y se acorta el camino para las búsquedas siguientes.
        while parents[group] != group:
            parents[group] = parents[parents[group]]
            group = parents[group]
        return group

    def union(groups):
        """Une una lista de nombres preservando un representante determinista."""
        roots = sorted({find(group) for group in groups})
        for root in roots[1:]:
            parents[root] = roots[0]

    # Primero se conservan las uniones del catálogo y después se añaden las parejas revisadas.
    for _, part in result.groupby("group", sort=False):
        union(part.original_group.tolist())
    for pair in links:
        union(pair)
    components = {}
    for group in list(parents):
        components.setdefault(find(group), set()).add(group)
    names = {
        group: ("related:" + ":".join(sorted(members)) if len(members) > 1 else group)
        for members in components.values()
        for group in members
    }
    # map sustituye cada grupo original por el nombre de su componente.
    result["group"] = result.original_group.map(names)
    return result


def query_vector(run_id, method, video_id=None, video=None):
    """Obtiene vector, catálogo y exclusiones desde un ID o un archivo.

    Para archivos crea evidencias bajo session/queries; no reentrena modelos.
    Rechaza fuentes ausentes o identificadores desconocidos.
    """
    path, config = load_run(run_id)
    meta, x, labels, marker = load_features(run_id, method)
    # Fuentes relacionadas confirmadas en las auditorías: se excluyen igual que el propio grupo.
    review = path / "reports/near_duplicates_visual_review.json"
    if review.exists():
        import json

        meta = related_catalogue(
            meta, json.loads(review.read_text(encoding="utf-8")).get("confirmed_group_links", [])
        )
    semantic_review = path / "reports/post_audit/semantic_review.json"
    if semantic_review.exists():
        import json

        links = json.loads(semantic_review.read_text(encoding="utf-8")).get(
            "operational_conservative_group_links", []
        )
        meta = related_catalogue(meta, links)
    if video_id:
        indices = np.flatnonzero((meta.video_id == video_id).to_numpy())
        if not len(indices):
            raise ValueError("Vídeo desconocido")
        index = indices[0]
        return x[index], meta, x, meta.iloc[index].group, video_id
    if not video:
        raise ValueError("Se requiere un identificador o un archivo")
    source = Path(video).resolve()
    if not source.is_file():
        raise FileNotFoundError(f"No existe el vídeo: {source}")
    # Un archivo nuevo se procesa en session/queries/<huella>, separado de los datos de la práctica.
    digest = digest_file(source)
    folder = path / "session" / "queries" / digest[:16] / method
    if method.startswith("mask_"):
        files = extract_frames(source, folder / "frames", fps=1, size=(320, 240))
        detector = InstanceSegmenter()
        predictions, index, confidence, area = detector.predict_directory(files[0].parent)
        predictions.to_csv(folder / "objects.csv", index=False)
        index.to_csv(folder / "frame_index.csv", index=False)
        vector = area if method == "mask_area" else confidence
    else:
        files = extract_frames(source, folder / "frames", fps=2)
        detector = ImageClassifier()
        vector = mobilenet_vectors(detector.probabilities(files))[method]
    # Si el archivo ya está en el catálogo, se excluyen él y su grupo de las recomendaciones.
    matches = meta.loc[meta.sha256 == digest]
    group = matches.group.iloc[0] if len(matches) else None
    known_id = matches.video_id.iloc[0] if len(matches) else None
    return np.asarray(vector), meta, x, group, known_id


def nearest_train_cosines(queries, groups, meta, x):
    """Coseno máximo de cada consulta con entrenamiento, sin vecinos de su misma fuente.

    Opera con matrices normalizadas en una sola multiplicación; equivale a pedir
    un vecino a neighbors() por consulta, pero sin repetir el recorrido del catálogo.
    """
    train = meta.split.eq("train").to_numpy() & (np.linalg.norm(x, axis=1) > 0)
    # Con vectores de norma 1, el producto matricial (@) da directamente los cosenos.
    catalogue = x[train] / np.linalg.norm(x[train], axis=1, keepdims=True)
    queries = np.atleast_2d(np.asarray(queries, dtype=float))
    if np.any(np.linalg.norm(queries, axis=1) == 0):
        raise ValueError("El vídeo no tiene características utilizables")
    scores = (queries / np.linalg.norm(queries, axis=1, keepdims=True)) @ catalogue.T
    # Comparación por «broadcasting»: matriz consultas × catálogo que marca la misma fuente.
    same_source = np.asarray(groups, dtype=object)[:, None] == meta.group.to_numpy()[train][None, :]
    scores[same_source] = -np.inf
    return scores.max(axis=1)


def domain_check(vector, meta, x, group):
    """Compara la consulta con el rango de similitud observado en validación.

    La referencia es el menor coseno entre cada vídeo de validación y su vecino
    de entrenamiento más próximo de otra fuente; el test no interviene. Es un aviso
    descriptivo, no un detector calibrado: un vídeo ajeno con objetos parecidos a
    los del catálogo puede quedar dentro del rango.
    """
    rows = meta.split.eq("validation").to_numpy() & (np.linalg.norm(x, axis=1) > 0)
    # Umbral: el menor coseno al vecino de entrenamiento observado en validación.
    reference = float(nearest_train_cosines(x[rows], meta.group.to_numpy()[rows], meta, x).min())
    nearest = float(nearest_train_cosines(vector, [group], meta, x)[0])
    outside = nearest < reference
    return dict(
        nearest_train_cosine=nearest,
        validation_minimum_cosine=reference,
        outside_validation_range=bool(outside),
        domain_note=(
            "La consulta se parece al catálogo menos que cualquier vídeo de validación: "
            "probablemente queda fuera de las tres categorías y el resultado no es fiable."
            if outside
            else "Similitud dentro del rango observado en validación; no garantiza pertenencia al dominio."
        ),
    )


def classify(run_id="full-v2", method=None, video_id=None, video=None):
    """Clasifica un vector no nulo con el modelo final o con el histórico de un método.

    Devuelve categoría y probabilidades sin calibrar; guarda la consulta en
    session/last_classification.json y rechaza vectores sin objetos.
    """
    from .grouped_cv import load_final_model

    # Sin método explícito responde el modelo final; con --method, el histórico de ese método.
    bundle = load_final_model(run_id) if method is None else None
    if bundle is None:
        method = method or selected_method(run_id, "classify")
        bundle, _, _ = load_model(run_id, method)
    method = bundle["method"]
    vector, meta, x, group, known_id = query_vector(run_id, method, video_id, video)
    if np.linalg.norm(vector) == 0:
        raise ValueError("No se detectaron objetos: usar un método MobileNet para esta consulta")
    model = bundle["estimator"]
    # predict_proba devuelve una probabilidad por clase; reshape crea una matriz de una fila.
    probabilities = model.predict_proba(vector.reshape(1, -1))[0]
    result = dict(
        run_id=run_id,
        method=method,
        model=bundle.get("training", "histórico: 247 vídeos de entrenamiento"),
        video_id=known_id,
        category=str(model.classes_[probabilities.argmax()]),
        probabilities={str(c): float(p) for c, p in zip(model.classes_, probabilities)},
        probabilities_are_calibrated=False,
        **domain_check(vector, meta, x, group),
    )
    path, _ = load_run(run_id)
    write_json(path / "session/last_classification.json", result)
    return result


def recommend(run_id="full-v2", method=None, video_id=None, video=None, diversify=False):
    """Devuelve diez vecinos por coseno excluyendo la fuente conocida.

    La diversificación opcional limita a un resultado por grupo relacionado.
    Guarda sólo resultados de sesión; falla si faltan candidatos válidos.
    """
    method = method or selected_method(run_id, "recommend")
    vector, meta, x, group, known_id = query_vector(run_id, method, video_id, video)
    result = neighbors(
        vector,
        x,
        meta,
        exclude_id=known_id,
        exclude_group=group,
        max_per_group=1 if diversify else None,
    )
    # Ruta original sólo si existe; la entrega portable no incluye los vídeos de UCF101.
    result["original"] = [
        str(p) if (ROOT / p).is_file() else "no incluido en la entrega" for p in result.path
    ]
    result.attrs["domain"] = domain_check(vector, meta, x, group)
    path, _ = load_run(run_id)
    (path / "session").mkdir(exist_ok=True)
    result.to_csv(path / "session/last_recommendations.csv", index=False)
    return result
