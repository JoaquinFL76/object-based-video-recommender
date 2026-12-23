"""Operaciones puras: agregación, separación por grupos y vecinos."""

import numpy as np
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics.pairwise import cosine_similarity


def aggregate(class_ids, confidences, n_classes=1000):
    """Agrega confianza por clase y normaliza por número de fotogramas.

    Rechaza clases no enteras, predicciones vacías y confianzas inválidas.
    """
    # asarray convierte listas en matrices de NumPy sin copiar si ya lo son.
    ids = np.asarray(class_ids)
    scores = np.asarray(confidences, dtype=float)
    if ids.size == 0 or ids.ndim != 1 or ids.shape != scores.shape:
        raise ValueError("Las predicciones deben tener igual longitud y no estar vacías")
    if (
        not np.issubdtype(ids.dtype, np.integer)
        or isinstance(n_classes, bool)
        or not isinstance(n_classes, (int, np.integer))
        or n_classes <= 0
    ):
        raise ValueError("Las clases y el tamaño del vocabulario deben ser enteros válidos")
    if np.any(ids < 0) or np.any(ids >= n_classes):
        raise ValueError("Clase fuera de rango")
    if not np.all(np.isfinite(scores)) or np.any((scores < 0) | (scores > 1)):
        raise ValueError("Confianza inválida")
    # bincount suma, para cada clase, las confianzas de los fotogramas en que fue top-1;
    # al dividir por el número de fotogramas, el vector no depende de la duración del vídeo.
    return np.bincount(ids, weights=scores, minlength=n_classes) / len(ids)


def split_groups(metadata, seed=42):
    """Separa por categoría sin dividir los grupos de origen entre particiones.

    Devuelve una copia etiquetada y exige al menos cinco grupos por categoría.
    """
    result = metadata.copy()
    result["split"] = ""
    # La partición se hace por separado en cada categoría para mantener sus proporciones.
    for category, rows in result.groupby("category"):
        if rows.group.nunique() < 5:
            raise ValueError(f"{category}: se necesitan al menos cinco grupos")
        # GroupShuffleSplit reparte grupos completos: primero 20 % de grupos para test...
        first = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=seed)
        dev, test = next(first.split(rows, groups=rows.group))
        dev_rows = rows.iloc[dev]
        # ...y después el 25 % del resto para validación (aproximadamente 60/20/20).
        second = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=seed)
        train, val = next(second.split(dev_rows, groups=dev_rows.group))
        result.loc[dev_rows.iloc[train].index, "split"] = "train"
        result.loc[dev_rows.iloc[val].index, "split"] = "validation"
        result.loc[rows.iloc[test].index, "split"] = "test"
    return result


def neighbors(
    query, vectors, metadata, k=10, exclude_id=None, exclude_group=None, max_per_group=None
):
    """Ordena vectores no nulos por coseno con exclusiones y límite por grupo.

    Conserva el orden del catálogo en empates; valida dimensiones, finitud y
    disponibilidad de k candidatos. No usa la categoría para ordenar.
    """
    query = np.asarray(query)
    vectors = np.asarray(vectors)
    if (
        query.ndim != 1
        or vectors.ndim != 2
        or vectors.shape[1] != len(query)
        or len(metadata) != len(vectors)
    ):
        raise ValueError("Dimensiones o alineación de vecinos incompatibles")
    if not np.all(np.isfinite(query)) or not np.all(np.isfinite(vectors)):
        raise ValueError("Los vectores deben ser finitos")
    if isinstance(k, bool) or not isinstance(k, (int, np.integer)) or k <= 0:
        raise ValueError("k debe ser un entero positivo")
    if np.linalg.norm(query) == 0:
        raise ValueError("El vídeo no tiene características utilizables")
    # Máscara de candidatos válidos: vectores con algún objeto y, si se pide, sin la consulta ni su grupo.
    mask = np.linalg.norm(vectors, axis=1) > 0
    if exclude_id is not None:
        mask &= metadata.video_id.to_numpy() != exclude_id
    if exclude_group is not None:
        mask &= metadata.group.to_numpy() != exclude_group
    # flatnonzero devuelve las posiciones donde la máscara es verdadera.
    indices = np.flatnonzero(mask)
    if len(indices) < k:
        raise ValueError(f"Solo hay {len(indices)} candidatos válidos; se necesitan {k}")
    # Coseno entre la consulta y cada candidato; reshape(1, -1) la convierte en una matriz de una fila.
    scores = cosine_similarity(query.reshape(1, -1), vectors[indices])[0]
    # Ante cosenos iguales se conserva el orden del catálogo, como en la referencia histórica.
    order = np.argsort(-scores, kind="stable")
    if max_per_group is not None:
        if (
            isinstance(max_per_group, bool)
            or not isinstance(max_per_group, int)
            or max_per_group < 1
        ):
            raise ValueError("El límite por grupo debe ser un entero positivo")
        # Diversificación: se recorre el ranking y se salta un candidato si su grupo ya llegó al límite.
        counts, selected = {}, []
        for position in order:
            group = metadata.iloc[indices[position]].group
            if counts.get(group, 0) < max_per_group:
                selected.append(position)
                counts[group] = counts.get(group, 0) + 1
            if len(selected) == k:
                break
        if len(selected) < k:
            raise ValueError("No hay suficientes grupos para diversificar el top-k")
        order = np.asarray(selected)
    else:
        order = order[:k]
    output = metadata.iloc[indices[order]].copy()
    # Se devuelven los metadatos de los vecinos con su coseno.
    output["similarity"] = scores[order]
    return output
