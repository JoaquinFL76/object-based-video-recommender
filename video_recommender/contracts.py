"""Contratos de datos: forma exacta de las predicciones por fotograma y comparación de resultados.

Un contrato es una comprobación explícita que falla con un mensaje claro en lugar de
dejar pasar datos mal formados a las etapas siguientes.
"""

import numpy as np
import pandas as pd
from pandas.api.types import is_bool_dtype, is_integer_dtype, is_numeric_dtype


def validate_frame_predictions(frame, n_frames, allowed_classes=None):
    """Exige esquema exacto, secuencia 1..N, etiquetas y confianzas utilizables."""
    # El enunciado pide exactamente estas tres columnas y en este orden.
    if not isinstance(frame, pd.DataFrame) or frame.columns.tolist() != [
        "frame",
        "class",
        "confidence",
    ]:
        raise ValueError(
            "Predicciones: se requieren exactamente frame, class y confidence, en ese orden"
        )
    # bool es subclase de int en Python, así que se descarta expresamente.
    if isinstance(n_frames, bool) or not isinstance(n_frames, (int, np.integer)) or n_frames <= 0:
        raise ValueError("Predicciones: el número esperado de fotogramas debe ser positivo")
    if len(frame) != n_frames or frame.isna().any().any():
        raise ValueError("Predicciones: faltan fotogramas o hay valores nulos")
    if is_bool_dtype(frame["frame"]) or not is_integer_dtype(frame["frame"]):
        raise ValueError("Predicciones: frame debe ser entero")
    # np.arange(1, N + 1) genera 1, 2, ..., N: la numeración consecutiva esperada.
    if not np.array_equal(frame["frame"].to_numpy(), np.arange(1, n_frames + 1)):
        raise ValueError("Predicciones: frame debe ser consecutivo, único y ordenado desde 1")
    # map aplica la función a cada etiqueta; all exige que todas cumplan la condición.
    if not frame["class"].map(lambda value: isinstance(value, str) and bool(value.strip())).all():
        raise ValueError("Predicciones: class debe contener etiquetas de texto no vacías")
    if allowed_classes is not None and not set(frame["class"]).issubset(allowed_classes):
        raise ValueError("Predicciones: hay etiquetas ajenas al vocabulario del modelo")
    confidence = frame["confidence"]
    if is_bool_dtype(confidence) or not is_numeric_dtype(confidence):
        raise ValueError("Predicciones: confidence debe ser numérica")
    if (
        not np.isfinite(confidence.to_numpy(dtype=float)).all()
        or not confidence.between(0, 1).all()
    ):
        raise ValueError("Predicciones: confidence debe ser finita y estar entre cero y uno")
    return dict(
        rows=len(frame),
        null_values=0,
        consecutive_frames=True,
        dtypes={name: str(dtype) for name, dtype in frame.dtypes.items()},
    )


def require_same(actual, stored, context):
    """Exige igualdad de todos los campos recalculados, con tolerancia sólo en decimales.

    Recorre de forma recursiva diccionarios y listas; ``context`` indica en el error
    qué campo concreto no coincide (por ejemplo, «test externo.per_category.Biking»).
    """
    if isinstance(actual, dict):
        if not isinstance(stored, dict) or set(actual) - set(stored):
            raise ValueError(f"{context}: faltan campos")
        for key, value in actual.items():
            require_same(value, stored[key], f"{context}.{key}")
    elif isinstance(actual, (list, tuple)):
        if not isinstance(stored, (list, tuple)) or len(actual) != len(stored):
            raise ValueError(f"{context}: longitud distinta")
        for position, (one, other) in enumerate(zip(actual, stored)):
            require_same(one, other, f"{context}[{position}]")
    elif isinstance(actual, (float, np.floating)):
        # Tolerancia absoluta de una millonésima: absorbe el redondeo al guardar en JSON.
        if isinstance(stored, (str, bool)) or stored is None or not np.isclose(actual, stored, rtol=0, atol=1e-6):
            raise ValueError(f"{context}: {stored} no coincide con {actual}")
    elif actual != stored:
        raise ValueError(f"{context}: {stored} no coincide con {actual}")
