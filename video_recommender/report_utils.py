"""Formato compartido de cifras, tablas y etiquetas visibles de los documentos.

Las cifras de lectura humana usan coma decimal y punto de millares. Los CSV,
JSON y parámetros escritos en código conservan su convención técnica.

Los identificadores internos (categorías de UCF101, clases de COCO o ImageNet,
particiones) se guardan en inglés porque así los definen los datos y los modelos.
La función ``es`` los traduce sólo al mostrarlos en gráficas y tablas.
"""

# Nombres en español de las tres categorías de UCF101 usadas en la práctica.
CATEGORY_ES = {
    "Biking": "Ciclismo", "HorseRiding": "Equitación", "Rowing": "Remo",
    # Clases ajenas de UCF101 usadas para medir el aviso de fuera de dominio.
    "Kayaking": "Kayak", "SkateBoarding": "Monopatín", "PlayingGuitar": "Tocar la guitarra",
}

# Particiones del experimento.
SPLIT_ES = {"train": "Entrenamiento", "validation": "Validación", "test": "Test"}

# Clases de COCO (Mask R-CNN y cabeza nueva) y etiquetas de ImageNet que aparecen en
# las figuras. Una etiqueta sin traducción se muestra tal como la devuelve el modelo.
OBJECT_ES = {
    "person": "persona", "bicycle": "bicicleta", "car": "coche", "motorcycle": "moto",
    "airplane": "avión", "bus": "autobús", "train": "tren", "truck": "camión", "boat": "barco",
    "traffic light": "semáforo", "fire hydrant": "boca de incendios", "stop sign": "señal de stop",
    "parking meter": "parquímetro", "bench": "banco", "bird": "pájaro", "cat": "gato", "dog": "perro",
    "horse": "caballo", "sheep": "oveja", "cow": "vaca", "elephant": "elefante", "bear": "oso",
    "zebra": "cebra", "giraffe": "jirafa", "backpack": "mochila", "umbrella": "paraguas",
    "handbag": "bolso", "tie": "corbata", "suitcase": "maleta", "frisbee": "disco volador",
    "skis": "esquís", "snowboard": "tabla de snowboard", "sports ball": "balón", "kite": "cometa",
    "baseball bat": "bate de béisbol", "baseball glove": "guante de béisbol", "skateboard": "monopatín",
    "surfboard": "tabla de surf", "tennis racket": "raqueta de tenis", "bottle": "botella",
    "wine glass": "copa", "cup": "taza", "fork": "tenedor", "knife": "cuchillo", "spoon": "cuchara",
    "bowl": "cuenco", "banana": "plátano", "apple": "manzana", "sandwich": "bocadillo",
    "orange": "naranja", "broccoli": "brócoli", "carrot": "zanahoria", "hot dog": "perrito caliente",
    "pizza": "pizza", "donut": "dónut", "cake": "pastel", "chair": "silla", "couch": "sofá",
    "potted plant": "planta en maceta", "bed": "cama", "dining table": "mesa", "toilet": "inodoro",
    "tv": "televisor", "laptop": "portátil", "mouse": "ratón", "remote": "mando a distancia",
    "keyboard": "teclado", "cell phone": "móvil", "microwave": "microondas", "oven": "horno",
    "toaster": "tostadora", "sink": "fregadero", "refrigerator": "frigorífico", "book": "libro",
    "clock": "reloj", "vase": "jarrón", "scissors": "tijeras", "teddy bear": "osito de peluche",
    "hair drier": "secador", "toothbrush": "cepillo de dientes",
    # Etiquetas de ImageNet que dominan las figuras y tablas de la práctica.
    "Arabian camel": "dromedario", "bicycle-built-for-two": "tándem", "canoe": "canoa",
    "horse cart": "carro de caballos", "jinrikisha": "rickshaw", "lakeside": "orilla de lago",
    "llama": "llama", "moped": "ciclomotor", "mountain bike": "bicicleta de montaña", "ox": "buey",
    "oxcart": "carreta de bueyes", "paddle": "remo (pala)", "sandbar": "banco de arena",
    "seashore": "orilla del mar", "sorrel": "caballo alazán", "speedboat": "lancha motora",
    "television": "televisor", "tricycle": "triciclo", "unicycle": "monociclo",
    "web site": "sitio web", "worm fence": "cerca en zigzag",
}


# Nombre visible de cada representación de vídeo.
METHOD_NAMES = dict(
    frequency="Frecuencia 2 fps",
    confidence="Confianza 2 fps",
    probabilities="Probabilidades 2 fps",
    confidence_1fps="Confianza 1 fps",
    mask_confidence="Máscaras sin área 1 fps",
    mask_area="Máscaras con área 1 fps",
)

# Cabeceras en español de las columnas técnicas que se muestran en el cuaderno.
COLUMN_ES = {
    "video_id": "Vídeo", "video": "Vídeo", "category": "Categoría", "categoria": "Categoría",
    "split": "Partición", "group": "Grupo", "original_group": "Fuente original", "path": "Ruta",
    "duration": "Duración (s)", "sha256": "SHA-256", "source": "Origen", "original": "Original",
    "similarity": "Coseno", "frame": "Fotograma", "instance": "Instancia", "class_id": "Id. de clase",
    "class": "Clase", "confidence": "Confianza", "area_fraction": "Fracción de área",
    "area_percent": "Área (%)", "mask_area_percent": "Área de máscara (%)",
    "frames_old": "Fotogramas antes", "frames_new": "Fotogramas después", "count_equal": "Mismo número",
    "decoded_pixels_identical": "Píxeles idénticos", "max_dhash_distance": "Distancia dHash máxima",
    "probability_max_abs_delta": "Diferencia máxima de probabilidad", "video_a": "Vídeo A",
    "video_b": "Vídeo B", "split_a": "Partición A", "split_b": "Partición B",
    "min_distance": "Distancia mínima", "two_distinct_matches_le10": "Dos coincidencias ≤ 10",
    "flagged": "Marcado", "frame_a": "Fotograma A", "frame_b": "Fotograma B", "scenario": "Escenario",
    "method": "Representación", "train_videos": "Vídeos de entrenamiento",
    "excluded_train_videos": "Excluidos de entrenamiento", "selected_C": "C elegido",
    "validation_f1_macro": "F1 macro en validación", "test_accuracy": "Exactitud en test",
    "test_f1_macro": "F1 macro en test", "validation_p10": "P@10 en validación",
    "validation_coverage": "Cobertura en validación", "test_p10": "P@10 en test",
    "test_coverage": "Cobertura en test",
    "diversify": "Diversificación", "p10": "P@10", "coverage": "Cobertura",
    "mean_groups": "Grupos de media", "tied_queries": "Consultas con empate",
    "covered_queries": "Consultas cubiertas", "query_id": "Consulta", "candidate_id": "Candidato",
    "rank": "Posición", "relevance": "Relevancia", "reason": "Motivo", "assessor": "Evaluador",
    "review_sheet": "Hoja de revisión", "review_sheet_sha256": "SHA-256 de la hoja", "fila": "Fila",
    "tipo": "Tipo", "observacion": "Observación", "selected": "Elegida", "alternative": "Alternativa",
    "delta_p10": "Diferencia de P@10", "ci95": "IC 95 %", "accuracy": "Exactitud", "f1_macro": "F1 macro",
    "n": "Recortes", "ndcg_at_10": "nDCG@10", "strict_precision_at_10": "P@10 estricta",
    "acceptable_precision_at_10": "P@10 aceptable", "count": "Número", "min": "Mínimo",
    "median": "Mediana", "max": "Máximo", "x1": "x1", "y1": "y1", "x2": "x2", "y2": "y2",
}

def es(value, kind="category"):
    """Traduce al español una etiqueta visible; deja intacta la que no tiene traducción.

    ``kind`` evita ambigüedades: «train» es la partición de entrenamiento y también la
    clase «tren» de COCO. Valores: ``category``, ``split`` u ``object``.
    """
    table = {"category": CATEGORY_ES, "split": SPLIT_ES, "object": OBJECT_ES}[kind]
    return table.get(str(value), str(value))


def number(value, decimals=2):
    """Formatea un número para lectura en español: 7.693 o 98,92."""
    # Python usa coma para millares y punto decimal; se intercambian con un carácter auxiliar.
    text = f"{value:,.{decimals}f}"
    return text.replace(",", "\x00").replace(".", ",").replace("\x00", ".")


def percent(value, decimals=2):
    """Formatea una proporción como porcentaje con dos decimales."""
    return number(value * 100, decimals) + " %"


def markdown_table(headers, rows):
    """Serializa cabecera y filas en una tabla Markdown."""
    return "\n".join(
        ["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]
        + ["| " + " | ".join(str(v) for v in row) + " |" for row in rows]
    )


def spanish_table(frame, decimals=3):
    """Copia de un DataFrame con cabeceras, categorías, particiones, objetos y cifras en español.

    Los decimales se muestran con coma y ``decimals`` cifras. Sólo cambia la presentación:
    el DataFrame original y los archivos no se modifican.
    """
    import pandas as pd

    view = frame.copy()
    for column in view.columns:
        values = view[column]
        if column in ("category", "categoria"):
            view[column] = values.map(es)
        elif str(column).startswith("split"):
            view[column] = values.map(lambda value: es(value, "split"))
        elif column == "class":
            view[column] = values.map(lambda value: es(value, "object"))
        elif column in ("method", "selected", "alternative"):
            view[column] = values.map(lambda value: METHOD_NAMES.get(value, value))
        elif pd.api.types.is_bool_dtype(values):
            # Los valores lógicos se leen como «Sí» y «No».
            view[column] = values.map({True: "Sí", False: "No"})
        elif pd.api.types.is_float_dtype(values):
            # Coma decimal, como en el resto de documentos; los valores vacíos quedan en blanco.
            view[column] = values.map(lambda value: "" if pd.isna(value) else number(value, decimals))
    # Las columnas con nombre de objeto (por ejemplo, «person») también se traducen.
    view.columns = [COLUMN_ES.get(column, es(column, "object")) for column in view.columns]
    # Las etiquetas de filas se traducen si son categorías, particiones o representaciones.
    view.index = [
        METHOD_NAMES.get(label, es(es(label), "split")) if isinstance(label, str) else label
        for label in view.index
    ]
    return view
