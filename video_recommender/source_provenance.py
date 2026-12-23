"""Procedencia del código: distingue fuentes históricas inmutables de revisiones verificadas.

Varios resultados guardan el SHA-256 del código que los produjo. Cuando ese código se
revisa después, la carpeta ``provenance`` conserva la versión exacta que generó los
resultados y ``revisions.json`` registra cada cambio. Hay dos tipos de revisión:

- Revisión de código: cambia el comportamiento y se acepta sólo si el recibo declara a
  la vez la huella histórica y la actual.
- Revisión de comentarios: añade o corrige comentarios y docstrings. Se acepta sólo si
  el árbol sintáctico de Python, sin docstrings, es idéntico al de la copia conservada.
  Los comentarios ``#`` no forman parte de ese árbol, así que no pueden alterar el código.
"""

import ast
import json
from pathlib import Path
from .settings import digest_file


def _folder():
    """Carpeta del paquete; se calcula en cada llamada para que las pruebas puedan simularla."""
    return Path(__file__).resolve().parent


def _receipts():
    """Lee el recibo de revisiones incluido en la entrega."""
    return json.loads((_folder() / "provenance/revisions.json").read_text(encoding="utf-8"))


def _key(path):
    """Nombre del archivo en el recibo: relativo al paquete y con barras normales."""
    path = Path(path).resolve()
    folder = _folder()
    if path.parent == folder:
        return path.name
    return "../" + path.relative_to(folder.parent).as_posix()


def _without_docstrings(source):
    """Devuelve el árbol sintáctico del código sin docstrings, en forma de texto comparable."""
    tree = ast.parse(source)
    for node in ast.walk(tree):
        body = getattr(node, "body", None)
        if not isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)) or not body:
            continue
        # Un docstring es una expresión de texto colocada como primera instrucción del bloque.
        first = body[0]
        if isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant) and isinstance(first.value.value, str):
            node.body = body[1:] or [ast.Pass()]
    return ast.dump(tree, include_attributes=False)


def same_code(reference_source, current_source):
    """Indica si dos fuentes sólo difieren en comentarios, docstrings o formato."""
    return _without_docstrings(reference_source) == _without_docstrings(current_source)


def source_digest(path):
    """Huella del código que produjo los resultados guardados.

    Para un archivo sin revisión de comentarios devuelve su SHA-256 actual. Si el recibo
    declara una revisión de comentarios, comprueba la copia conservada, la huella actual
    y la equivalencia del código, y devuelve la huella de la copia conservada.
    """
    path = Path(path)
    current = digest_file(path)
    entry = _receipts().get(_key(path), {}).get("comment_revision")
    if entry is None:
        return current
    reference = _folder() / "provenance" / entry["file"]
    if digest_file(reference) != entry["sha256"] or current != entry["current_sha256"]:
        raise ValueError("Revisión de comentarios no registrada: " + _key(path))
    expected = reference.read_text(encoding="utf-8")
    # Único cambio de código admitido: la importación que hace que el módulo use esta función.
    for before, after in entry.get("import_changes", []):
        if expected.count(before) != 1:
            raise ValueError("Cambio de importación no localizado: " + _key(path))
        expected = expected.replace(before, after)
    if not same_code(expected, path.read_text(encoding="utf-8")):
        raise ValueError("La revisión cambia código, no sólo comentarios: " + _key(path))
    return entry["sha256"]


def verify_source(filename, expected_sha256):
    """Verifica código actual o su procedencia histórica y la revisión declarada.

    No cambia el hash de ningún resultado: una revisión necesita conservar la
    fuente original y coincidir con el recibo explícito incluido en la entrega.
    Lanza ValueError si cualquiera de esas fuentes ha cambiado.
    """
    folder = _folder()
    current = folder / filename
    # Si sólo cambiaron comentarios, se compara la versión revisada que se conserva.
    reviewed = source_digest(current)
    # Una ejecución nueva guarda la huella literal del archivo actual: también es exacta.
    if expected_sha256 in (reviewed, digest_file(current)):
        return {"source": filename, "status": "exact_source"}
    entry = _receipts()[filename]
    historical = folder / "provenance" / entry["historical_file"]
    if (
        entry["historical_sha256"] != expected_sha256
        or digest_file(historical) != expected_sha256
        or reviewed != entry["current_sha256"]
    ):
        raise ValueError("Fuente histórica o revisión modificada: " + filename)
    return {
        "source": filename,
        "status": "historical_source_with_reviewed_runtime",
        "historical_sha256": expected_sha256,
        "current_sha256": entry["current_sha256"],
    }
