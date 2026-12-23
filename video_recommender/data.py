"""Descarga e inventario reutilizables; nunca escriben características ni modelos.

Primero se descargan las listas oficiales de UCF101 y los vídeos de las tres categorías.
Después ``build_manifest`` calcula la huella SHA-256 y la duración de cada vídeo, descarta
copias exactas y reparte los grupos entre entrenamiento, validación y test.
"""

import json
import hashlib
import re
import subprocess
import urllib.request
import zipfile
from pathlib import Path
from types import SimpleNamespace
import pandas as pd
from .core import split_groups
from .settings import ROOT, CATEGORIES, write_json

# Listas oficiales de particiones y carpeta pública de vídeos de UCF101.
ANNOTATIONS = "https://www.crcv.ucf.edu/data/UCF101/UCF101TrainTestSplits-RecognitionTask.zip"
BASE = "https://www.crcv.ucf.edu/THUMOS14/UCF101/UCF101/"
# Alias histórico de write_json que conservan los scripts antiguos.
save_json = write_json


def fetch(url, dest):
    """Descarga un archivo con hasta tres intentos; sólo lo publica si llega completo."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    # Se descarga en un «.part» y se renombra al final: un corte no deja archivos a medias.
    temp = dest.with_suffix(dest.suffix + ".part")
    last = None
    for _ in range(3):
        try:
            # urlopen abre la conexión HTTP; el operador «:=» asigna y comprueba a la vez,
            # de modo que el bucle lee bloques de 1 MiB hasta que no queda nada.
            with urllib.request.urlopen(url, timeout=60) as response, temp.open("wb") as out:
                while chunk := response.read(1024 * 1024):
                    out.write(chunk)
            if temp.stat().st_size == 0:
                raise ValueError("Descarga vacía")
            temp.replace(dest)
            return
        except Exception as error:
            last = error
    raise RuntimeError(f"No se pudo descargar {url}: {last}")


def download(limit=0):
    """Descarga los vídeos de las tres categorías; ``limit`` limita los vídeos por categoría."""
    args = SimpleNamespace(limit=limit)
    archive = ROOT / "data/source/splits.zip"
    if not archive.exists():
        fetch(ANNOTATIONS, archive)
    # Se leen las listas oficiales dentro del ZIP sin descomprimirlo en disco.
    names = set()
    with zipfile.ZipFile(archive) as z:
        for name in z.namelist():
            if Path(name).name in ["trainlist01.txt", "testlist01.txt"]:
                for line in z.read(name).decode().splitlines():
                    relative = line.split()[0]
                    if relative.split("/")[0] in CATEGORIES:
                        names.add(relative)
    if not names:
        raise RuntimeError("El archivo oficial no contiene las listas esperadas")
    # Intercalar grupos permite que el piloto incluya diversidad de procedencias.
    selected = []
    for category in CATEGORIES:
        candidates = sorted(n for n in names if n.startswith(category + "/"))
        grouped = {}
        for name in candidates:
            # La expresión regular extrae el número de grupo de nombres como v_Biking_g05_c02.
            group = re.search(r"_g(\d+)_", name).group(1)
            grouped.setdefault(group, []).append(name)
        # Primero el clip 1 de cada grupo, después el clip 2, etc.
        ordered = [
            v[i]
            for i in range(max(map(len, grouped.values())))
            for _, v in sorted(grouped.items())
            if i < len(v)
        ]
        selected.extend(ordered[: args.limit] if args.limit else ordered)
    # ThreadPoolExecutor descarga varios archivos a la vez con seis hilos.
    from concurrent.futures import ThreadPoolExecutor, as_completed

    failures = []

    def retrieve(name):
        """Descarga un vídeo si aún no está en data/raw."""
        target = ROOT / "data/raw" / name
        if not target.exists():
            fetch(BASE + Path(name).name, target)
        return name

    with ThreadPoolExecutor(max_workers=6) as pool:
        futures = {pool.submit(retrieve, name): name for name in selected}
        # as_completed entrega cada descarga en cuanto termina, en cualquier orden.
        for i, future in enumerate(as_completed(futures), 1):
            name = futures[future]
            try:
                future.result()
            except Exception as error:
                failures.append({"video": name, "error": str(error)})
            print(f"Descarga {i}/{len(selected)}: {name}", flush=True)
    save_json(ROOT / "data/source/download_failures.json", failures)
    if failures:
        raise RuntimeError(
            f"{len(failures)} descargas fallidas; consultar data/source/download_failures.json"
        )


def build_manifest(limit=0, minimum=100):
    """Inventaria los vídeos descargados y asigna particiones sin separar grupos.

    Devuelve el manifiesto (una fila por vídeo único) y la tabla de copias exactas excluidas.
    """
    args = SimpleNamespace(limit=limit, minimum=minimum)
    rows = []
    hashes = {}
    duplicates = []
    for category in CATEGORIES:
        paths = sorted((ROOT / "data/raw" / category).glob("*.avi"))
        if args.limit:
            # En el piloto se toman primero los clips de menor número dentro de cada grupo.
            paths = sorted(
                paths, key=lambda p: (int(re.search(r"_c(\d+)", p.stem).group(1)), p.name)
            )[: args.limit]
        for path in paths:
            match = re.fullmatch(r"v_(.+)_g(\d+)_c(\d+)\.avi", path.name)
            if not match or match.group(1) != category:
                raise ValueError(f"Nombre UCF101 inválido: {path}")
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            # Dos archivos con la misma huella son el mismo vídeo: se conserva el primero.
            if digest in hashes:
                duplicates.append(
                    dict(
                        duplicate=str(path.relative_to(ROOT)),
                        retained=hashes[digest],
                        sha256=digest,
                    )
                )
                continue
            hashes[digest] = str(path.relative_to(ROOT))
            # subprocess.run ejecuta ffprobe, que lee la duración del vídeo y la devuelve en JSON.
            probe = subprocess.run(
                [
                    "ffprobe",
                    "-v",
                    "error",
                    "-show_entries",
                    "format=duration",
                    "-of",
                    "json",
                    str(path),
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            duration = float(json.loads(probe.stdout)["format"]["duration"])
            if duration <= 0:
                raise ValueError(f"Duración inválida: {path}")
            rows.append(
                dict(
                    video_id=path.stem,
                    category=category,
                    group=category + "_g" + match.group(2),
                    path=str(path.relative_to(ROOT)),
                    duration=duration,
                    sha256=digest,
                    source=BASE + path.name,
                )
            )
    frame = pd.DataFrame(rows)
    counts = frame.category.value_counts().to_dict() if rows else {}
    if any(counts.get(c, 0) < args.minimum for c in CATEGORIES):
        raise ValueError(f"No se cumple el mínimo {args.minimum}: {counts}")
    # Unir grupos conectados por copias exactas antes de separar particiones.
    # Es una estructura «unión-búsqueda»: cada grupo apunta a un representante común.
    parents = {}

    def find(group):
        """Devuelve el representante del conjunto al que pertenece un grupo."""
        parents.setdefault(group, group)
        while parents[group] != group:
            group = parents[group]
        return group

    def original_group(relative):
        """Grupo UCF101 (por ejemplo, Biking_g05) a partir de la ruta de un vídeo."""
        category, group, _ = Path(relative).stem[2:].rsplit("_", 2)
        return category + "_" + group

    for duplicate in duplicates:
        a = find(original_group(duplicate["duplicate"]))
        b = find(original_group(duplicate["retained"]))
        parents[max(a, b)] = min(a, b)
    frame["original_group"] = frame.group
    frame["group"] = frame.group.map(find)
    frame = split_groups(frame)
    return frame, pd.DataFrame(duplicates, columns=["duplicate", "retained", "sha256"])
