"""Evidencias adicionales, sin cambiar particiones ni reentrenar modelos.

Uso: python scripts/audit_enhancements.py cache|duplicates|review. Ya ejecutado; sus
resultados están en runs/full-v2/reports y runs/full-v2/qualitative.
"""

from pathlib import Path
import json
import sys
import tempfile
import shutil
import numpy as np
import pandas as pd
from PIL import Image

# Añade la raíz del proyecto a la ruta de importación.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from video_recommender.settings import ROOT, load_run, write_json
from video_recommender.vision import extract_frames, frame_files, ImageClassifier

# Tabla con el número de bits a 1 de cada byte: sirve para contar diferencias (distancia de Hamming).
BITS = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def dhash(file):
    """Huella perceptiva dHash de 256 bits: compara cada píxel gris con su vecino derecho."""
    with Image.open(file) as image:
        a = np.asarray(image.convert("L").resize((17, 16), Image.Resampling.LANCZOS))
    # packbits empaqueta los 256 valores lógicos en 32 bytes.
    return np.packbits((a[:, 1:] > a[:, :-1]).reshape(-1))


def distinct_matches(distances, threshold=10):
    """Dos aristas sin extremos compartidos; basta para la regla exploratoria."""
    pairs = np.argwhere(distances <= threshold)
    if len(pairs) < 2:
        return False
    a, b = pairs[0]
    if np.any((pairs[:, 0] != a) & (pairs[:, 1] != b)):
        return True
    # El primer par puede bloquear dos aristas disjuntas alternativas.
    left = pairs[pairs[:, 0] == a]
    right = pairs[pairs[:, 1] == b]
    return bool(np.any(left[:, 1] != b) and np.any(right[:, 0] != a))


def cache_audit(path, meta):
    """Reextrae seis vídeos de muestra y compara fotogramas y probabilidades con la caché."""
    records = []
    detector = ImageClassifier()
    for row in (
        meta.loc[meta.split.isin(["train", "test"])]
        .groupby(["category", "split"], sort=True)
        .first()
        .reset_index()
        .itertuples()
    ):
        marker = json.loads(
            (path / "predictions/mobilenet" / row.video_id / "complete.json").read_text()
        )
        original = frame_files(ROOT / marker["frame_folder"])
        with tempfile.TemporaryDirectory(prefix="dl-cache-audit-") as temporary:
            fresh = extract_frames(ROOT / row.path, Path(temporary) / "frames")
            count_equal = len(original) == len(fresh)
            distances = [int(BITS[dhash(a) ^ dhash(b)].sum()) for a, b in zip(original, fresh)]
            pixel_equal = []
            for a, b in zip(original, fresh):
                with Image.open(a) as first, Image.open(b) as second:
                    pixel_equal.append(np.array_equal(np.asarray(first), np.asarray(second)))
            p = detector.probabilities(fresh)
            with np.load(
                path / "predictions/mobilenet" / row.video_id / "probabilities.npz"
            ) as saved:
                prior = saved["probabilities"]
            delta = float(np.abs(p - prior).max()) if p.shape == prior.shape else None
            records.append(
                dict(
                    video_id=row.video_id,
                    category=row.category,
                    split=row.split,
                    frames_old=len(original),
                    frames_new=len(fresh),
                    count_equal=count_equal,
                    decoded_pixels_identical=all(pixel_equal) and count_equal,
                    max_dhash_distance=max(distances),
                    probability_max_abs_delta=delta,
                )
            )
        print("Caché contrastada:", row.video_id, records[-1], flush=True)
    pd.DataFrame(records).to_csv(path / "reports/frame_cache_audit.csv", index=False)
    write_json(
        path / "reports/frame_cache_audit.json",
        dict(
            run_id="full-v2",
            sample_rule="First clip by category and split (train and test), six clips",
            sample_size=len(records),
            all_counts_equal=all(r["count_equal"] for r in records),
            all_decoded_pixels_identical=all(r["decoded_pixels_identical"] for r in records),
            maximum_probability_delta=max(r["probability_max_abs_delta"] for r in records),
            limitation="Sample audit only; does not prove equivalence of every cached clip",
        ),
    )


def near_duplicate_audit(path, meta):
    """Busca casi duplicados entre particiones con dHash y dibuja las parejas candidatas."""
    hashes = {}
    files = {}
    for row in meta.itertuples():
        marker = json.loads(
            (path / "predictions/mobilenet" / row.video_id / "complete.json").read_text()
        )
        files[row.video_id] = frame_files(ROOT / marker["frame_folder"])
        hashes[row.video_id] = np.stack([dhash(f) for f in files[row.video_id]])
    np.savez_compressed(path / "reports/frame_dhashes.npz", **hashes)
    records = []
    for category, part in meta.groupby("category"):
        rows = list(part.itertuples())
        for i, a in enumerate(rows):
            for b in rows[i + 1 :]:
                if a.split == b.split:
                    continue
                # XOR (^) marca los bits distintos entre todos los pares de fotogramas de ambos vídeos.
                d = BITS[hashes[a.video_id][:, None, :] ^ hashes[b.video_id][None, :, :]].sum(2)
                # unravel_index convierte la posición del mínimo en (fotograma de a, fotograma de b).
                ia, ib = np.unravel_index(d.argmin(), d.shape)
                minimum = int(d[ia, ib])
                two = distinct_matches(d)
                records.append(
                    dict(
                        category=category,
                        video_a=a.video_id,
                        video_b=b.video_id,
                        split_a=a.split,
                        split_b=b.split,
                        min_distance=minimum,
                        two_distinct_matches_le10=two,
                        flagged=bool(two or minimum <= 6),
                        frame_a=files[a.video_id][ia].name,
                        frame_b=files[b.video_id][ib].name,
                    )
                )
        print("dHash completo:", category, flush=True)
    result = pd.DataFrame(records).sort_values(["min_distance", "video_a", "video_b"])
    result.to_csv(path / "reports/near_duplicates_all_pairs.csv", index=False)
    selected = result.loc[result.flagged | (result.groupby("category").cumcount() < 5)]
    selected.to_csv(path / "reports/near_duplicates_candidates.csv", index=False)
    import matplotlib

    # Agg dibuja en memoria sin abrir ventanas; adecuado para guardar PNG.
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    folder = path / "reports/near_duplicate_sheets"
    folder.mkdir(exist_ok=True)
    for number in range(0, len(selected), 8):
        chunk = selected.iloc[number : number + 8]
        fig, axes = plt.subplots(len(chunk), 2, figsize=(9, 3 * len(chunk)), squeeze=False)
        for axes_row, row in zip(axes, chunk.itertuples()):
            for axis, key, frame in zip(
                axes_row, [row.video_a, row.video_b], [row.frame_a, row.frame_b]
            ):
                file = next(f for f in files[key] if f.name == frame)
                with Image.open(file) as image:
                    axis.imshow(image)
                axis.set_title(
                    f"{key} / {frame}\ndHash {row.min_distance}/256 · marcado: {row.flagged}",
                    fontsize=10,
                )
                axis.axis("off")
        fig.tight_layout()
        fig.savefig(folder / f"pairs_{number//8+1:02d}.png", dpi=120)
        plt.close(fig)
    write_json(
        path / "reports/near_duplicates_summary.json",
        dict(
            run_id="full-v2",
            frames_scanned=sum(len(v) for v in files.values()),
            cross_split_video_pairs=len(result),
            minimum_distance=int(result.min_distance.min()),
            flagged_pairs=int(result.flagged.sum()),
            rule="At least two matches at distance <=10 with distinct frames on both sides, or minimum <=6, 256-bit dHash",
            hash_definition="16 rows x 16 adjacent horizontal comparisons on 17x16 grayscale LANCZOS",
            split_changes=False,
            limitation="Heuristic candidate screening; neither proof of no leakage nor semantic duplicate ground truth",
        ),
    )


def review_sheets(path, meta):
    """Dibuja las hojas de revisión visual del método Probabilidades con las notas previas."""
    old = path / "qualitative/original"
    if not old.exists():
        old.mkdir()
        for name in [
            "judgments.csv",
            "judgments_template.csv",
            "protocol.json",
            "summary.json",
            "assisted_notes.json",
        ]:
            shutil.copy2(path / "qualitative" / name, old / name)
        for file in (path / "qualitative").glob("query_*.png"):
            shutil.copy2(file, old / file.name)
    import matplotlib

    # Agg dibuja en memoria sin abrir ventanas.
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from video_recommender.figures import image_path

    lookup = meta.set_index("video_id", drop=False)
    previous = pd.read_csv(old / "judgments.csv")
    grades = {(r.query_id, r.candidate_id): r.relevance for r in previous.itertuples()}
    report = json.loads((path / "reports/probabilities_retrieval.json").read_text())
    queries = json.loads((old / "protocol.json").read_text())["queries"]
    for number, query in enumerate(queries, 1):
        fig, axes = plt.subplots(3, 5, figsize=(15, 9))
        for axis in axes.flat:
            axis.axis("off")
        for j, middle in enumerate([False, True]):
            with Image.open(image_path(path, lookup.loc[query], middle)) as image:
                axes[0, j].imshow(image)
            axes[0, j].set_title("CONSULTA " + query, fontsize=9)
        rec = next(q for q in report["queries"] if q["video_id"] == query)
        for rank, key in enumerate(rec["recommendations"]):
            axis = axes[1 + rank // 5, rank % 5]
            with Image.open(image_path(path, lookup.loc[key], True)) as image:
                axis.imshow(image)
            prior = grades.get((query, key), "NUEVO")
            axis.set_title(f"#{rank+1} {key}\nNota previa: {prior}", fontsize=9)
        fig.suptitle(f"Probabilidades: revisión {number:02d}")
        fig.tight_layout()
        fig.savefig(path / f"qualitative/probabilities_{number:02d}.png", dpi=130)
        plt.close(fig)


if __name__ == "__main__":
    path, _ = load_run("full-v2")
    meta = pd.read_csv(path / "manifest.csv")
    action = sys.argv[1]
    # Un diccionario elige la función según el argumento de la orden.
    {"cache": cache_audit, "duplicates": near_duplicate_audit, "review": review_sheets}[action](
        path, meta
    )
