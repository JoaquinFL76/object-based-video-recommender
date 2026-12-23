"""Reextrae todos los clips con v2 y contrasta píxeles con la caché histórica."""

from pathlib import Path
import json
import sys
import tempfile

import numpy as np
import pandas as pd
from PIL import Image

# Añade la raíz del proyecto a la ruta de importación.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from video_recommender.settings import ROOT, load_run, write_json, digest_file
from video_recommender.vision import extract_frames, frame_files


def main():
    """Reextrae cada vídeo en una carpeta temporal y compara píxel a píxel con la caché."""
    path, _ = load_run("full-v2")
    meta = pd.read_csv(path / "manifest.csv")
    rows = []
    target = path / "reports/post_audit"
    target.mkdir(exist_ok=True)
    for i, row in enumerate(meta.itertuples()):
        marker = json.loads(
            (path / "predictions/mobilenet" / row.video_id / "complete.json").read_text()
        )
        # Fotogramas de la caché histórica que usó la extracción de MobileNet.
        prior = frame_files(ROOT / marker["frame_folder"])
        with tempfile.TemporaryDirectory(prefix="dl-full-frame-audit-") as temporary:
            fresh = extract_frames(ROOT / row.path, Path(temporary) / "frames")
            equal = len(fresh) == len(prior)
            if equal:
                for old, new in zip(prior, fresh):
                    with Image.open(old) as a, Image.open(new) as b:
                        # np.asarray convierte cada JPG decodificado en una matriz de píxeles comparable.
                        if not np.array_equal(np.asarray(a), np.asarray(b)):
                            equal = False
                            break
            rows.append(
                dict(
                    video_id=row.video_id,
                    frames_old=len(prior),
                    frames_new=len(fresh),
                    decoded_pixels_identical=bool(equal),
                    consecutive_names=all(f.name == f"{j:06d}.jpg" for j, f in enumerate(fresh, 1)),
                )
            )
        if (i + 1) % 20 == 0:
            print("Reextracción contrastada:", i + 1, "/", len(meta), flush=True)
    frame = pd.DataFrame(rows)
    frame.to_csv(target / "frame_cache_full_audit.csv", index=False)
    passed = bool(frame.decoded_pixels_identical.all() and frame.consecutive_names.all())
    write_json(
        target / "frame_cache_full_audit.json",
        dict(
            status="passed" if passed else "failed",
            videos=len(frame),
            frames=int(frame.frames_new.sum()),
            all_decoded_pixels_identical=passed,
            extractor_sha256=digest_file(ROOT / "video_recommender/vision.py"),
            source_manifest_sha256=digest_file(path / "manifest.csv"),
            method="Re-extract every original clip with the delivered v2 extractor at 2 fps / 224x224. "
            "Compare every decoded JPEG pixel and frame count to the historical cache. "
            "No path markers rewritten; no claim of new CNN inference.",
        ),
    )
    if not passed:
        raise ValueError("Hay diferencias: revisar antes de reutilizar las características")


if __name__ == "__main__":
    main()
