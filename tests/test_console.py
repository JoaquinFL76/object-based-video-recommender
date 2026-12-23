"""La API por consola mantiene UTF-8 incluso bajo la configuración CP1252 de Windows."""

from contextlib import redirect_stdout
import io
import os
from pathlib import Path
import subprocess
import sys
import unittest
from unittest.mock import patch

import pandas as pd


class ConsoleTests(unittest.TestCase):
    """Salida de la CLI en una consola de Windows con CP1252."""

    def test_recommend_preserves_original_paths_and_missing_video_text(self):
        """La tabla conserva rutas y avisos de originales ausentes, sin generar NaN."""
        from video_recommender.__main__ import main

        originals = ["no incluido en la entrega"] * 9 + ["C:/vídeos/remar.mp4"]
        hits = pd.DataFrame({
            "video_id": [f"video_{i:02d}" for i in range(1, 11)],
            "category": ["Rowing"] * 10,
            "similarity": [0.9] * 10,
            "original": originals,
        })
        hits.attrs["domain"] = {
            "outside_validation_range": False,
            "domain_note": "Similitud dentro del rango observado en validación.",
            "nearest_train_cosine": 0.9,
            "validation_minimum_cosine": 0.264,
        }
        for diversify in [False, True]:
            arguments = ["video_recommender", "recommend", "--video-id", "consulta"]
            if diversify:
                arguments.append("--diversify")
            output = io.StringIO()
            with self.subTest(diversify=diversify), patch("sys.argv", arguments), patch(
                "video_recommender.inference.recommend", return_value=hits
            ), redirect_stdout(output):
                main()
                text = output.getvalue()
                self.assertIn("Original", text)
                self.assertEqual(text.count("no incluido en la entrega"), 9)
                self.assertIn("C:/vídeos/remar.mp4", text)
                self.assertNotIn("NaN", text)
                for video_id in hits.video_id:
                    self.assertIn(video_id, text)

    def test_invalid_unicode_video_path_returns_utf8_error_without_traceback(self):
        """Una ruta con acentos inexistente da un error legible, sin traza de Python."""
        env = os.environ.copy()
        env["PYTHONIOENCODING"] = "cp1252"
        result = subprocess.run(
            [
                sys.executable,
                "-B",
                "-m",
                "video_recommender",
                "classify",
                "--video",
                "__vídeo_inexistente__.mp4",
            ],
            cwd=Path(__file__).resolve().parents[1],
            capture_output=True,
            env=env,
            timeout=120,
        )
        self.assertEqual(result.returncode, 2)
        error = result.stderr.decode("utf-8")
        self.assertIn("Error:", error)
        self.assertNotIn("Traceback", error)
        self.assertTrue(any(ord(character) > 127 for character in error))


if __name__ == "__main__":
    unittest.main()
