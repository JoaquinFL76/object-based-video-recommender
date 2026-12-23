"""Regresiones de extracción recuperable, fuentes relacionadas y entrenamiento."""
import json
import os
import hashlib
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import pandas as pd
from PIL import Image
from video_recommender.inference import related_catalogue
from video_recommender.vision import extract_frames
from video_recommender.training_contract import validate_training_protocol, validate_training_state
from video_recommender import source_provenance
from video_recommender.source_provenance import verify_source


class CodeReviewTests(unittest.TestCase):
    """Comprueba contratos observables sin modificar evidencias históricas."""

    def setUp(self):
        """Prepara tres grupos independientes para las pruebas de relaciones."""
        self.meta = pd.DataFrame(dict(original_group=list("ABC"), group=list("ABC")))

    def test_related_groups_are_transitive_and_order_independent(self):
        """Las parejas encadenadas forman un único componente estable."""
        a = related_catalogue(self.meta, [["A", "B"], ["B", "C"]])
        b = related_catalogue(self.meta, [["B", "C"], ["A", "B"]])
        self.assertEqual(a.group.nunique(), 1)
        pd.testing.assert_frame_equal(a, b)
        self.assertEqual(self.meta.group.tolist(), list("ABC"))

    def test_related_groups_preserve_unions_across_calls(self):
        """Una segunda fuente de relaciones no deshace las uniones anteriores."""
        first = related_catalogue(self.meta, [["A", "B"]])
        result = related_catalogue(first, [["B", "C"]])
        self.assertEqual(result.group.nunique(), 1)
        pd.testing.assert_frame_equal(result, related_catalogue(result, [["B", "C"]]))

    def test_unrelated_groups_keep_their_names(self):
        """La ausencia de relaciones conserva el catálogo sin alterar filas."""
        pd.testing.assert_frame_equal(self.meta, related_catalogue(self.meta, []))

    def _extract_with_mock(self, folder, fail=False, gap=False):
        """Simula FFmpeg produciendo JPG válidos o un fallo posterior a una escritura."""
        def produce(command, **kwargs):
            """Escribe sólo en el temporal designado por el extractor."""
            target = Path(command[-1]).parent
            Image.new("RGB", (224, 224), "red").save(target / "000001.jpg")
            if fail:
                raise subprocess.CalledProcessError(1, command, stderr=b"invalid video")
            Image.new("RGB", (224, 224), "blue").save(target / ("000003.jpg" if gap else "000002.jpg"))
        with patch("video_recommender.vision.subprocess.run", side_effect=produce):
            return extract_frames("fixture.mp4", folder)

    def test_failed_extraction_preserves_previous_destination(self):
        """Un fallo tras escribir un JPG temporal conserva todos los archivos anteriores."""
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp) / "frames"
            folder.mkdir()
            (folder / "000001.jpg").write_bytes(b"previous frame")
            (folder / "note.txt").write_text("keep")
            before = {p.name: p.read_bytes() for p in folder.iterdir()}
            with self.assertRaises(subprocess.CalledProcessError):
                self._extract_with_mock(folder, fail=True)
            self.assertEqual(before, {p.name: p.read_bytes() for p in folder.iterdir()})
            self.assertEqual([p.name for p in Path(temp).iterdir()], ["frames"])

    def test_incomplete_sequence_is_not_published(self):
        """Una secuencia con salto no sustituye una extracción válida anterior."""
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp) / "frames"
            folder.mkdir()
            (folder / "000001.jpg").write_bytes(b"previous")
            with self.assertRaises(ValueError):
                self._extract_with_mock(folder, gap=True)
            self.assertEqual((folder / "000001.jpg").read_bytes(), b"previous")

    def test_successful_extraction_replaces_only_old_frames(self):
        """La publicación elimina JPG obsoletos y conserva archivos auxiliares."""
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp) / "frames"
            folder.mkdir()
            (folder / "000099.jpg").write_bytes(b"stale")
            (folder / "note.txt").write_text("keep")
            files = self._extract_with_mock(folder)
            self.assertEqual([p.name for p in files], ["000001.jpg", "000002.jpg"])
            self.assertFalse((folder / "000099.jpg").exists())
            self.assertEqual((folder / "note.txt").read_text(), "keep")

    def test_failed_publication_restores_destination(self):
        """La sustitución fallida restaura el destino renombrado como respaldo."""
        original = Path.rename
        def rename(path, target):
            """Falla sólo al publicar el temporal, dejando funcionar la recuperación."""
            if path.name == "frames" and path.parent.name.startswith(".frames-"):
                raise OSError("publication fixture")
            return original(path, target)
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp) / "frames"
            folder.mkdir()
            (folder / "000001.jpg").write_bytes(b"previous")
            with patch.object(Path, "rename", rename), self.assertRaises(OSError):
                self._extract_with_mock(folder)
            self.assertEqual((folder / "000001.jpg").read_bytes(), b"previous")

    @unittest.skipUnless(shutil.which("ffmpeg"), "FFmpeg no disponible")
    def test_real_ffmpeg_extracts_consecutive_uniform_frames(self):
        """Ejecuta FFmpeg real sobre un vídeo sintético y verifica tamaño y secuencia."""
        with tempfile.TemporaryDirectory() as temp:
            video = Path(temp) / "fixture.mp4"
            subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "lavfi", "-i", "color=c=red:s=320x240:r=8:d=2", "-c:v", "mpeg4", str(video)], check=True, capture_output=True)
            files = extract_frames(video, Path(temp) / "frames", fps=2)
            self.assertEqual([p.name for p in files], [f"{i:06d}.jpg" for i in range(1, 5)])
            for file in files:
                with Image.open(file) as im:
                    self.assertEqual(im.size, (224, 224))

    def test_protocol_matches_actual_training(self):
        """El protocolo histórico se acepta y un optimizador divergente se rechaza."""
        root = Path(__file__).resolve().parents[1]
        protocol = json.loads((root / "runs/full-v2/transfer/protocol.json").read_text())
        validate_training_protocol(protocol)
        protocol["optimizer"] = "Adam lr=0.1"
        with self.assertRaises(ValueError):
            validate_training_protocol(protocol)

    def test_training_guards_survive_python_optimization(self):
        """python -O conserva el rechazo de una violación de congelación."""
        code = "from video_recommender.training_contract import validate_training_state; validate_training_state(None, 'before', 'changed', 'a', 'b')"
        # El proceso hijo escribe en UTF-8 y se lee igual, sea cual sea la consola que lanza la prueba.
        env = {**os.environ, "PYTHONIOENCODING": "utf-8"}
        run = subprocess.run([sys.executable, "-B", "-O", "-c", code], capture_output=True, text=True,
                             encoding="utf-8", env=env, timeout=120)
        self.assertNotEqual(run.returncode, 0)
        self.assertIn("ValueError", run.stderr)
        self.assertIn("extractor", run.stderr)

    def test_training_guard_accepts_frozen_encoder(self):
        """Un extractor inalterado y congelado permite registrar la cabeza cambiada."""
        class Frozen:
            """Extractor mínimo con contrato de parámetros congelados."""
            training = False
            def parameters(self):
                """No expone parámetros entrenables en este caso sintético."""
                return []
        validate_training_state(Frozen(), "same", "same", "initial", "trained")

    def test_source_provenance_rejects_unknown_digest(self):
        """Una revisión declarada no permite aceptar cualquier fuente histórica."""
        with self.assertRaises(ValueError):
            verify_source("vision.py", "0" * 64)

        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            (folder / "provenance").mkdir()
            current = folder / "vision.py"
            historical = folder / "provenance/vision_v2.py.txt"
            current.write_bytes(b"current source")
            historical.write_bytes(b"historical source")
            expected = hashlib.sha256(historical.read_bytes()).hexdigest()
            receipt = {"vision.py": {"historical_file": historical.name,
                       "historical_sha256": expected,
                       "current_sha256": hashlib.sha256(current.read_bytes()).hexdigest()}}
            (folder / "provenance/revisions.json").write_text(json.dumps(receipt))
            with patch.object(source_provenance, "__file__", str(folder / "source_provenance.py")):
                self.assertEqual(verify_source("vision.py", expected)["status"], "historical_source_with_reviewed_runtime")
                current.write_bytes(b"tampered source")
                with self.assertRaises(ValueError):
                    verify_source("vision.py", expected)
                current.write_bytes(b"current source")
                historical.write_bytes(b"tampered historical source")
                with self.assertRaises(ValueError):
                    verify_source("vision.py", expected)

    def test_comment_revision_accepts_comments_and_rejects_code_changes(self):
        """Una revisión de comentarios conserva la huella histórica sólo si el código no cambia."""
        original = 'def f(x):\n    return x + 1\n'
        commented = 'def f(x):\n    """Suma uno."""\n    # Comentario nuevo.\n    return x + 1\n'
        self.assertTrue(source_provenance.same_code(original, commented))
        self.assertFalse(source_provenance.same_code(original, original.replace("+ 1", "+ 2")))
        # Cambiar un texto que no es docstring también es un cambio de código.
        self.assertFalse(source_provenance.same_code('x = "a"\n', 'x = "b"\n'))
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            (folder / "provenance").mkdir()
            current = folder / "core.py"
            copy = folder / "provenance/core_estudios.py.txt"
            copy.write_text(original, encoding="utf-8")
            current.write_text(commented, encoding="utf-8")
            digest = lambda file: hashlib.sha256(file.read_bytes()).hexdigest()  # noqa: E731
            receipt = {"core.py": {"comment_revision": {
                "file": copy.name, "sha256": digest(copy), "current_sha256": digest(current)}}}
            (folder / "provenance/revisions.json").write_text(json.dumps(receipt))
            with patch.object(source_provenance, "__file__", str(folder / "source_provenance.py")):
                self.assertEqual(source_provenance.source_digest(current), digest(copy))
                # El código cambia y se actualiza también el recibo: aun así se rechaza.
                current.write_text(commented.replace("+ 1", "+ 2"), encoding="utf-8")
                receipt["core.py"]["comment_revision"]["current_sha256"] = digest(current)
                (folder / "provenance/revisions.json").write_text(json.dumps(receipt))
                with self.assertRaises(ValueError):
                    source_provenance.source_digest(current)
                # Un archivo distinto del registrado en el recibo también se rechaza.
                current.write_text(commented + "# otra línea\n", encoding="utf-8")
                with self.assertRaises(ValueError):
                    source_provenance.source_digest(current)



if __name__ == "__main__":
    unittest.main()
