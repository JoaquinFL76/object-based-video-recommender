"""Aviso de fuera de dominio y salida de la CLI sin vídeos originales."""

from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
import pandas as pd

from video_recommender.inference import domain_check, recommend


class DomainTests(unittest.TestCase):
    """Umbral del aviso de dominio y salida de recommend sin originales."""

    def setUp(self):
        # Dos direcciones de catálogo; la validación queda cerca de entrenamiento.
        """Prepara un catálogo pequeño reutilizado por las pruebas de la clase."""
        self.meta = pd.DataFrame(
            dict(
                video_id=["t1", "t2", "v1", "v2", "x1"],
                group=["g1", "g2", "g3", "g4", "g5"],
                original_group=["g1", "g2", "g3", "g4", "g5"],
                split=["train", "train", "validation", "validation", "test"],
                path=["data/raw/no_existe.avi"] * 5,
            )
        )
        self.x = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.9, 0.1, 0.0], [0.2, 0.8, 0.0], [1.0, 1.0, 0.0]])

    def test_reference_uses_validation_only(self):
        """El umbral se calcula sólo con validación; el test no interviene."""
        result = domain_check(self.x[0], self.meta, self.x, None)
        # El mínimo procede de v2 frente a t2; el vídeo de test no interviene.
        expected = float(np.dot(self.x[3], self.x[1]) / np.linalg.norm(self.x[3]))
        self.assertAlmostEqual(result["validation_minimum_cosine"], expected)

    def test_catalogue_like_query_is_not_flagged(self):
        """Una consulta parecida al catálogo no activa el aviso."""
        result = domain_check(np.array([0.95, 0.05, 0.0]), self.meta, self.x, None)
        self.assertFalse(result["outside_validation_range"])

    def test_unrelated_query_is_flagged(self):
        """Una consulta ajena al catálogo activa el aviso."""
        result = domain_check(np.array([0.0, 0.1, 1.0]), self.meta, self.x, None)
        self.assertTrue(result["outside_validation_range"])
        self.assertIn("no es fiable", result["domain_note"])

    def test_missing_originals_are_reported_explicitly(self):
        # Catálogo de 14 vídeos para que existan diez vecinos válidos.
        """Si falta el vídeo original, la salida lo indica en vez de mostrar una ruta rota."""
        n = 14
        meta = pd.DataFrame(
            dict(
                video_id=[f"c{i}" for i in range(n)],
                group=[f"g{i}" for i in range(n)],
                original_group=[f"g{i}" for i in range(n)],
                split=["train"] * 12 + ["validation"] * 2,
                path=["data/raw/no_existe.avi"] * n,
            )
        )
        x = np.column_stack([np.ones(n), np.linspace(0, 1, n), np.zeros(n)])
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            with patch(
                "video_recommender.inference.query_vector",
                return_value=(x[12], meta, x, "g12", "c12"),
            ), patch("video_recommender.inference.load_run", return_value=(root, {})):
                hits = recommend(method="probabilities")
        self.assertTrue(hits.original.eq("no incluido en la entrega").all())
        self.assertFalse(hits.attrs["domain"]["outside_validation_range"])


if __name__ == "__main__":
    unittest.main()
