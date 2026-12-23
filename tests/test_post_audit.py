"""Regresiones de la variante diversificada y de los límites de uso."""

import unittest
from unittest.mock import patch
from pathlib import Path
import tempfile
import numpy as np
import pandas as pd

from video_recommender.core import neighbors
from video_recommender.inference import recommend


class PostAuditTests(unittest.TestCase):
    """Recomendación diversificada y escritura sólo en la sesión."""

    def setUp(self):
        """Prepara un catálogo pequeño reutilizado por las pruebas de la clase."""
        self.meta = pd.DataFrame(
            dict(
                video_id=["a", "b", "c", "d"],
                group=["one", "one", "two", "three"],
                original_group=["one", "one", "two", "three"],
                path=["data/raw/a.avi"] * 4,
            )
        )
        self.x = np.array([[1.0, 0.0], [1.0, 0.0], [0.8, 0.2], [0.5, 0.5]])

    def test_diversification_changes_redundant_ranking(self):
        """La diversificación sustituye vecinos redundantes del mismo grupo."""
        base = neighbors(self.x[0], self.x, self.meta, k=3)
        diverse = neighbors(self.x[0], self.x, self.meta, k=3, max_per_group=1)
        self.assertEqual(base.video_id.tolist(), ["a", "b", "c"])
        self.assertEqual(diverse.video_id.tolist(), ["a", "c", "d"])
        self.assertTrue(diverse.group.is_unique)

    def test_diversification_respects_source_exclusion(self):
        """La diversificación sigue excluyendo la fuente de la consulta."""
        result = neighbors(self.x[0], self.x, self.meta, k=2, exclude_group="one", max_per_group=1)
        self.assertEqual(result.video_id.tolist(), ["c", "d"])

    def test_not_enough_groups_is_explicit(self):
        """Si no hay grupos suficientes, se lanza un error explícito."""
        with self.assertRaises(ValueError):
            neighbors(self.x[0], self.x, self.meta, k=4, max_per_group=1)

    def test_recommend_writes_session_only(self):
        """recommend sólo escribe en session/, nunca en los resultados."""
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "reports").mkdir()
            evidence = root / "reports/last_recommendations.csv"
            evidence.write_text("immutable evidence", encoding="utf-8")
            with patch(
                "video_recommender.inference.query_vector",
                return_value=(self.x[0], self.meta, self.x, None, None),
            ), patch("video_recommender.inference.load_run", return_value=(root, {})), patch(
                "video_recommender.inference.neighbors", return_value=self.meta
            ), patch("video_recommender.inference.domain_check", return_value={}):
                recommend(method="probabilities")
            self.assertEqual(evidence.read_text(), "immutable evidence")
            self.assertTrue((root / "session/last_recommendations.csv").exists())


if __name__ == "__main__":
    unittest.main()
