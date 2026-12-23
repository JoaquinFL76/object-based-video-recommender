"""Test externo: intervalo por autor, acta previa y reproducción desde vectores."""

import json
import unittest
import numpy as np
import pandas as pd

from video_recommender.external_test import FOLDER, author_bootstrap, validate_external_test
from video_recommender.settings import ROOT


class AuthorBootstrapTests(unittest.TestCase):
    """Intervalo bootstrap que remuestrea autores."""

    def test_perfect_scores_give_degenerate_interval(self):
        """Con todos los aciertos, el intervalo es [1, 1]."""
        rows = pd.DataFrame(dict(category=["a", "a", "b", "b"], author=["x", "y", "z", "w"]))
        self.assertEqual(author_bootstrap(rows, [1, 1, 1, 1], iterations=50), [1.0, 1.0])

    def test_interval_contains_the_mean(self):
        """El intervalo contiene la media observada."""
        rows = pd.DataFrame(dict(category=["a"] * 6 + ["b"] * 6, author=list("aabbccddeeff")))
        values = np.array([1, 0, 1, 1, 0, 1, 1, 1, 0, 1, 1, 0])
        low, high = author_bootstrap(rows, values, iterations=500)
        self.assertLessEqual(low, values.mean())
        self.assertGreaterEqual(high, values.mean())


@unittest.skipUnless((ROOT / "runs/full-v2" / FOLDER / "summary.json").is_file(), "requiere full-v2")
class SavedExternalTestTests(unittest.TestCase):
    """Reproducción del test externo guardado."""

    def test_reproduces_from_saved_vectors(self):
        """El test externo se reproduce desde los vectores guardados (69 vídeos)."""
        self.assertEqual(validate_external_test("full-v2")["videos"], 69)

    def test_record_declares_frozen_state_and_enough_authors(self):
        """Comprueba lo que declara el acta; no demuestra el orden temporal."""
        folder = ROOT / "runs/full-v2" / FOLDER
        protocol = json.loads((folder / "protocol.json").read_text(encoding="utf-8"))
        self.assertEqual(protocol["status"], "frozen_before_predictions")
        self.assertTrue(all(n >= 10 for n in protocol["independent_authors"].values()))


if __name__ == "__main__":
    unittest.main()
