"""Confirmación del bonus: intervalo, independencia de las imágenes y reproducción."""

import json
import unittest

from video_recommender.settings import ROOT
from video_recommender.transfer_confirmation import FOLDER, validate_confirmation, wilson


class WilsonTests(unittest.TestCase):
    """Intervalo de Wilson al 95 %."""

    def test_matches_known_interval(self):
        """Coincide con un intervalo de Wilson calculado de antemano."""
        low, high = wilson(44, 48)
        self.assertAlmostEqual(low, 0.80447, places=4)
        self.assertAlmostEqual(high, 0.96712, places=4)

    def test_interval_narrows_with_more_crops(self):
        """Con más recortes, el intervalo se estrecha."""
        small, large = wilson(44, 48), wilson(184, 200)
        self.assertLess(large[1] - large[0], small[1] - small[0])


@unittest.skipUnless((ROOT / "runs/full-v2" / FOLDER / "summary.json").is_file(), "requiere full-v2")
class SavedConfirmationTests(unittest.TestCase):
    """Reproducción de la confirmación guardada."""

    def test_reproduces_from_saved_vectors_without_new_images(self):
        """La confirmación se reproduce desde los vectores, sin imágenes nuevas."""
        result = validate_confirmation("full-v2")
        self.assertEqual(result["crops"], 200)

    def test_head_was_not_retrained(self):
        """La cabeza del bonus no se reentrenó en la confirmación."""
        summary = json.loads((ROOT / "runs/full-v2" / FOLDER / "summary.json").read_text(encoding="utf-8"))
        self.assertFalse(summary["head_retrained"])
        self.assertTrue(summary["selected_before_download"])


if __name__ == "__main__":
    unittest.main()
