"""Ayudas de las auditorías: parejas de fotogramas y fuentes relacionadas."""
import unittest
import numpy as np
import pandas as pd
from scripts.audit_enhancements import distinct_matches
from video_recommender.inference import related_catalogue


class AuditHelperTests(unittest.TestCase):
    """Regla de dos coincidencias distintas y unión de fuentes relacionadas."""

    def test_repeated_single_frame_does_not_supply_two_matches(self):
        """Un mismo fotograma repetido no cuenta como dos coincidencias."""
        self.assertFalse(distinct_matches(np.array([[1, 2, 3], [20, 20, 20]])))
        self.assertFalse(distinct_matches(np.array([[1, 20], [2, 20], [3, 20]])))

    def test_disjoint_alternative_not_blocked_by_first_pair(self):
        """Una pareja alternativa disjunta se detecta aunque la primera la bloquee."""
        self.assertTrue(distinct_matches(np.array([[1, 2], [3, 20]])))
        self.assertTrue(distinct_matches(np.array([[1, 20], [20, 1]])))

    def test_known_related_sources_share_runtime_exclusion_group(self):
        """Las fuentes relacionadas conocidas comparten grupo de exclusión."""
        meta = pd.DataFrame(
            dict(
                original_group=["Biking_g05", "Biking_g11", "Biking_g09"],
                group=["Biking_g05", "Biking_g11", "Biking_g09"],
            )
        )
        result = related_catalogue(meta, [["Biking_g05", "Biking_g11"]])
        self.assertEqual(result.group[0], result.group[1])
        self.assertNotEqual(result.group[0], result.group[2])
        self.assertEqual(meta.group[0], "Biking_g05")


if __name__ == "__main__":
    unittest.main()
