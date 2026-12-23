"""Métricas de ranking de la revisión visual: DCG y nDCG."""
import unittest
from video_recommender.qualitative import dcg, ndcg


class RankingMetricTests(unittest.TestCase):
    """DCG y nDCG de la revisión visual."""

    def test_perfect_ranking(self):
        """El mejor orden posible tiene nDCG 1."""
        self.assertAlmostEqual(ndcg([2, 1, 0], [0, 1, 2]), 1.0)

    def test_reversing_ranking_reduces_score(self):
        """Invertir el orden reduce el nDCG."""
        self.assertLess(ndcg([0, 1, 2], [0, 1, 2]), 1.0)

    def test_no_relevant_candidates(self):
        """Sin candidatos relevantes, el nDCG es 0."""
        self.assertEqual(ndcg([0, 0], [0, 0]), 0.0)

    def test_dcg_discount_is_rank_sensitive(self):
        """La misma relevancia vale más en una posición anterior."""
        self.assertGreater(dcg([2, 0]), dcg([0, 2]))


if __name__ == "__main__":
    unittest.main()
