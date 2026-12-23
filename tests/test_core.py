"""Operaciones puras: agregación por vídeo, partición por grupos y vecinos."""
import unittest
import numpy as np
import pandas as pd
from video_recommender.core import aggregate, split_groups, neighbors


class CoreTests(unittest.TestCase):
    """Agregación, partición y vecinos de core.py."""

    def test_duration_invariance(self):
        """Repetir los mismos fotogramas no cambia el vector del vídeo."""
        np.testing.assert_allclose(aggregate([1, 2], [.8, .4], 3),
                                   aggregate([1, 2, 1, 2], [.8, .4, .8, .4], 3))

    def test_groups_never_cross_splits(self):
        """Ningún grupo de origen aparece en dos particiones."""
        rows = [dict(category=c, group=f'{c}_{g}', video_id=f'{c}_{g}_{i}')
                for c in ['a', 'b', 'c'] for g in range(25) for i in range(4)]
        result = split_groups(pd.DataFrame(rows))
        self.assertTrue((result.groupby('group').split.nunique() == 1).all())
        self.assertEqual(set(result.split), {'train', 'validation', 'test'})

    def test_neighbors_exclude_same_source_and_zero_vectors(self):
        """Los vecinos excluyen la propia fuente y los vectores nulos."""
        vectors = np.array([[1., 0], [1., 0], [.9, .1], [0., 0], [0., 1]])
        meta = pd.DataFrame(dict(video_id=list('abcde'), group=['g1','g1','g2','g3','g4']))
        found = neighbors(vectors[0], vectors, meta, k=2, exclude_id='a', exclude_group='g1')
        self.assertEqual(found.video_id.tolist(), ['c', 'e'])

    def test_invalid_prediction(self):
        """Predicciones vacías o inválidas se rechazan con ValueError."""
        with self.assertRaises(ValueError):
            aggregate([], [])
        with self.assertRaises(ValueError):
            aggregate([1000], [.5])


if __name__ == '__main__':
    unittest.main()
