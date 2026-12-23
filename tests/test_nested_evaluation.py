"""Protege separación de niveles, selección sin test y diversidad por fuente."""
import unittest
from unittest.mock import patch
import numpy as np
import pandas as pd
from video_recommender.experiments import METHODS
from video_recommender.settings import ROOT
from video_recommender.nested_evaluation import INNER_SPLITS, fold_plan, rank_outer, select_inner


def sample():
    """Catálogo sintético con varias categorías, grupos y clips."""
    return pd.DataFrame([
        dict(video_id=f'{category}_{group}_{clip}', category=category, group=f'{category}_{group}')
        for category in ['Biking', 'HorseRiding', 'Rowing']
        for group in range(12) for clip in range(2)
    ])


class NestedSelectionTests(unittest.TestCase):
    """Separación de niveles en la validación anidada."""

    def test_components_never_cross_levels_and_each_clip_is_external_once(self):
        """Ninguna componente cruza niveles y cada clip se evalúa fuera una sola vez."""
        meta = sample()
        seen = []
        for plan in fold_plan(meta):
            train, held = plan['train'], plan['held']
            seen.extend(held)
            self.assertFalse(set(meta.group.iloc[train]) & set(meta.group.iloc[held]))
            for inner in plan['inner'].values():
                self.assertTrue((inner[held] == -1).all())
                for fold in range(INNER_SPLITS):
                    valid = np.flatnonzero(inner == fold)
                    fit = np.flatnonzero((inner >= 0) & (inner != fold))
                    self.assertFalse(set(meta.group.iloc[fit]) & set(meta.group.iloc[valid]))
        self.assertEqual(sorted(seen), list(range(len(meta))))

    def test_insufficient_components_are_reported_as_uncovered(self):
        """Con menos de diez componentes, la consulta se marca como no cubierta."""
        meta = sample()
        train = np.arange(18)  # Nueve componentes, aunque hay dieciocho clips.
        held = np.array([24])
        plan = dict(fold=0, train=train, held=held)
        x = np.ones((len(meta), 3))
        rows, hits = rank_outer(meta, x, plan, diversify=True)
        self.assertFalse(rows[0]["covered"])
        self.assertEqual(rows[0]["p10"], 0)
        self.assertEqual(hits, [])

    def test_outer_labels_and_vectors_cannot_influence_internal_selection(self):
        """La selección interna nunca ve etiquetas ni vectores del pliegue externo."""
        meta = sample()
        vectors = {method: np.arange(len(meta), dtype=float)[:, None] for method in METHODS}
        plan = fold_plan(meta)[0]
        fitted_ids = []

        class Estimator:
            """Estimador falso que registra con qué vídeos se ajusta."""

            classes_ = np.array(['Biking', 'HorseRiding', 'Rowing'])

            def fit(self, x, y):
                """Guarda los identificadores de los vídeos usados para ajustar."""
                fitted_ids.extend(x[:, 0].astype(int).tolist())
                return self

            def predict(self, x):
                """Devuelve la categoría real del catálogo para cada fila."""
                return meta.category.iloc[x[:, 0].astype(int)].to_numpy()

            def predict_proba(self, x):
                """Probabilidades uniformes para las tres categorías."""
                return np.full((len(x), 3), 1 / 3)

        with patch('video_recommender.nested_evaluation.recipe', side_effect=lambda c: Estimator()), \
             patch('video_recommender.nested_evaluation.retrieval', return_value=dict(precision_at_10=1., coverage=1.)):
            first = select_inner(meta, vectors, plan)[0]
            changed = meta.copy()
            changed.loc[plan['held'], 'category'] = 'prohibido'
            poisoned = {key: value.copy() for key, value in vectors.items()}
            for value in poisoned.values():
                value[plan['held']] = 99999
            second = select_inner(changed, poisoned, plan)[0]
        self.assertEqual(first, second)
        self.assertFalse(set(fitted_ids) & set(plan['held']))
        self.assertTrue(set(fitted_ids).issubset(plan['train']))

    def test_diversification_returns_ten_components_without_using_labels_to_rank(self):
        """La diversificación devuelve diez componentes sin ordenar por categoría."""
        meta = sample()
        plan = fold_plan(meta)[0]
        x = np.random.default_rng(42).random((len(meta), 8))
        rows, hits = rank_outer(meta, x, plan, diversify=True)
        self.assertTrue(all(row['distinct_groups'] == 10 for row in rows))
        changed = meta.copy()
        changed['category'] = changed.category.map(dict(Biking='Rowing', Rowing='HorseRiding', HorseRiding='Biking'))
        _, second = rank_outer(changed, x, plan, diversify=True)
        self.assertEqual([row['candidate_id'] for row in hits], [row['candidate_id'] for row in second])
        gallery = set(meta.video_id.iloc[plan['train']])
        self.assertTrue(set(row['candidate_id'] for row in hits).issubset(gallery))


@unittest.skipUnless((ROOT/'runs/full-v2/reports/nested_selection_v1/summary.json').is_file(),
                     'requiere los resultados anidados de full-v2')
class SavedNestedStudyTests(unittest.TestCase):
    """Comprobaciones sobre la validación anidada guardada."""

    def test_historical_test_is_absent_and_every_development_clip_has_one_outer_prediction(self):
        """El test histórico no participa y cada clip de desarrollo tiene una predicción externa."""
        original = pd.read_csv(ROOT/'runs/full-v2/manifest.csv')
        folder = ROOT/'runs/full-v2/reports/nested_selection_v1'
        folds = pd.read_csv(folder/'folds.csv')
        predictions = pd.read_csv(folder/'outer_predictions.csv')
        development_ids = set(original.loc[original.split.ne('test'), 'video_id'])
        test_ids = set(original.loc[original.split.eq('test'), 'video_id'])
        self.assertEqual(len(test_ids), 86)
        self.assertEqual(set(predictions.video_id), development_ids)
        self.assertTrue(predictions.video_id.is_unique)
        self.assertFalse(test_ids & set(folds.video_id))
        self.assertEqual(int(folds.groupby('group').outer_fold.nunique().max()), 1)
        for outer in range(5):
            held = folds.outer_fold.eq(outer)
            for seed in [42, 43, 44]:
                assignments = folds[f'inner_for_outer_{outer}_seed_{seed}']
                self.assertTrue(assignments[held].eq(-1).all())
                self.assertEqual(set(assignments[~held]), set(range(5)))


if __name__ == '__main__':
    unittest.main()
