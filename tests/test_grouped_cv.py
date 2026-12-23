"""Selección por validación cruzada agrupada: regla, pliegues y modelo de la CLI."""

import json
import unittest
import pandas as pd

from video_recommender.event_study import reviewed_links
from video_recommender.grouped_cv import FOLDER, SEEDS, assign_folds, choose, development, load_final_model
from video_recommender.settings import ROOT


class SelectionRuleTests(unittest.TestCase):
    """Regla de selección de la validación cruzada agrupada."""

    ranks = pd.DataFrame(dict(method=["frequency", "probabilities"], coverage=[1.0, 1.0], p10_mean=[0.9, 0.95]))

    def test_highest_mean_f1_wins(self):
        """Gana la combinación con mayor F1 medio."""
        table = pd.DataFrame(dict(method=["frequency", "probabilities"], C=[1.0, 100.0], f1_mean=[0.95, 0.99]))
        self.assertEqual(choose(table, self.ranks), dict(classifier="probabilities", C=100.0, recommender="probabilities"))

    def test_ties_prefer_fixed_method_order_and_then_lower_c(self):
        """Ante empate, decide el orden fijo de métodos y después el menor C."""
        table = pd.DataFrame(dict(
            method=["probabilities", "frequency", "frequency"], C=[0.1, 10.0, 1.0], f1_mean=[0.99, 0.99, 0.99]))
        chosen = choose(table, self.ranks)
        self.assertEqual((chosen["classifier"], chosen["C"]), ("frequency", 1.0))

    def test_coverage_comes_before_precision_for_retrieval(self):
        """Para recomendar, la cobertura pesa antes que la P@10."""
        ranks = pd.DataFrame(dict(method=["frequency", "mask_area"], coverage=[1.0, 0.98], p10_mean=[0.9, 0.99]))
        table = pd.DataFrame(dict(method=["frequency"], C=[1.0], f1_mean=[0.9]))
        self.assertEqual(choose(table, ranks)["recommender"], "frequency")


@unittest.skipUnless((ROOT / "runs/full-v2" / FOLDER / "test.json").is_file(), "requiere full-v2")
class SavedStudyTests(unittest.TestCase):
    """Comprobaciones sobre el estudio guardado de full-v2."""

    def test_related_sources_stay_in_one_fold_and_test_is_absent(self):
        """Las fuentes relacionadas quedan en un solo pliegue y el test no participa."""
        path, meta, dev = development("full-v2")
        folds = assign_folds(meta, dev)
        test_ids = set(meta.loc[meta.split.eq("test"), "video_id"])
        self.assertFalse(test_ids & set(folds.video_id))
        original = meta.set_index("video_id").original_group
        for link in reviewed_links(path):
            rows = folds.loc[folds.video_id.map(original).isin(link["groups"])]
            for seed in SEEDS:
                self.assertEqual(rows[f"fold_{seed}"].nunique(), 1)

    def test_default_classifier_is_the_final_model(self):
        """Sin método explícito, la CLI usa el modelo final elegido."""
        selection = json.loads((ROOT / "runs/full-v2" / FOLDER / "selection.json").read_text(encoding="utf-8"))
        bundle = load_final_model("full-v2")
        self.assertEqual(bundle["estimator"][-1].C, selection["C"])
        self.assertEqual(bundle["training_videos"], 347)


if __name__ == "__main__":
    unittest.main()
