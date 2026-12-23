"""Pruebas negativas: un campo secundario obsoleto debe rechazar la validación."""

import copy
import json
import unittest
from unittest.mock import patch
import numpy as np
import pandas as pd

from video_recommender import external_test, transfer_confirmation
from video_recommender.contracts import require_same
from video_recommender.settings import ROOT

RUN = ROOT / "runs/full-v2"


class RequireSameTests(unittest.TestCase):
    """Comparación tolerante de resultados guardados y recalculados."""

    def test_accepts_rounding_and_extra_stored_metadata(self):
        """Se aceptan diferencias de redondeo y metadatos guardados adicionales."""
        require_same({"a": 0.1, "b": [1, "x"]}, {"a": 0.1 + 1e-9, "b": [1, "x"], "nota": "extra"}, "ok")

    def test_rejects_changed_missing_or_shorter_values(self):
        """Se rechazan valores cambiados, ausentes o listas más cortas."""
        for stored in [{"a": 0.2, "b": [1]}, {"a": 0.1}, {"a": 0.1, "b": []}, {"a": 0.1, "b": [2]}, {"a": None, "b": [1]}]:
            with self.subTest(stored=stored), self.assertRaises(ValueError):
                require_same({"a": 0.1, "b": [1]}, stored, "campo")


@unittest.skipUnless((RUN / external_test.FOLDER / "summary.json").is_file(), "requiere full-v2")
class ExternalValidatorTests(unittest.TestCase):
    """El validador del test externo detecta cualquier campo alterado."""

    @classmethod
    def setUpClass(cls):
        """Prepara una sola vez los datos compartidos por las pruebas de la clase."""
        folder = RUN / external_test.FOLDER
        with np.load(folder / "features.npz", allow_pickle=False) as data:
            cls.result = external_test.evaluate(RUN, pd.read_csv(folder / "videos.csv"), data["X"])

    def check_rejected(self, detail, summary):
        """Comprueba que la validación falla con los resultados alterados."""
        with patch("video_recommender.external_test.evaluate", return_value=(detail, summary)):
            with self.assertRaises(ValueError):
                external_test.validate_external_test("full-v2")

    def test_every_summary_field_is_compared(self):
        """Alterar cualquier campo del resumen hace fallar la validación."""
        detail, summary = self.result
        for key, value in summary.items():
            altered = copy.deepcopy(summary)
            altered[key] = value + 1 if isinstance(value, (int, float)) else (
                {k: v + 0.5 for k, v in value.items()} if isinstance(value, dict) else list(value)[:-1])
            with self.subTest(key=key):
                self.check_rejected(detail, altered)

    def test_every_prediction_column_is_compared(self):
        """Alterar cualquier columna de predicciones hace fallar la validación."""
        detail, summary = self.result
        for column in ["predicted", "confidence", "p10", "warned", "nearest_cosine"]:
            altered = detail.copy()
            value = altered.at[altered.index[0], column]
            altered[column] = altered[column].astype(object)
            altered.at[altered.index[0], column] = "otra" if isinstance(value, str) else (
                not value if isinstance(value, (bool, np.bool_)) else float(value) + 0.5)
            with self.subTest(column=column):
                self.check_rejected(altered, summary)

    def test_record_is_bound_to_current_model_and_list(self):
        """El acta queda ligada al modelo final y a la lista de vídeos actuales."""
        original = external_test.digest_file
        for name in ["final_model.joblib", "videos.csv"]:
            calls = []

            def altered(path, name=name, calls=calls):
                # La primera lectura de videos.csv corresponde a artifacts.json; se altera la del acta.
                """Simula un cambio en la huella leída para el acta."""
                if path.name == name:
                    calls.append(path)
                    if name == "final_model.joblib" or len(calls) == 2:
                        return "0" * 64
                return original(path)

            with self.subTest(name=name), patch("video_recommender.external_test.digest_file", side_effect=altered):
                with self.assertRaisesRegex(ValueError, "acta externa"):
                    external_test.validate_external_test("full-v2")


@unittest.skipUnless((RUN / transfer_confirmation.FOLDER / "summary.json").is_file(), "requiere full-v2")
class ConfirmationValidatorTests(unittest.TestCase):
    """El validador de la confirmación compara también campos secundarios."""

    def test_secondary_fields_and_confidences_are_compared(self):
        """También se comparan los campos secundarios y las confianzas."""
        folder = RUN / transfer_confirmation.FOLDER
        labels = pd.read_csv(folder / "selection.csv").label.to_numpy()
        with np.load(folder / "features.npz", allow_pickle=False) as data:
            predicted, probabilities, summary = transfer_confirmation.score(RUN, data["X"], labels)
        cases = [(predicted, probabilities * 0.9, summary)]
        for key, value in [("f1_macro", 0.5), ("accuracy_wilson95", [0.1, 0.2]), ("confusion_matrix", [[0]]),
                           ("per_class", {**summary["per_class"], "boat": 0.1})]:
            cases.append((predicted, probabilities, {**summary, key: value}))
        for case in cases:
            with patch("video_recommender.transfer_confirmation.score", return_value=case):
                with self.assertRaises(ValueError):
                    transfer_confirmation.validate_confirmation("full-v2")


class DeviationRecordTests(unittest.TestCase):
    """Registro de desviaciones entre la propuesta inicial y el acta ejecutada."""

    def test_initial_proposal_and_executed_record_are_distinguished(self):
        """La propuesta inicial y el acta ejecutada se distinguen sin contradicciones."""
        record = json.loads((RUN / "reports/external_test_v1_desviaciones.json").read_text(encoding="utf-8"))
        proposal = json.loads((RUN / "reports/external_evaluation_protocol.json").read_text(encoding="utf-8"))
        self.assertEqual(proposal["status"], "planned_not_executed")
        self.assertIn("revisor independiente", record["deviations"][0]["proposal"])


if __name__ == "__main__":
    unittest.main()
