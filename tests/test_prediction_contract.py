"""Regresiones frente a CSV corruptos que podrían pasar un simple recuento de filas."""

import unittest
import numpy as np
import pandas as pd
from video_recommender.contracts import validate_frame_predictions


class PredictionContractTests(unittest.TestCase):
    """Contrato del DataFrame frame, class, confidence."""

    def setUp(self):
        """Prepara un catálogo pequeño reutilizado por las pruebas de la clase."""
        self.frame = pd.DataFrame(
            {
                "frame": [1, 2],
                "class": ["bicycle", "horse"],
                "confidence": np.array([0.9, 0.8], dtype=np.float32),
            }
        )

    def test_valid_api_output_preserves_float32(self):
        """Una salida válida conserva el tipo float32 de la confianza."""
        result = validate_frame_predictions(self.frame, 2, {"bicycle", "horse"})
        self.assertEqual(result["dtypes"]["confidence"], "float32")

    def test_schema_requires_three_ordered_columns(self):
        """Se exigen exactamente tres columnas en orden."""
        for frame in [self.frame[["class", "frame", "confidence"]], self.frame.assign(extra=0)]:
            with self.subTest(columns=frame.columns.tolist()), self.assertRaises(ValueError):
                validate_frame_predictions(frame, 2)

    def test_missing_null_or_infinite_predictions_are_rejected(self):
        """Se rechazan clases vacías y confianzas NaN o infinitas."""
        for column, value in [("class", None), ("confidence", np.nan), ("confidence", np.inf)]:
            frame = self.frame.copy()
            frame.loc[0, column] = value
            with self.subTest(column=column, value=value), self.assertRaises(ValueError):
                validate_frame_predictions(frame, 2)
        with self.assertRaises(ValueError):
            validate_frame_predictions(self.frame.iloc[:1], 2)

    def test_duplicate_gap_and_out_of_order_frames_are_rejected(self):
        """Se rechazan fotogramas repetidos, con huecos o desordenados."""
        for ids in [[1, 1], [1, 3], [2, 1]]:
            frame = self.frame.assign(frame=ids)
            with self.subTest(ids=ids), self.assertRaises(ValueError):
                validate_frame_predictions(frame, 2)

    def test_text_and_boolean_numbers_are_rejected(self):
        """Se rechazan números escritos como texto o como valores lógicos."""
        for frame in [
            self.frame.assign(frame=["1", "2"]),
            self.frame.assign(confidence=[".9", ".8"]),
            self.frame.assign(confidence=[True, False]),
        ]:
            with self.subTest(dtypes=frame.dtypes.to_dict()), self.assertRaises(ValueError):
                validate_frame_predictions(frame, 2)

    def test_blank_unknown_and_out_of_range_values_are_rejected(self):
        """Se rechazan clases en blanco o desconocidas y confianzas fuera de [0, 1]."""
        with self.assertRaises(ValueError):
            validate_frame_predictions(self.frame.assign(**{"class": [" ", "horse"]}), 2)
        with self.assertRaises(ValueError):
            validate_frame_predictions(self.frame, 2, {"bicycle"})
        with self.assertRaises(ValueError):
            validate_frame_predictions(self.frame.assign(confidence=[-0.1, 1.1]), 2)


if __name__ == "__main__":
    unittest.main()
