"""Regresiones del cierre: no empaquetar actas de otra versión documental."""

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from video_recommender.revision_delivery import require_current_revision


class RevisionDeliveryTests(unittest.TestCase):
    """Comprobación del acta de revisión antes de empaquetar."""

    def check_record(self, recorded, expected):
        """Escribe un acta temporal y la compara con la esperada."""
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            file = root / "reports/revision_profesor_20261118/verification.json"
            file.parent.mkdir(parents=True)
            file.write_text(json.dumps(recorded), encoding="utf-8")
            with (
                patch("video_recommender.revision_delivery.load_run", return_value=(root, {})),
                patch("video_recommender.revision_delivery.verify_revision", return_value=expected),
            ):
                return require_current_revision()

    def test_accepts_same_artifacts_without_requiring_same_execution_time(self):
        """Se acepta un acta con los mismos artefactos aunque cambie la hora."""
        expected = {"schema": "revision-artifacts-v2", "artifacts": {"notebook": "new"}}
        recorded = dict(expected, verified_at="previous verification time")
        self.assertEqual(self.check_record(recorded, expected), expected)

    def test_rejects_old_notebook_or_legacy_record_before_packaging(self):
        """Se rechaza un acta con un cuaderno antiguo o de otro esquema."""
        expected = {"schema": "revision-artifacts-v2", "artifacts": {"notebook": "new"}}
        for recorded in [
            {"schema": "revision-artifacts-v2", "artifacts": {"notebook": "old"}},
            {"status": "passed", "notebook_sha256": "old"},
        ]:
            with self.subTest(recorded=recorded):
                with self.assertRaisesRegex(ValueError, "desactualizada"):
                    self.check_record(recorded, expected)


if __name__ == "__main__":
    unittest.main()
