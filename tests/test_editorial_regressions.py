"""Coherencia de poblaciones, codificación, referencias y avisos de la entrega."""

from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import re
import tempfile
import unittest
from unittest.mock import patch
from urllib.parse import unquote, urlsplit

import pandas as pd
from video_recommender.report_utils import es, number
from video_recommender.settings import ROOT

RUN = ROOT / "runs/full-v2"


class ExternalReferenceTests(unittest.TestCase):
    def test_reference_is_selected_in_development_not_in_either_test(self):
        """El histórico y el externo sólo se puntúan; no deciden la clase constante."""
        from video_recommender.reports import external_reference

        development = ["HorseRiding"] * 131 + ["Biking"] * 108 + ["Rowing"] * 108
        meta = pd.DataFrame({"category": development + ["Biking"] * 1000,
                             "split": ["train"] * 347 + ["test"] * 1000})
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary)
            file = path / "reports/external_test_v1/videos.csv"
            file.parent.mkdir(parents=True)
            pd.DataFrame({"category": ["Biking"] * 30 + ["HorseRiding"] * 20 + ["Rowing"] * 19}).to_csv(file, index=False)
            result = external_reference(path, meta)
            self.assertEqual(result["development_class"], "HorseRiding")
            self.assertEqual(result["development_videos"], 347)
            self.assertAlmostEqual(result["development_accuracy"], 20 / 69)
            self.assertAlmostEqual(result["test_majority_share"], 30 / 69)
            pd.DataFrame({"category": ["Biking"] * 69}).to_csv(file, index=False)
            changed = external_reference(path, meta)
            self.assertEqual(changed["development_class"], "HorseRiding")
            self.assertEqual(changed["development_accuracy"], 0)


@unittest.skipUnless((RUN / "manifest.csv").is_file(), "requiere full-v2")
class EditorialRegressionTests(unittest.TestCase):
    def test_coverage_cell_distinguishes_historical_and_final_training(self):
        """La salida calcula 247/100 para el histórico y 347 para el modelo final."""
        template = json.loads((ROOT / "video_recommender/report_templates/notebook_source.ipynb").read_text(encoding="utf-8"))
        sources = ["".join(c["source"]) for c in template["cells"] if c["cell_type"] == "code"]
        source = next(s for s in sources if "coverage_rows = []" in s)
        namespace = dict(meta=pd.read_csv(RUN / "manifest.csv"), RUN=RUN, pd=pd,
                         es=es, number=number, display=lambda value: None)
        output = io.StringIO()
        with redirect_stdout(output):
            exec(compile(source, "coverage_cell", "exec"), namespace)
        text = output.getvalue()
        self.assertIn("histórica usa 247 vídeos de entrenamiento y 100 de validación", text)
        self.assertIn("347 vídeos de desarrollo; el modelo final se reajusta con los 347", text)
        self.assertNotIn("El ajuste final utiliza los 247", text)

    def test_event_tables_read_utf8_even_with_a_cp1252_default(self):
        """Los acentos no dependen de la codificación predeterminada de Windows."""
        from video_recommender.reports import event_view

        original = Path.read_text

        def cp1252_default(path, *args, **kwargs):
            if not args and "encoding" not in kwargs:
                kwargs["encoding"] = "cp1252"
            return original(path, *args, **kwargs)

        with patch.object(Path, "read_text", cp1252_default):
            criteria = event_view(RUN)["frames"]["relations"]["Criterio"].tolist()
        self.assertTrue(any("unión" in value for value in criteria))
        self.assertFalse(any("Ã" in value or "Â" in value for value in criteria))

    def test_readme_file_links_and_markdown_fragments_exist(self):
        """Se comprueban los archivos enlazados y también sus anclas Markdown."""
        text = (ROOT / "README.md").read_text(encoding="utf-8")
        for target in re.findall(r'(?<!!)\[[^\]]+\]\(([^)]+)\)', text):
            parsed = urlsplit(target)
            if parsed.scheme or not parsed.path:
                continue
            file = ROOT / unquote(parsed.path)
            with self.subTest(target=target):
                self.assertTrue(file.is_file())
                if parsed.fragment:
                    anchors = set()
                    fenced = False
                    for line in file.read_text(encoding="utf-8").splitlines():
                        if line.startswith("```"):
                            fenced = not fenced
                        if not fenced and re.match(r'^#{1,6}\s+', line):
                            title = re.sub(r'^#{1,6}\s+', '', line).lower()
                            title = re.sub(r'[^\w\s-]', '', title)
                            anchors.add(re.sub(r'\s', '-', title))
                    self.assertIn(unquote(parsed.fragment), anchors)

if __name__ == "__main__":
    unittest.main()
