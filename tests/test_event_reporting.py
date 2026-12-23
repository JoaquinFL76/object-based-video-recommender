"""Protege la separación transitiva de fuentes y la generación documental estricta."""
import ast
from pathlib import Path
import tempfile
import subprocess
import sys
import unittest
import pandas as pd
from jinja2 import UndefinedError
from video_recommender.event_study import event_partition
from video_recommender.reports import render_source
from video_recommender.publishing import make_notebook


class EventPartitionTests(unittest.TestCase):
    """Partición que une fuentes relacionadas antes de dividir."""

    def setUp(self):
        """Prepara un catálogo pequeño reutilizado por las pruebas de la clase."""
        self.meta = pd.DataFrame([
            dict(video_id=f'{category}_{group}_{clip}', category=category,
                 group=f'{category}_{group}', original_group=f'{category}_{group}',
                 split=['train', 'validation', 'test'][group % 3],
                 sha256=f'{category}_{group}_{clip}')
            for category in ['Biking', 'HorseRiding', 'Rowing']
            for group in range(12) for clip in range(2)
        ])

    def test_transitive_links_stay_together_without_mutating_input(self):
        """Las uniones transitivas quedan en la misma partición y el catálogo de entrada no cambia."""
        before = self.meta.copy(deep=True)
        links = [['Biking_0', 'Biking_1'], ['Biking_1', 'Biking_2']]
        result = event_partition(self.meta, links)
        linked = result[result.original_group.isin(['Biking_0', 'Biking_1', 'Biking_2'])]
        self.assertEqual(linked.group.nunique(), 1)
        self.assertEqual(linked.split.nunique(), 1)
        self.assertTrue(before.equals(self.meta))
        self.assertTrue(result.equals(event_partition(self.meta, links)))
        self.assertEqual(result.video_id.tolist(), before.video_id.tolist())

    def test_invalid_or_cross_category_relation_is_rejected(self):
        """Se rechazan relaciones con grupos desconocidos o de otra categoría."""
        for pair in [['Biking_0', 'unknown'], ['Biking_0', 'Rowing_0']]:
            with self.subTest(pair=pair), self.assertRaises(ValueError):
                event_partition(self.meta, [pair])


class DeclarativeReportTests(unittest.TestCase):
    """Generación de documentos desde plantillas estrictas."""

    def test_loading_event_tables_preserves_the_plot_backend(self):
        """Cargar las tablas de eventos no cambia el backend de matplotlib elegido."""
        result = subprocess.run([
            sys.executable, "-B", "-c",
            "import matplotlib; matplotlib.use('svg'); "
            "from video_recommender.reports import event_view; "
            "assert matplotlib.get_backend().lower() == 'svg'",
        ], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_required_data_cannot_disappear_silently(self):
        """Un dato requerido ausente en una plantilla provoca un error."""
        with self.assertRaises(UndefinedError):
            render_source('Resultado: {{ metric.f1 }}', metric={})

    def test_optional_sections_are_omitted_and_all_code_remains_parseable(self):
        """Las secciones opcionales sin datos se omiten y el código del cuaderno sigue siendo válido."""
        import nbformat

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            target = make_notebook(dict(path=path, config=dict(run_id='pilot-v2')), execute=False)
            nb = nbformat.read(target, as_version=4)
            code = [cell for cell in nb.cells if cell.cell_type == 'code']
            for cell in code:
                ast.parse(cell.source)
                self.assertEqual(cell.outputs, [])
            source = '\n'.join(cell.source for cell in nb.cells)
            self.assertIn("RUN_ID = 'pilot-v2'", source)
            self.assertNotIn('event_result =', source)
            self.assertNotIn('head_candidates =', source)


if __name__ == '__main__':
    unittest.main()
