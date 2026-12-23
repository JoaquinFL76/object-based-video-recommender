"""Presentación: formato numérico español, estructura de la memoria y accesos del menú."""

import subprocess
import sys
import unittest

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from video_recommender.report_utils import number, percent
from video_recommender.figures import SpanishFormatter, spanish_ticks
from video_recommender.settings import ROOT

class SpanishNumberTests(unittest.TestCase):
    """Formato numérico español en textos y figuras."""

    def test_decimal_comma_and_thousands_point(self):
        """Coma decimal y punto de millares."""
        self.assertEqual(number(2971952, 0), "2.971.952")
        self.assertEqual(number(0.13674, 5), "0,13674")
        self.assertEqual(number(1234.5), "1.234,50")
        self.assertEqual(number(-60.47), "-60,47")

    def test_percent_keeps_two_decimals_and_space(self):
        """Porcentajes con dos decimales y espacio antes de «%»."""
        self.assertEqual(percent(0.989222), "98,92 %")
        self.assertEqual(percent(1, 0), "100 %")

    def test_figure_ticks_use_decimal_comma(self):
        """Los ejes de las figuras usan coma decimal."""
        fig, ax = plt.subplots()
        ax.plot([0, 0.5, 1], [0, 0.25, 1])
        spanish_ticks(fig)
        self.assertIsInstance(ax.yaxis.get_major_formatter(), SpanishFormatter)
        fig.canvas.draw()
        labels = [t.get_text() for t in ax.get_yticklabels() if t.get_text()]
        self.assertTrue(any("," in label for label in labels))
        self.assertFalse(any("." in label for label in labels))
        plt.close(fig)

@unittest.skipUnless(
    (ROOT / "runs/full-v2/reports/post_audit/transfer_diagnostics.json").exists(),
    "requiere los artefactos de full-v2",
)
class MemoryStructureTests(unittest.TestCase):
    """Estructura y redacción de la memoria generada."""

    @classmethod
    def setUpClass(cls):
        """Prepara una sola vez los datos compartidos por las pruebas de la clase."""
        from video_recommender.publishing import context, make_memory

        cls.text = make_memory(context("full-v2"))
        cls.annex = make_memory(context("full-v2"), "annex.md.j2")
        cls.headings = [line for line in cls.text.splitlines() if line.startswith("#")]

    def section(self, heading):
        """Devuelve el texto de una sección de la memoria hasta el siguiente encabezado."""
        start = self.text.index(heading)
        end = self.text.find("\n## ", start + len(heading))
        return self.text[start : end if end >= 0 else len(self.text)]

    def test_single_computed_conclusion(self):
        """La conclusión aparece una sola vez y se calcula desde los resultados."""
        conclusions = self.section("## Conclusiones y siguientes experimentos")
        self.assertEqual(conclusions.count("Elijo "), 1)
        self.assertEqual(conclusions.count("Se realizaron ambos bonus"), 1)
        self.assertNotIn("Se resuelve el flujo obligatorio", self.text)
        self.assertIn("puntos porcentuales de diferencia", conclusions)

    def test_review_is_declared_as_not_independent(self):
        """El anexo declara que la revisión no es independiente."""
        self.assertNotIn("auditoría independiente", self.text)
        self.assertNotIn("## Análisis complementarios de robustez", self.text)
        self.assertIn("## Análisis complementarios de robustez", self.annex)
        self.assertIn("no la hizo un evaluador humano independiente", self.annex)

    def test_final_and_historical_results_are_both_shown(self):
        """Se muestran el modelo final y el histórico."""
        selection = self.section("## Diseño experimental y selección")
        self.assertIn("### Selección final por validación cruzada agrupada", selection)
        for label in ["Final: validación cruzada", "Histórico: una validación", "elegir con el test"]:
            self.assertIn(label, selection)

    def test_sections_follow_reading_order(self):
        """Las secciones siguen el orden de lectura previsto."""
        index = {heading: i for i, heading in enumerate(self.headings)}
        self.assertLess(
            index["## Errores y límites"], index["### Activaciones y diagnóstico de casos conocidos"]
        )
        self.assertLess(
            index["### Activaciones y diagnóstico de casos conocidos"],
            index["## Reproducibilidad y comprobación de entrega"],
        )
        transfer = self.section("## Bonus de transfer learning: cabeza de objetos")
        self.assertLess(
            transfer.index("Se ha entrenado una nueva cabeza"),
            transfer.index("### Arquitectura y decisiones de entrenamiento"),
        )

    def test_cautions_and_numbers_are_not_repeated_or_mixed(self):
        """Las advertencias no se repiten y no se mezclan formatos numéricos."""
        self.assertEqual(self.text.count("no demuestra convergencia"), 1)
        self.assertNotIn("`", self.text)
        self.assertNotIn("2,971,952", self.text)
        self.assertIn("2.971.952", self.text)
        self.assertNotIn("dos sensibilidades", self.text)

class MenuTests(unittest.TestCase):
    """Enlaces de la documentación."""

    def test_guide_is_linked_from_readme(self):
        """El README enlaza con el glosario de la guía."""
        readme = (ROOT / "README.md").read_text(encoding="utf-8")
        self.assertIn("GUIA_DE_CONSULTA.md#glosario", readme)
        self.assertTrue((ROOT / "GUIA_DE_CONSULTA.md").is_file())

if __name__ == "__main__":
    unittest.main()
