"""Publicación: cuaderno ejecutado, memoria en PDF, informe HTML y copias de la raíz.

Todos los documentos se generan desde los mismos artefactos de runs/<id>: ninguna cifra
se escribe a mano. ``publish`` coordina el orden; el resto son generadores por formato.
"""

import ast
import base64
import html
import json
import re
import shutil
import sys
import tempfile
from pathlib import Path
import nbformat
import pandas as pd
from PIL import Image
from .figures import image_path, make_figures
from .qualitative import score_judgments
from .report_utils import markdown_table as markdown_table, percent as percent
from .reports import TEMPLATES, render_source
from .results_summary import LIMITS_NOTE, PORTABLE_NOTE
from .settings import ROOT, checked_json, load_run


# ---------------------------------------------------------------- Coordinación de la publicación

# __all__ declara qué nombres exporta el módulo con «from publishing import *».
__all__ = ["context", "make_memory", "make_notebook", "make_pdf", "make_html",
           "publish", "percent", "markdown_table"]


def context(run_id):
    """Carga las evidencias canónicas de una ejecución para todos los documentos."""
    path, config = load_run(run_id)
    selection = checked_json(path / "selection.json", run_id)
    classifier = checked_json(
        path / "reports" / (selection["classifier"] + "_classification.json"), run_id
    )
    retrieval = checked_json(
        path / "reports" / (selection["recommender"] + "_retrieval.json"), run_id
    )
    baseline = checked_json(path / "reports/baseline.json", run_id)
    return dict(
        path=path,
        config=config,
        selection=selection,
        classifier=classifier,
        retrieval=retrieval,
        baseline=baseline,
        meta=pd.read_csv(path / "manifest.csv"),
        comparison=pd.read_csv(path / "reports/comparison.csv"),
        mobile_timing=pd.read_csv(path / "mobilenet_timing.csv"),
        mask_timing=pd.read_csv(path / "maskrcnn_timing.csv"),
        qualitative=score_judgments(run_id),
    )


def make_memory(c, template="memory.md.j2"):
    """Mantiene la API pública delegando tablas y redacción al generador declarativo."""
    from .reports import make_memory as render_memory

    return render_memory(c, template)


def publish(run_id="full-v2", execute_notebook=True):
    """Genera figuras, ejecuta el cuaderno y sincroniza documentos de la ejecución.

    No reentrena los modelos; en modo completo publica también las copias
    de entrada de la entrega. La evaluación humana y externa siguen pendientes.
    """
    # Orden: figuras → cuaderno ejecutado → memoria (Markdown y PDF) → anexo → HTML.
    make_figures(run_id)
    c = context(run_id)
    path = c["path"]
    folder = path / "reports/documentos"
    folder.mkdir(exist_ok=True)
    from .enhancements import make_extra_figures

    make_extra_figures(c)
    if (path / "transfer/results.json").exists():
        from .pedagogy import generate_figures

        generate_figures(c)
    notebook = make_notebook(c, execute_notebook)
    if execute_notebook:
        from .enhancements import record_demonstration

        record_demonstration(path)
    memory = make_memory(c)
    (folder / "MEMORIA.md").write_text(memory, encoding="utf-8")
    make_pdf(memory, folder / "Memoria_Deep_Learning.pdf")
    annex = make_memory(c, "annex.md.j2")
    (folder / "ANEXO_ROBUSTEZ.md").write_text(annex, encoding="utf-8")
    make_html(c)
    # La portada y los documentos de la raíz corresponden a la entrega de referencia.
    if run_id == "full-v2" and c["config"]["mode"] == "full":
        for name, text in [("MEMORIA.md", memory), ("ANEXO_ROBUSTEZ.md", annex)]:
            (ROOT / name).write_text(
                text.replace("(assets/", f"(runs/{run_id}/reports/documentos/assets/"), encoding="utf-8"
            )
        shutil.copy2(folder / "Memoria_Deep_Learning.pdf", ROOT / "Memoria_Deep_Learning.pdf")
        shutil.copy2(notebook, ROOT / "Practica_Deep_Learning.ipynb")
        write_entrypoint(run_id)
        if (folder / "Cuaderno_ejecutado.html").exists():
            shutil.copy2(folder / "Cuaderno_ejecutado.html", ROOT / "Cuaderno_ejecutado.html")
    print("Informe:", folder / "informe.html", flush=True)
    print("Cuaderno ejecutado:", notebook, flush=True)


# ---------------------------------------------------------------- Cuaderno ejecutado

def make_notebook(c, execute=True):
    """Carga celdas legibles y omite sólo secciones con evidencias opcionales ausentes."""
    path = c["path"]
    from .pedagogy import activation_reading

    data = dict(run_id=c["config"]["run_id"], limits_note=LIMITS_NOTE, portable_note=PORTABLE_NOTE,
                activation_reading=activation_reading(path)
                if (path/"reports/pedagogy/activations.json").is_file() else "")
    nb = nbformat.read(TEMPLATES/"notebook_source.ipynb", as_version=4)
    cells = []
    for cell in nb.cells:
        # Cada celda puede declarar qué archivos necesita; si faltan, se sustituye por un aviso.
        required = cell.metadata.pop("report_requires", [])
        fallback = cell.metadata.pop("report_unavailable", "")
        if not all((path/name).is_file() for name in required):
            if fallback:
                cells.append(nbformat.v4.new_markdown_cell(fallback))
            continue
        # render_source rellena las plantillas Jinja2 de la celda; ast.parse comprueba que el código es Python válido.
        cell.source = render_source(cell.source, **data)
        if cell.cell_type == "code":
            ast.parse(cell.source)
        cells.append(cell)
    nb.cells = cells
    nb.metadata = {
        "kernelspec": {
            "display_name": "Python 3 del proyecto",
            "language": "python",
            "name": "python3",
        },
        "language_info": {"name": "python", "version": "3.12"},
    }
    target = path / "reports/documentos/Practica_Deep_Learning.ipynb"
    target.parent.mkdir(parents=True, exist_ok=True)
    if execute:
        # nbclient ejecuta el cuaderno con un núcleo de Jupyter que usa el mismo Python del proyecto.
        from nbclient import NotebookClient
        from jupyter_client import KernelManager
        from jupyter_client.kernelspec import KernelSpecManager

        with tempfile.TemporaryDirectory(prefix="dl-notebook-") as temporary:
            spec = Path(temporary) / "python3"
            spec.mkdir()
            (spec / "kernel.json").write_text(
                json.dumps(
                    dict(
                        argv=[
                            sys.executable,
                            "-m",
                            "ipykernel_launcher",
                            "-f",
                            "{connection_file}",
                        ],
                        display_name="Python del proyecto",
                        language="python",
                    )
                ),
                encoding="utf-8",
            )
            manager = KernelManager(
                kernel_name="python3",
                kernel_spec_manager=KernelSpecManager(kernel_dirs=[temporary]),
            )
            try:
                # Se ejecutan todas las celdas en orden; timeout es el máximo de segundos por celda.
                NotebookClient(
                    nb, km=manager, timeout=1200, resources={"metadata": {"path": str(ROOT)}}
                ).execute()
            finally:
                if manager.has_kernel:
                    manager.shutdown_kernel(now=True)
    nbformat.write(nb, target)
    if execute:
        # nbconvert exporta el cuaderno ejecutado a HTML; se quitan los <script> para que sea estático.
        from nbconvert import HTMLExporter

        body, _ = HTMLExporter(
            template_name="lab", exclude_input_prompt=True, exclude_output_prompt=True
        ).from_notebook_node(nb)
        body = re.sub(
            r"<script\b[^>]*>.*?</script>",
            "",
            body,
            flags=re.IGNORECASE | re.DOTALL,
        )
        (path / "reports/documentos/Cuaderno_ejecutado.html").write_text(body, encoding="utf-8")
    return target


# ---------------------------------------------------------------- Memoria en PDF

def make_pdf(markdown, path):
    """Maquetación sencilla desde la misma fuente canónica que la memoria."""
    # ReportLab construye el PDF a partir de una lista («story») de párrafos, tablas e imágenes.
    from reportlab.platypus import (
        SimpleDocTemplate,
        Paragraph,
        Spacer,
        Table,
        TableStyle,
        Image as RLImage,
        KeepTogether,
        PageBreak,
        CondPageBreak,
    )
    from reportlab.platypus.tableofcontents import TableOfContents
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib import colors
    from reportlab.lib.units import cm
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont
    from xml.sax.saxutils import escape

    # Arial, si existe, para que los acentos y la ñ se vean bien; si no, Helvetica.
    regular = Path("C:/Windows/Fonts/arial.ttf")
    bold = Path("C:/Windows/Fonts/arialbd.ttf")
    font = "Helvetica"
    boldfont = "Helvetica-Bold"
    if regular.exists() and bold.exists():
        pdfmetrics.registerFont(TTFont("ReportArial", str(regular)))
        pdfmetrics.registerFont(TTFont("ReportArialBold", str(bold)))
        pdfmetrics.registerFontFamily("ReportArial", normal="ReportArial", bold="ReportArialBold")
        font = "ReportArial"
        boldfont = "ReportArialBold"
    # Estilos de párrafo: cuerpo, viñetas, títulos, pies de figura y celdas de tabla.
    styles = getSampleStyleSheet()
    styles.add(
        ParagraphStyle(
            name="BodyReport",
            fontName=font,
            fontSize=10,
            leading=14,
            spaceAfter=8,
            allowWidows=0,
            allowOrphans=0,
        )
    )
    styles.add(
        ParagraphStyle(
            name="BulletReport",
            fontName=font,
            fontSize=10,
            leading=14,
            spaceAfter=7,
            leftIndent=12,
            bulletIndent=0,
        )
    )
    styles.add(
        ParagraphStyle(
            name="TitleReport", fontName=boldfont, fontSize=22, leading=26, spaceAfter=15
        )
    )
    styles.add(
        ParagraphStyle(
            name="HeadingReport",
            fontName=boldfont,
            fontSize=14,
            leading=18,
            spaceBefore=15,
            spaceAfter=9,
            keepWithNext=True,
        )
    )
    styles.add(
        ParagraphStyle(
            name="CaptionReport",
            fontName=font,
            fontSize=8,
            leading=11,
            spaceAfter=10,
            textColor=colors.HexColor("#374151"),
        )
    )
    styles.add(ParagraphStyle(name="CellReport", fontName=font, fontSize=7.5, leading=10))
    styles.add(
        ParagraphStyle(
            name="SubheadingReport",
            fontName=boldfont,
            fontSize=11,
            leading=14,
            spaceBefore=10,
            spaceAfter=7,
            keepWithNext=True,
        )
    )

    def rich(text):
        """Escapa texto de la memoria y convierte negritas a marcado de ReportLab."""
        value = escape(text.replace("—", "-").replace("–", "-"))
        return re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", value)

    story = []
    # Los saltos de línea simples de Markdown pertenecen al mismo párrafo, también en informes nuevos.
    # Se agrupan las líneas de Markdown en párrafos, tablas, figuras y encabezados.
    lines, paragraph = [], []
    for raw in markdown.splitlines():
        block = not raw.strip() or raw.lstrip().startswith(("#", "|", "![", "- "))
        if block:
            if paragraph:
                lines.append(" ".join(paragraph))
                paragraph = []
            lines.append(raw)
        else:
            paragraph.append(raw.strip())
    if paragraph:
        lines.append(" ".join(paragraph))
    index = 0
    width = 17.4 * cm
    story.extend(
        [
            Spacer(1, 3 * cm),
            Paragraph("RECOMENDADOR DE VÍDEOS<br/>POR OBJETOS", styles["TitleReport"]),
            Spacer(1, 1 * cm),
            Paragraph("Proyecto fin de máster · Deep Learning", styles["HeadingReport"]),
            Paragraph("Joaquín Fernández Lobato", styles["BodyReport"]),
            Paragraph(
                "CNN preentrenada, clasificación y recomendación.<br/>Bonus: Mask R-CNN y nueva cabeza de objetos.",
                styles["BodyReport"],
            ),
            Spacer(1, 1 * cm),
            Paragraph("Memoria de resultados ejecutados y auditados", styles["HeadingReport"]),
            Paragraph(
                "Los límites de la evaluación se declaran una sola vez en el resumen.",
                styles["BodyReport"],
            ),
            PageBreak(),
            Paragraph("Índice", styles["TitleReport"]),
        ]
    )
    # Índice automático: se rellena con los encabezados en la segunda pasada de multiBuild.
    toc = TableOfContents()
    toc.levelStyles = [
        ParagraphStyle(name="IndexReport", fontName=font, fontSize=10, leading=15, spaceBefore=5)
    ]
    story.extend([toc, PageBreak()])
    while index < len(lines):
        line = lines[index].strip()
        if line.startswith("Proyecto fin de máster de Deep Learning."):
            index += 1
            continue
        if not line:
            index += 1
            continue
        # Tabla de Markdown: se leen todas sus filas y se descarta la fila separadora (---).
        if line.startswith("|"):
            table_lines = []
            while index < len(lines) and lines[index].strip().startswith("|"):
                table_lines.append(lines[index])
                index += 1
            rows = [
                [cell.strip() for cell in row.strip().strip("|").split("|")] for row in table_lines
            ]
            rows = [row for row in rows if not all(set(cell) <= set("-: ") for cell in row)]
            n = len(rows[0])
            widths = [width * 0.32] + [width * 0.68 / (n - 1)] * (n - 1) if n > 1 else [width]
            table = Table(
                [[Paragraph(rich(cell), styles["CellReport"]) for cell in row] for row in rows],
                colWidths=widths,
                repeatRows=1,
                hAlign="LEFT",
            )
            table.setStyle(
                TableStyle(
                    [
                        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e5edf5")),
                        ("VALIGN", (0, 0), (-1, -1), "TOP"),
                        ("GRID", (0, 0), (-1, -1), 0.3, colors.HexColor("#cad3df")),
                        ("LEFTPADDING", (0, 0), (-1, -1), 5),
                        ("RIGHTPADDING", (0, 0), (-1, -1), 5),
                        ("TOPPADDING", (0, 0), (-1, -1), 6),
                        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
                    ]
                )
            )
            if len(rows) <= 8:
                table.splitByRow = 0
            story.extend([table, Spacer(1, 9)])
            continue
        # Figura de Markdown ![pie](ruta): se escala para que quepa en la página y se une a su pie.
        match = re.match(r"!\[(.*?)\]\((.*?)\)", line)
        if match:
            image = path.parent / match.group(2)
            if image.exists():
                with Image.open(image) as picture:
                    ratio = picture.height / picture.width
                target_width = width
                height = target_width * ratio
                limit = (
                    18
                    if image.name == "activation_maps.png"
                    else 15 if image.name == "mask_examples.png" else 12
                ) * cm
                if height > limit:
                    target_width *= limit / height
                    height = limit
                story.append(
                    KeepTogether(
                        [
                            RLImage(str(image), width=target_width, height=height),
                            Paragraph(rich(match.group(1)), styles["CaptionReport"]),
                        ]
                    )
                )
            index += 1
            continue
        if line.startswith("# "):
            pass
        elif line.startswith("## "):
            if line == "## Referencias":
                story.append(CondPageBreak(12 * cm))
            story.append(Paragraph(rich(line[3:]), styles["HeadingReport"]))
        elif line.startswith("### "):
            story.append(Paragraph(rich(line[4:]), styles["SubheadingReport"]))
        else:
            bullet = line.startswith("- ")
            text = line[2:] if bullet else line
            story.append(
                Paragraph(
                    rich(text),
                    styles["BulletReport"] if bullet else styles["BodyReport"],
                    bulletText="-" if bullet else None,
                )
            )
        index += 1

    def footer(canvas, doc):
        """Dibuja identificación del documento y número de página."""
        canvas.setFont(font, 8)
        canvas.setFillColor(colors.HexColor("#6b7280"))
        canvas.drawString(1.8 * cm, 1.1 * cm, "Práctica Deep Learning · " + path.parents[2].name)
        canvas.drawRightString(19.2 * cm, 1.1 * cm, str(doc.page))

    class IndexedDocument(SimpleDocTemplate):
        """Documento con índice de secciones generado desde encabezados reales."""

        def afterFlowable(self, flowable):
            """Registra encabezados de sección en el índice omitiendo los de portada."""
            if isinstance(flowable, Paragraph) and flowable.style.name == "HeadingReport":
                title = flowable.getPlainText()
                # Los subtítulos de la portada no son secciones.
                if title in [
                    "Proyecto fin de máster · Deep Learning",
                    "Memoria de resultados ejecutados y auditados",
                ]:
                    return
                key = "section-" + str(self.seq.nextf("section"))
                self.canv.bookmarkPage(key)
                self.notify("TOCEntry", (0, title, self.page, key))

    # A4 (21 × 29,7 cm); invariant=1 hace el PDF reproducible (sin fecha de creación variable).
    document = IndexedDocument(
        str(path),
        pagesize=(21 * cm, 29.7 * cm),
        rightMargin=1.8 * cm,
        leftMargin=1.8 * cm,
        topMargin=1.7 * cm,
        bottomMargin=1.7 * cm,
        title="Recomendador de vídeos por objetos",
        author="Joaquín Fernández Lobato",
        invariant=1,
    )
    document.multiBuild(story, onFirstPage=footer, onLaterPages=footer)


# ---------------------------------------------------------------- Informe HTML navegable

def write_entrypoint(run_id):
    """Escribe reports/informe.html, que redirige al informe completo de la ejecución."""
    target = "../runs/" + run_id + "/reports/documentos/informe.html"
    (ROOT / "reports/informe.html").write_text(
        '<!doctype html><html lang="es"><meta charset="utf-8">'
        '<meta http-equiv="refresh" content="0;url=' + target + '">'
        '<title>Informe Deep Learning</title><a href="'
        + target
        + '">Abrir informe completo</a></html>',
        encoding="utf-8",
    )


def data_url(file):
    """Incrusta una imagen en el HTML como texto base64: el informe funciona sin carpetas aparte."""
    mime = "image/png" if Path(file).suffix.lower() == ".png" else "image/jpeg"
    return "data:" + mime + ";base64," + base64.b64encode(Path(file).read_bytes()).decode()


def make_html(c):
    """Informe HTML estático con métricas, explorador de recomendaciones y anexos."""
    from .report_utils import METHOD_NAMES, es, number, percent, spanish_table

    path, meta = c["path"], c["meta"]
    run_id = c["config"]["run_id"]
    thumbs = {}
    target = path / "reports/documentos/assets/thumbs"
    target.mkdir(parents=True, exist_ok=True)
    for row in meta.itertuples():
        for middle in [False, True]:
            source = image_path(path, row, middle)
            out = target / (row.video_id + ("_middle.jpg" if middle else "_first.jpg"))
            if source.resolve() != out.resolve():
                shutil.copy2(source, out)
        thumbs[row.video_id] = dict(
            category=es(row.category),
            group=row.group,
            image=data_url(target / (row.video_id + "_first.jpg")),
        )
    rankings = {
        method: checked_json(path / "reports" / (method + "_retrieval.json"), run_id)
        for method in c["comparison"].method
    }
    figures = "".join(
        '<figure><img src="'
        + data_url(path / "reports/documentos/assets/figures" / name)
        + '" alt="'
        + title
        + '"><figcaption>'
        + title
        + "</figcaption></figure>"
        for name, title in [
            ("dataset.png", "Datos y duración"),
            ("comparison.png", "Ablación y generalización"),
            ("confusion.png", "Matriz de confusión"),
            ("objects.png", "Objetos por categoría"),
            ("mask_examples.png", "Bonus de segmentación"),
            ("retrieval.png", "Recuperación por categoría"),
        ]
    )
    table = (
        c["comparison"][
            [
                "method",
                "validation_f1_macro",
                "test_f1_macro",
                "validation_p10",
                "test_p10",
                "test_coverage",
            ]
        ]
        .pipe(spanish_table, 4)
        .to_html(index=False)
    )
    payload = json.dumps(
        dict(thumbs=thumbs, rankings=rankings, selection=c["selection"],
             names={m: METHOD_NAMES.get(m, m) for m in rankings}), ensure_ascii=False
    ).replace("</", "<\\/")
    from .reports import event_html

    event_section = event_html(path)
    from .reports import final_view

    final = final_view(path)
    final_f1 = (final["test"]["final"]["all"] if final else c["classifier"]["test"])["f1_macro"]
    if final:
        event_section = (
            '<section class="panel"><h2>Modelo final por validación cruzada agrupada</h2>'
            + "".join(final["frames"][k].to_html(index=False) for k in ["cv", "comparison"])
            + "<p>La selección no usa el test. Los paneles siguientes describen la comparación histórica.</p></section>"
            + event_section
        )
    from .reports import quality_html

    event_section += quality_html(path)
    # Página completa con CSS y JavaScript incrustados; las llaves dobles {{ }} son llaves literales.
    page = f"""<!doctype html><html lang="es"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>Práctica Deep Learning</title><style>
body{{font:16px/1.5 system-ui,sans-serif;margin:0;background:#f3f6fa;color:#17293f}}main{{max-width:1220px;margin:auto;padding:32px}}h1{{font-size:34px;line-height:1.2}}.panel,details{{background:white;border:1px solid #dce4ee;border-radius:14px;padding:24px;margin:22px 0}}.metrics{{display:grid;grid-template-columns:repeat(auto-fit,minmax(190px,1fr));gap:12px}}.metric{{background:#e9f1fa;padding:18px;border-radius:10px}}.metric strong{{display:block;font-size:30px}}.grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(180px,1fr));gap:14px}}.card{{border:1px solid #dce4ee;border-radius:9px;padding:10px;overflow-wrap:anywhere;font-size:12px}}.card img{{width:100%;height:145px;object-fit:contain;background:#162235}}figure{{margin:20px 0}}figure>img{{max-width:100%;height:auto}}figcaption,.note{{font-size:13px;color:#4c5e73}}label{{display:inline-block;margin:8px 12px 8px 0}}select{{max-width:100%;padding:10px;border:1px solid #b4c2d3;border-radius:5px}}table{{border-collapse:collapse;width:100%;font-size:13px}}td,th{{padding:9px;border:1px solid #dce4ee;text-align:left}}.scroll{{overflow:auto}}summary{{font-size:20px;font-weight:600;cursor:pointer}}.tag{{color:#245d3d}}code{{overflow-wrap:anywhere}}a{{color:#175d9b}}</style></head><body><main>
<h1>Recomendador de vídeos por objetos</h1><p>Proyecto Deep Learning · Ejecución <strong>{html.escape(run_id)}</strong> · CNN preentrenada y bonus Mask R-CNN.</p>
<div class="metrics"><div class="metric"><strong>{len(meta)}</strong>vídeos únicos</div><div class="metric"><strong>{percent(final_f1)}</strong>F1 macro del clasificador en el test histórico</div><div class="metric"><strong>{percent(c['retrieval']['precision_at_10'])}</strong>Precision@10 por categoría</div><div class="metric"><strong>{number(c['mask_timing'].n_objects.sum(), 0)}</strong>instancias segmentadas</div></div>
<p class="note">Selección con validación. El test histórico ya fue inspeccionado: comparación retrospectiva. Precision@10 usa categoría como proxy; no equivale a satisfacción de usuarios.</p>
<p class="note">Auditoría posterior: se confirmaron dos parejas casi idénticas entre entrenamiento y validación en ciclismo. La validación original puede ser optimista. Se añadieron dos análisis de sensibilidad excluyendo grupos de entrenamiento y el método ganador se mantiene. El explorador conserva los rankings históricos; la API aplica además la exclusión de los grupos relacionados confirmados para consultas de fuentes conocidas. Consulte la memoria y sensitivity_comparison.csv para los resultados completos.</p>
{event_section}
<section class="panel"><h2>Explorar diez recomendaciones</h2><label for="method">Representación <select id="method"></select></label><label for="query">Consulta de test <select id="query"></select></label><div id="query-card"></div><h3>Vecinos por similitud coseno</h3><div id="results" class="grid"></div><p id="coverage" class="note"></p></section>
<details><summary>Comparación de seis métodos</summary><p>Clasificador histórico: {html.escape(METHOD_NAMES.get(c['selection']['classifier'], c['selection']['classifier']))}. Recomendador elegido: {html.escape(METHOD_NAMES.get(c['selection']['recommender'], c['selection']['recommender']))}.</p><div class="scroll">{table}</div><p>Cada método se ajusta con entrenamiento y se selecciona con validación. Los métodos no se ordenan por el test para elegir el ganador.</p></details>
<details><summary>Gráficas, objetos y máscaras</summary>{figures}</details>
<details><summary>Revisión visual y límites</summary><pre style="white-space:pre-wrap">{html.escape(json.dumps(c['qualitative'],ensure_ascii=False,indent=2))}</pre><p>Las hojas de inspección, el protocolo, las razones y puntuaciones se conservan en qualitative. Los vídeos originales no se redistribuyen en el ZIP.</p></details>
<details><summary>Reproducir y clasificar un archivo nuevo</summary><p>Instalar el entorno con setup.ps1 y Python 3.12. Ejecutar desde la carpeta del proyecto:</p><pre style="white-space:pre-wrap">python -m video_recommender classify --video mi_video.mp4\npython -m video_recommender recommend --video mi_video.mp4\npython -m video_recommender validate --run full-v2\npython -m video_recommender full --run pilot-v2 --pilot</pre><p>El informe es estático y funciona sin conexión. La inferencia de archivos nuevos usa la CLI, FFmpeg y pesos descargables. El modo piloto escribe en su propia ejecución.</p></details>
<script id="data" type="application/json">{payload}</script><script>
const data=JSON.parse(document.getElementById('data').textContent), method=document.getElementById('method'), query=document.getElementById('query');
for(const name of Object.keys(data.rankings)){{const o=document.createElement('option');o.value=name;o.textContent=data.names[name];method.append(o)}} method.value=data.selection.recommender;
function card(id,title,score){{const item=data.thumbs[id], box=document.createElement('div');box.className='card';const image=document.createElement('img');image.src=item.image;image.alt=item.category+' · '+id;const text=document.createElement('p');text.textContent=title+' · '+id+' · '+item.category+(score===undefined?'':' · coseno '+score.toFixed(3).replace('.',','));box.append(image,text);return box}}
function show(){{const item=data.rankings[method.value].queries[Number(query.value)];document.getElementById('query-card').replaceChildren(card(item.video_id,'Consulta'));const results=document.getElementById('results');results.replaceChildren(...item.recommendations.map((id,i)=>card(id,'#'+(i+1),item.similarities[i])));document.getElementById('coverage').textContent=item.covered?'Precision@10 por categoría de esta consulta: '+(100*item.precision_at_10).toFixed(0)+' %. Grupos distintos: '+item.distinct_recommended_groups+'.':'Sin objetos suficientes para esta representación. La consulta cuenta como cero en la evaluación; probar un método MobileNet.'}}
function populate(){{const previous=query.selectedOptions[0]?.textContent;query.replaceChildren();data.rankings[method.value].queries.forEach((q,i)=>{{const o=document.createElement('option');o.value=i;o.textContent=q.video_id;if(q.video_id===previous)o.selected=true;query.append(o)}});show()}}
method.addEventListener('change',populate);query.addEventListener('change',show);populate();
</script></main></body></html>"""
    transfer_file = path / "transfer/video_results.json"
    if transfer_file.exists():
        transfer = json.loads(transfer_file.read_text(encoding="utf-8"))
        crop = json.loads((path / "transfer/results.json").read_text(encoding="utf-8"))
        extra = f"""<details><summary>Bonus: nueva cabeza entrenada</summary><p>256 recortes anotados COCO, cuatro objetos, 160/48/48 imágenes fuente distintas. Extractor MobileNetV3 congelado; cabeza lineal con 3.844 parámetros. Selección por pérdida de validación. F1 macro de objetos en 48 recortes de prueba: {percent(crop['metrics']['test']['f1_macro'])}.</p><p>Extensión exploratoria sobre vídeos completos: F1 macro de test {percent(transfer['classification']['test']['f1_macro'])}; P@10 de test {percent(transfer['test_p10'])}. No sustituye al ganador histórico. El cambio de recortes a escenas completas introduce un cambio de dominio.</p><img style="max-width:100%" alt="Curvas de la nueva cabeza" src="{data_url(path/'reports/documentos/assets/figures/transfer_learning.png')}"></details><details><summary>Evaluación humana pendiente</summary><p>Cero valoraciones humanas. El formulario preparado tiene 74 parejas: piloto top-5 de seis consultas por conveniencia, con dos fotogramas estáticos por pareja y métodos ocultos al evaluador, sin doble ciego. Por decisión del autor no se ha completado.</p><a href="../../human_review/formulario.html">Abrir formulario pendiente</a><p>El test externo sí se ejecutó: sus resultados están en la memoria (sección del test externo).</p></details>"""
        page = page.replace('<script id="data"', extra + '<script id="data"')
    from .reports import html_panel

    page = page.replace('<script id="data"', html_panel(c) + '<script id="data"')
    if (path / "reports/pedagogy/activations.json").exists():
        from .pedagogy import architecture_rows, training_reading, activation_reading

        architecture = "".join(
            "<tr>" + "".join("<td>" + html.escape(cell) + "</td>" for cell in row) + "</tr>"
            for row in architecture_rows(path)
        )
        explanation = (
            "<details><summary>Arquitectura, entrenamiento y activaciones</summary>"
            "<table><tr><th>Etapa</th><th>Configuración</th></tr>" + architecture + "</table>"
            '<img style="max-width:100%" alt="Arquitectura de ambas variantes" src="'
            + data_url(path / "reports/documentos/assets/figures/architecture_details.png")
            + '">'
            "<p>"
            + html.escape(training_reading(path))
            + "</p><p>"
            + html.escape(activation_reading())
            + "</p>"
            '<img style="max-width:100%" alt="Activaciones ilustrativas, no causales" src="'
            + data_url(path / "reports/documentos/assets/figures/activation_maps.png")
            + '"></details>'
        )
        page = page.replace('<script id="data"', explanation + '<script id="data"')
    (path / "reports/documentos/informe.html").write_text(page, encoding="utf-8")
