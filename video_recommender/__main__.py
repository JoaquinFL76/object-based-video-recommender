"""Línea de órdenes (CLI) de la práctica. Cada ejecución conserva sus propios artefactos.

Se invoca con ``python -m video_recommender <orden>``. Ejemplos:

    python -m video_recommender validate
    python -m video_recommender classify --video-id v_Biking_g01_c01
    python -m video_recommender recommend --video-id v_Biking_g01_c01 --diversify
"""

import argparse
import json
import sys
from .experiments import METHODS

# Ayuda en español de cada orden, en el orden natural del experimento.
COMMANDS = {
    "download": "Descarga los vídeos de UCF101 de las tres categorías.",
    "prepare": "Crea el manifiesto y las particiones de una ejecución nueva.",
    "extract": "Extrae fotogramas e infiere con MobileNet y Mask R-CNN.",
    "train": "Entrena y evalúa los clasificadores y recomendadores.",
    "report": "Genera figuras, cuaderno ejecutado, memoria y anexo.",
    "validate": "Comprueba artefactos, modelos y contratos sin escribir nada.",
    "full": "Ejecuta todo el experimento de principio a fin.",
    "classify": "Clasifica un vídeo del catálogo o un archivo nuevo.",
    "recommend": "Recomienda los diez vídeos más parecidos.",
}


def main():
    """Lee los argumentos, ejecuta la orden pedida e imprime su resultado."""
    # La consola de Windows puede no usar UTF-8; así se imprimen bien las tildes.
    for stream in [sys.stdout, sys.stderr]:
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    # argparse interpreta la línea de órdenes; cada orden es un «subparser» con sus opciones.
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True, title="órdenes")
    download = commands.add_parser("download", help=COMMANDS["download"])
    download.add_argument("--limit", type=int, default=0, help="Vídeos por categoría; 0 descarga todos")
    for name in [
        "prepare",
        "extract",
        "train",
        "report",
        "validate",
        "full",
        "classify",
        "recommend",
    ]:
        p = commands.add_parser(name, help=COMMANDS[name])
        p.add_argument("--run", default="full-v2", dest="run_id", help="Identificador de la ejecución")
        if name in ["prepare", "full"]:
            p.add_argument("--pilot", action="store_true", help="Ejecución piloto con pocos vídeos")
        if name == "extract":
            p.add_argument("--stage", choices=["all", "mobilenet", "maskrcnn"], default="all",
                           help="Red que se ejecuta; «all» ejecuta las dos")
        if name == "recommend":
            p.add_argument(
                "--diversify", action="store_true", help="Máximo un clip por grupo relacionado"
            )
        if name in ["report", "full"]:
            p.add_argument("--skip-notebook", action="store_true", help="No ejecuta el cuaderno")
        if name in ["classify", "recommend"]:
            p.add_argument("--method", choices=METHODS, help="Representación histórica; por defecto, el modelo final")
            # Hay que indicar exactamente una de las dos formas de elegir el vídeo.
            g = p.add_mutually_exclusive_group(required=True)
            g.add_argument("--video-id", help="Identificador de un vídeo del catálogo")
            g.add_argument("--video", help="Ruta de un archivo de vídeo nuevo")
    args = parser.parse_args()
    # Las importaciones van dentro de cada rama para cargar sólo lo que necesita la orden.
    if args.command == "download":
        if args.limit < 0:
            parser.error("limit debe ser >= 0")
        from .data import download

        download(args.limit)
    elif args.command == "prepare":
        from .experiments import prepare

        print(prepare(args.run_id, args.pilot))
    elif args.command == "extract":
        from .experiments import extract_mobilenet, extract_masks

        if args.stage in ["all", "mobilenet"]:
            extract_mobilenet(args.run_id)
        if args.stage in ["all", "maskrcnn"]:
            extract_masks(args.run_id)
    elif args.command == "train":
        from .modeling import train_and_evaluate

        train_and_evaluate(args.run_id)
    elif args.command == "report":
        from .publishing import publish

        publish(args.run_id, execute_notebook=not args.skip_notebook)
    elif args.command == "validate":
        from .validation import validate

        print(json.dumps(validate(args.run_id), indent=2, ensure_ascii=False))
    elif args.command == "full":
        from .data import download
        from .experiments import run_extraction
        from .modeling import train_and_evaluate
        from .publishing import publish
        from .validation import validate

        download(10 if args.pilot else 0)
        run_extraction(args.run_id, args.pilot)
        train_and_evaluate(args.run_id)
        publish(args.run_id, execute_notebook=not args.skip_notebook)
        print(json.dumps(validate(args.run_id, save_report=True), ensure_ascii=False, indent=2))
    elif args.command == "classify":
        from .inference import classify

        print(
            json.dumps(
                classify(args.run_id, args.method, args.video_id, args.video),
                ensure_ascii=False,
                indent=2,
            )
        )
    elif args.command == "recommend":
        from .inference import recommend
        from .report_utils import es, number

        hits = recommend(
            args.run_id, args.method, args.video_id, args.video, diversify=args.diversify
        )
        # Tabla de salida con cabeceras y categorías en español y coseno con coma decimal.
        table = hits[["video_id", "category", "similarity", "original"]].assign(
            category=hits.category.map(es), similarity=hits.similarity.map(lambda value: number(value, 3)),
        )
        table.columns = ["Vídeo", "Categoría", "Coseno", "Original"]
        print(table.to_string(index=False))
        domain = hits.attrs["domain"]
        prefix = "AVISO: " if domain["outside_validation_range"] else ""
        print(
            f"{prefix}{domain['domain_note']} Coseno con el vecino de entrenamiento más próximo: "
            f"{number(domain['nearest_train_cosine'], 3)}; mínimo en validación: "
            f"{number(domain['validation_minimum_cosine'], 3)}."
        )


if __name__ == "__main__":
    try:
        main()
    except (ValueError, FileNotFoundError) as error:
        # Los errores previstos se muestran como un mensaje breve, sin traza de Python.
        print(f"Error: {error}", file=sys.stderr)
        raise SystemExit(2)
