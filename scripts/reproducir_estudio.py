"""Reproduce uno de los estudios posteriores al experimento histórico.

Cada estudio reescribe sólo su carpeta en runs/<ejecución>/reports. «seleccion», «anidada»,
«eventos» y «cabeza» usan vectores incluidos; «dominio» y «externo» necesitan los vídeos
descargados en data/. El test externo se ejecuta una sola vez: si su acta existe, se detiene.
"""
import argparse
import json
from pathlib import Path
import sys

# Añade la raíz del proyecto a la ruta de importación para usar el paquete sin instalarlo.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def run(name, run_id):
    """Importa y ejecuta el estudio pedido; cada import se hace aquí para cargar sólo lo necesario."""
    if name == "seleccion":
        from video_recommender.grouped_cv import run_grouped_cv
        return run_grouped_cv(run_id)
    if name == "anidada":
        from video_recommender.nested_evaluation import run_nested_evaluation
        return run_nested_evaluation(run_id)
    if name == "eventos":
        from video_recommender.event_study import run_event_study, validate_event_study
        run_event_study(run_id)
        return validate_event_study(run_id)
    if name == "cabeza":
        from video_recommender.transfer_confirmation import run_confirmation
        return run_confirmation(run_id)
    if name == "dominio":
        from video_recommender.domain_study import prepare_negatives, run_domain_study
        prepare_negatives(run_id)
        return run_domain_study(run_id)
    from video_recommender.external_test import run_external_test
    return run_external_test(run_id)


if __name__ == "__main__":
    # argparse lee los argumentos de la línea de órdenes; choices limita los estudios válidos.
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("estudio", choices=["seleccion", "anidada", "eventos", "cabeza", "dominio", "externo"])
    parser.add_argument("--run", default="full-v2")
    arguments = parser.parse_args()
    # UTF-8 en la consola de Windows para que los acentos se muestren bien.
    sys.stdout.reconfigure(encoding="utf-8")
    print(json.dumps(run(arguments.estudio, arguments.run), ensure_ascii=False, indent=2, default=str))
