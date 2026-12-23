"""Verifica el estudio posterior y liga su acta a los artefactos actuales.

El acta de revisión (reports/revision_profesor_20261118/verification.json) guarda las
huellas de los documentos, estudios y módulos entregados. complete_delivery.py la
regenera; validate comprueba que sigue al día.
"""

from datetime import datetime, timezone
import json
import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score
from .settings import ROOT, load_run, digest_file, write_json


def verify_revision(run_id="full-v2", save_report=False):
    """Recalcula candidatos sin entrenar y registra un alcance preempaquetado.

    No incluye el hash del propio ZIP ni del acta. Las huellas finales del ZIP
    se conservan fuera de él para evitar una dependencia autorreferente.
    """
    path, _ = load_run(run_id)
    folder = path / "reports/revision_profesor_20261118"
    study = json.loads((folder / "study.json").read_text(encoding="utf-8"))
    # El estudio debe declarar que la cabeza no se evaluó en test y el clasificador sí.
    if (
        study.get("head_test_evaluated") is not False
        or study.get("classifier_historical_test_evaluated") is not True
        or "test_evaluated" in study
    ):
        raise ValueError("El estudio debe distinguir prueba de cabeza y clasificador")
    source = ROOT / "scripts/study_training_coverage.py"
    from .source_provenance import source_digest

    # El script del estudio puede tener comentarios nuevos; se compara con la versión que lo produjo.
    if source_digest(source) != study["study_source_sha256"]:
        raise ValueError("La fuente del estudio no corresponde al acta")
    # Los vectores congelados y el conjunto de recortes deben ser los que usó el estudio.
    crop_file = path / "transfer/crop_features.npz"
    if digest_file(crop_file) != study["frozen_features_sha256"]:
        raise ValueError("Los vectores congelados del estudio han cambiado")
    if digest_file(path / "transfer/dataset.json") != study["source_dataset_sha256"]:
        raise ValueError("El dataset de recortes del estudio ha cambiado")
    meta = pd.read_csv(path / "manifest.csv")
    # Candidato reajustado con desarrollo: debe cubrir exactamente desarrollo y test.
    refit = json.loads((folder / "development_refit.json").read_text(encoding="utf-8"))
    development = meta.split.isin(["train", "validation"]).to_numpy()
    test = meta.split.eq("test").to_numpy()
    if (
        set(refit["train_ids"]) != set(meta.loc[development, "video_id"])
        or set(refit["test_ids"]) != set(meta.loc[test, "video_id"])
        or len(refit["train_ids"]) != int(development.sum())
        or not refit["selected_before_scoring_test"]
        or refit["production_model_replaced"]
    ):
        raise ValueError("Alcance del candidato de desarrollo incoherente")
    model_file = folder / refit["checkpoint"]
    if digest_file(model_file) != refit["checkpoint_sha256"]:
        raise ValueError("Candidato de desarrollo modificado")
    feature_file = path / "features" / (refit["method"] + ".npz")
    if digest_file(feature_file) != refit["feature_sha256"]:
        raise ValueError("Vectores del candidato modificados")
    with np.load(feature_file, allow_pickle=False) as data:
        if not np.array_equal(data["video_ids"], meta.video_id.to_numpy()):
            raise ValueError("Orden de vectores incompatible")
        # joblib.load carga el modelo de scikit-learn guardado; sólo es seguro con archivos propios.
        predicted = joblib.load(model_file).predict(data["X"][test])
    truth = meta.loc[test, "category"]
    scores = [accuracy_score(truth, predicted), f1_score(truth, predicted, average="macro")]
    if not np.allclose(scores, [refit["accuracy"], refit["f1_macro"]], atol=1e-12):
        raise ValueError("Las métricas del candidato no se reproducen")
    candidates = pd.read_csv(folder / "head_candidates.csv")
    artifacts = [source, crop_file, model_file, feature_file]
    with np.load(crop_file, allow_pickle=False) as data:
        mask = data["split"] == "validation"
        x = torch.from_numpy(data["X"][mask])
        y = torch.from_numpy(data["y"][mask]).long()
    # Cada cabeza candidata se vuelve a puntuar en validación con sus pesos guardados.
    for candidate in candidates.itertuples():
        checkpoint = folder / candidate.checkpoint
        if digest_file(checkpoint) != candidate.sha256:
            raise ValueError("Cabeza candidata modificada")
        head = torch.nn.Linear(960, 4)
        head.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
        head.eval()
        with torch.inference_mode():
            logits = head(x)
            # Entropía cruzada: la pérdida con la que se entrenó la cabeza.
            loss = float(torch.nn.functional.cross_entropy(logits, y))
        f1 = f1_score(y.numpy(), logits.argmax(1).numpy(), average="macro")
        if not np.allclose([loss, f1], [candidate.validation_loss, candidate.validation_f1]):
            raise ValueError("Las métricas de la cabeza candidata no se reproducen")
        artifacts.append(checkpoint)
    # Artefactos del estudio de la cabeza y, a continuación, los documentos entregados.
    artifacts += [
        folder / name
        for name in ["study.json", "development_refit.json", "head_candidates.csv", "head_curve.csv"]
    ]
    artifacts += [
        ROOT / name
        for name in [
            "Practica_Deep_Learning.ipynb", "Cuaderno_ejecutado.html",
            "MEMORIA.md", "ANEXO_ROBUSTEZ.md", "Memoria_Deep_Learning.pdf",
        ]
    ]
    event_folder = path / "reports/event_separation_v1"
    if (event_folder / "summary.json").is_file():
        from .event_study import validate_event_study

        validate_event_study(run_id)
        artifacts += [event_folder / name for name in ["summary.json", "artifacts.json"]]
        artifacts += [path / "reports" / name / "artifacts.json"
                      for name in ["grouped_cv_v1", "domain_warning_v1", "transfer_confirmation_v1", "external_test_v1"]]
        artifacts += sorted((path / "reports").glob("external_test_v1_*.*"))
        artifacts += sorted((path / "reports/external_test_v1_seleccion").glob("*"))
        artifacts += sorted((ROOT / "video_recommender/report_templates").glob("*"))
        artifacts += [ROOT / "video_recommender" / name for name in [
            "publishing.py", "reports.py", "event_study.py",
            "grouped_cv.py", "domain_study.py", "transfer_confirmation.py", "external_test.py",
            "source_provenance.py", "report_utils.py",
        ]]
        # Copias conservadas del código que produjo los resultados y recibo de revisiones.
        artifacts += sorted((ROOT / "video_recommender/provenance").glob("*"))
    nested_folder = path / "reports/nested_selection_v1"
    if (nested_folder / "summary.json").is_file():
        from .nested_evaluation import validate_nested_evaluation

        validate_nested_evaluation(run_id)
        artifacts += [nested_folder / name for name in ["artifacts.json", "summary.json"]]
        artifacts += [ROOT / "video_recommender" / name for name in ["nested_evaluation.py", "reports.py"]]
    # El cuaderno entregado debe tener todas sus celdas ejecutadas y ninguna con error.
    notebook = json.loads((ROOT / "Practica_Deep_Learning.ipynb").read_text(encoding="utf-8"))
    cells = [cell for cell in notebook["cells"] if cell["cell_type"] == "code"]
    if any(
        cell.get("execution_count") is None
        or any(output["output_type"] == "error" for output in cell.get("outputs", []))
        for cell in cells
    ):
        raise ValueError("El cuaderno no está ejecutado íntegramente sin errores")
    result = dict(
        status="passed",
        schema="revision-artifacts-v2",
        verified_at=datetime.now(timezone.utc).isoformat(),
        scope="Artefactos actuales del estudio y documentos, antes de empaquetar; no certifica el ZIP",
        zip_hash_location="SHA256.txt, fuera del ZIP",
        artifacts={str(file.relative_to(ROOT)).replace("\\", "/"): digest_file(file)
                   for file in artifacts},
        notebook_code_cells=len(cells),
        notebook_errors=0,
        all_development_used=int(development.sum()),
        classifier_refit_validated=True,
        head_candidates_validated=len(candidates),
        head_test_evaluated=False,
        classifier_historical_test_evaluated=True,
        human_evaluation="pending",
        external_test="executed" if (path / "reports/external_test_v1/summary.json").is_file() else "pending",
    )
    # Sólo complete_delivery.py guarda el acta; validate la recalcula sin escribir.
    if save_report:
        write_json(folder / "verification.json", result)
    return result


def require_current_revision(run_id="full-v2"):
    """Rechaza un acta obsoleta antes de crear una carpeta de empaquetado."""
    path, _ = load_run(run_id)
    current = verify_revision(run_id)
    recorded = json.loads(
        (path / "reports/revision_profesor_20261118/verification.json").read_text(
            encoding="utf-8"
        )
    )
    if (
        recorded.get("schema") != current["schema"]
        or recorded.get("artifacts") != current["artifacts"]
    ):
        raise ValueError("Acta de revisión desactualizada: ejecutar complete_delivery.py")
    return current
