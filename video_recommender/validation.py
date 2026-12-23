"""Comprobaciones de sólo lectura: artefactos, modelos, bonus y análisis complementarios."""

import json
import sys
from datetime import datetime
from zoneinfo import ZoneInfo
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.metrics.pairwise import cosine_similarity
from .contracts import validate_frame_predictions
from .core import neighbors
from .experiments import METHODS, load_features
from .inference import related_catalogue
from .modeling import load_model, metrics, predict_operational
from .settings import CATEGORIES, ROOT, checked_json, digest_file, load_run, write_json


# ---------------------------------------------------------------- Validación general

def require(condition, message):
    """Rechaza una invariante incumplida sin depender de python -O."""
    if not condition:
        raise ValueError(message)


def validate(run_id="full-v2", save_report=False):
    """Recalcula evidencias y compatibilidad con alcance completo o portable.

    Sólo guarda validation.json con save_report=True. La preparación técnica
    no acredita evaluación humana; el test externo se valida desde sus vectores si existe.
    """
    path, config = load_run(run_id)
    meta = pd.read_csv(path / "manifest.csv")
    # Mínimo de vídeos por categoría: 10 en el piloto y 100 en la ejecución completa.
    minimum = 10 if config["mode"] == "pilot" else 100
    require(set(meta.category) == set(CATEGORIES), "Categorías incompletas")
    require(meta.groupby("category").size().min() >= minimum, "No se cumple el mínimo de vídeos")
    require(
        meta.sha256.is_unique and meta.video_id.is_unique, "Fuentes o identificadores duplicados"
    )
    require(
        (meta.groupby("group").split.nunique() == 1).all(),
        "Hay grupos compartidos entre particiones",
    )
    require(
        (meta.groupby("original_group").split.nunique() == 1).all(), "Se dividió un grupo original"
    )
    # En la entrega portable no hay vídeos ni fotogramas: se valida lo que sí se incluye.
    portable = config.get("delivery_portable", False)
    images_checked = 0
    sources_checked = 0
    all_frames = dict(mobilenet=0, maskrcnn=0)
    instances = 0
    prediction_contracts_verified = 0
    allowed_classes = frozenset(
        json.loads((path / "mobilenet_labels.json").read_text(encoding="utf-8"))
    )
    # Recorrido por vídeo: huella de la fuente, fotogramas, contrato de predicciones y máscaras.
    for ordinal, row in enumerate(meta.itertuples(), 1):
        raw = ROOT / row.path
        if raw.is_file():
            require(digest_file(raw) == row.sha256, f"Vídeo fuente cambiado: {row.video_id}")
            sources_checked += 1
        elif not portable:
            raise FileNotFoundError(f"Falta el vídeo fuente {raw}")
        for stage, size in [("mobilenet", (224, 224)), ("maskrcnn", (320, 240))]:
            folder = path / "predictions" / stage / row.video_id
            marker = json.loads((folder / "complete.json").read_text(encoding="utf-8"))
            all_frames[stage] += marker["n_frames"]
            photos = sorted((ROOT / marker["frame_folder"]).glob("*.jpg"))
            if not portable:
                require(
                    len(photos) == marker["n_frames"],
                    f"Secuencia incompleta: {stage}/{row.video_id}",
                )
                require(
                    [f.stem for f in photos] == [f"{i:06d}" for i in range(1, len(photos) + 1)],
                    "Numeración no consecutiva",
                )
            for file in photos:
                with Image.open(file) as image:
                    require(image.size == size, f"Resolución incorrecta: {file}")
                    # load() decodifica la imagen completa: detecta JPG dañados.
                    image.load()
                images_checked += 1
            if stage == "mobilenet":
                predictions = pd.read_csv(folder / "predictions.csv")
                validate_frame_predictions(predictions, marker["n_frames"], allowed_classes)
                prediction_contracts_verified += 1
                probability_file = folder / "probabilities.npz"
                if probability_file.exists():
                    with np.load(probability_file) as saved:
                        p = saved["probabilities"]
                        require(
                            p.shape == (len(predictions), 1000),
                            "Dimensión de probabilidades incorrecta",
                        )
                        require(
                            # Cada fila de probabilidades debe sumar 1 (salida de softmax).
                            np.allclose(p.sum(1), 1, atol=1e-5), "Probabilidades no normalizadas"
                        )
                elif not portable:
                    raise FileNotFoundError(f"Faltan probabilidades de {row.video_id}")
            else:
                objects = pd.read_csv(folder / "objects.csv")
                index = pd.read_csv(folder / "frame_index.csv")
                require(len(index) == marker["n_frames"], "No se cuentan fotogramas vacíos")
                require(
                    int(index.n_instances.sum()) == len(objects) == marker["n_objects"],
                    "Índice de instancias inconsistente",
                )
                require(
                    objects.area_fraction.between(0, 1).all()
                    and objects.area_percent.between(0, 100).all(),
                    "Área inválida",
                )
                require(
                    objects.confidence.between(0.5, 1).all(), "Objeto por debajo del umbral fijado"
                )
                require(
                    np.allclose(
                        objects.area_percent.to_numpy(dtype=float),
                        100 * objects.area_fraction.to_numpy(dtype=float),
                    ),
                    "Porcentaje de área inconsistente",
                )
                instances += len(objects)
        if ordinal % 50 == 0 or ordinal == len(meta):
            print(
                f"Auditados {ordinal}/{len(meta)} vídeos; {images_checked} imágenes decodificadas",
                file=sys.stderr,
                flush=True,
            )
    selection = checked_json(path / "selection.json", run_id)
    verified_models = 0
    verified_queries = 0
    # Por método: se recalculan las métricas y los diez vecinos de cada consulta de test.
    for method in METHODS:
        _, x, labels, marker = load_features(run_id, method)
        bundle, _, _ = load_model(run_id, method)
        require(bundle["n_features"] == len(labels), "Vocabulario del modelo incorrecto")
        if method == "mask_area":
            require(np.all((x >= 0) & (x <= 1 + 1e-6)), "Área agregada fuera de rango")
        classification = checked_json(path / "reports" / (method + "_classification.json"), run_id)
        require(
            classification["feature_sha256"] == marker["feature_sha256"],
            "Métricas de características antiguas",
        )
        test = (meta.split == "test").to_numpy()
        computed = metrics(
            meta.loc[test, "category"], predict_operational(bundle["estimator"], x[test])
        )
        # Se comprueban las dos cifras publicadas; la integridad byte a byte es de verify_delivery.
        require(
            np.isclose(computed["f1_macro"], classification["test"]["f1_macro"])
            and np.isclose(computed["accuracy"], classification["test"]["accuracy"]),
            "Métrica no reproducible desde el modelo guardado",
        )
        ranking = checked_json(path / "reports" / (method + "_retrieval.json"), run_id)
        require(
            ranking["feature_sha256"] == marker["feature_sha256"],
            "Recuperación de características antiguas",
        )
        require(len(ranking["queries"]) == int(test.sum()), "Faltan consultas de test")
        lookup = meta.set_index("video_id")
        gallery = (meta.split != "test").to_numpy()
        for i, query in enumerate(ranking["queries"]):
            candidates = query["recommendations"]
            require(query["video_id"] in lookup.index, "Consulta inexistente")
            require(
                len(candidates) == (10 if query["covered"] else 0), "Número de vecinos incorrecto"
            )
            require(len(set(candidates)) == len(candidates), "Vecinos duplicados")
            require(
                all(
                    lookup.loc[v, "split"] != "test" and lookup.loc[v, "group"] != query["group"]
                    for v in candidates
                ),
                "Fuga en candidatos",
            )
            expected = (
                float((lookup.loc[candidates, "category"] == query["category"]).sum() / 10)
                if candidates
                else 0.0
            )
            require(np.isclose(expected, query["precision_at_10"]), "Precision@10 incorrecta")
            if i < 3 and query["covered"]:
                source_index = np.flatnonzero((meta.video_id == query["video_id"]).to_numpy())[0]
                hits = neighbors(
                    x[source_index], x[gallery], meta.loc[gallery], exclude_group=query["group"]
                )
                require(hits.video_id.tolist() == candidates, "Vecinos no reproducibles")
            verified_queries += 1
        verified_models += 1
    sensitivity_verified = 0
    sensitivity_file = path / "reports/sensitivity_summary.json"
    if sensitivity_file.exists():
        import joblib

        sensitivity = json.loads(sensitivity_file.read_text(encoding="utf-8"))
        for key, entry in sensitivity["details"].items():
            method = next(
                m for m in sorted(METHODS, key=len, reverse=True) if key.endswith("_" + m)
            )
            file = path / "models/sensitivity" / (key + ".joblib")
            require(digest_file(file) == entry["model_sha256"], "Modelo de sensibilidad modificado")
            smeta, sx, _, marker = load_features(run_id, method)
            require(
                marker["feature_sha256"] == entry["feature_sha256"],
                "Sensibilidad con características distintas",
            )
            stest = (smeta.split == "test").to_numpy()
            actual = metrics(
                smeta.loc[stest, "category"], predict_operational(joblib.load(file), sx[stest])
            )
            require(
                np.isclose(actual["f1_macro"], entry["classification_test"]["f1_macro"]),
                "Sensibilidad no reproducible",
            )
            sensitivity_verified += 1
    notebook = path / "reports/documentos/Practica_Deep_Learning.ipynb"
    notebook_executed = False
    code_cells = 0
    error_cells = 0
    if notebook.exists():
        nb = json.loads(notebook.read_text(encoding="utf-8"))
        codes = [cell for cell in nb["cells"] if cell["cell_type"] == "code"]
        code_cells = len(codes)
        error_cells = sum(
            output.get("output_type") == "error"
            for cell in codes
            for output in cell.get("outputs", [])
        )
        notebook_executed = bool(
            codes
            and all(cell.get("execution_count") is not None for cell in codes)
            and not error_cells
        )
    qualitative_file = path / "qualitative/summary.json"
    qualitative = (
        checked_json(qualitative_file, run_id)
        if qualitative_file.exists()
        else {"status": "pending"}
    )
    report_exists = (path / "reports/documentos/informe.html").is_file() and (
        path / "reports/documentos/Memoria_Deep_Learning.pdf"
    ).is_file()
    bonus = {}
    if (path / "transfer/video_results.json").exists():
        from .validation import validate_bonus

        bonus = validate_bonus(path, meta, portable)
    timing_file = path / "reports/demonstration_timing.json"
    if timing_file.exists():
        timing = json.loads(timing_file.read_text(encoding="utf-8"))
        require(
            timing["notebook_sha256"] == digest_file(notebook),
            "Los tiempos no corresponden al cuaderno final",
        )
    ready = bool(
        config["mode"] == "full"
        and notebook_executed
        and qualitative["status"] == "complete"
        and report_exists
    )
    result = dict(
        run_id=run_id,
        validated_at=datetime.now(ZoneInfo("Europe/Madrid")).isoformat(),
        technical_validation="passed",
        delivery_ready=ready,
        videos=len(meta),
        counts=meta.category.value_counts().to_dict(),
        source_files_checked=sources_checked,
        images_checked=images_checked,
        frame_counts=all_frames,
        instances=instances,
        prediction_contracts_verified=prediction_contracts_verified,
        models_verified=verified_models,
        sensitivity_models_verified=sensitivity_verified,
        retrieval_queries_verified=verified_queries,
        notebook_executed=notebook_executed,
        notebook_code_cells=code_cells,
        notebook_errors=error_cells,
        qualitative_status=qualitative["status"],
        portable_package=portable,
        transfer_bonus=bonus,
        historical_test_already_inspected=True,
        selected_classifier=selection["classifier"],
        selected_recommender=selection["recommender"],
    )
    from .source_provenance import verify_source

    result["source_provenance"] = {"vision": verify_source("vision.py", config["extractor_sha256"])}
    if (path / "transfer/results.json").exists():
        historical_transfer = json.loads((path / "transfer/results.json").read_text(encoding="utf-8"))
        result["source_provenance"]["transfer"] = verify_source("transfer.py", historical_transfer["extractor_sha256"])
    result["human_evaluation"] = "pending"
    result["external_test"] = "pending"
    if (path / "reports/external_test_v1/summary.json").is_file():
        from .external_test import validate_external_test

        result["external_test"] = {
            **validate_external_test(run_id),
            "record": "external_test_v1/protocol.json",
            "initial_proposal": "external_evaluation_protocol.json",
            "deviations": "external_test_v1_desviaciones.json",
        }
    result["scientific_independence"] = "historical_test_already_inspected"
    from .validation import validate_post_audit

    result["post_audit"] = validate_post_audit(path, run_id)
    from .pedagogy import validate_artifacts

    result["pedagogical_diagnostics"] = validate_artifacts(path)
    if config["mode"] == "full" and (path / "transfer/results.json").exists():
        require(
            result["pedagogical_diagnostics"]["status"] == "passed",
            "Faltan las evidencias de arquitectura y activaciones",
        )
    if (path / "reports/event_separation_v1/summary.json").is_file():
        from .event_study import validate_event_study

        event = validate_event_study(run_id)
        result["event_separation"] = {
            key: event[key] for key in ["status", "components", "relations",
                "known_relations_crossing_splits", "classifier", "recommender",
                "test_overlap", "test_added", "test_removed"]
        }
    if (path / "reports/grouped_cv_v1/test.json").is_file():
        from .grouped_cv import validate_grouped_cv

        result["grouped_cv"] = validate_grouped_cv(run_id)["selection"]
    if (path / "reports/domain_warning_v1/summary.json").is_file():
        from .domain_study import validate_domain_study

        result["domain_warning"] = validate_domain_study(run_id)
    if (path / "reports/nested_selection_v1/summary.json").is_file():
        from .nested_evaluation import validate_nested_evaluation

        nested = validate_nested_evaluation(run_id)
        result["nested_evaluation"] = {key: nested[key] for key in [
            "status", "videos", "components", "outer_folds", "inner_fits", "test_used", "final_model_changed"
        ]}
    if (path / "reports/transfer_confirmation_v1/summary.json").is_file():
        from .transfer_confirmation import validate_confirmation

        result["transfer_confirmation"] = validate_confirmation(run_id)
    if save_report:
        write_json(path / "reports/validation.json", result)
    return result


# ---------------------------------------------------------------- Bonus de la cabeza nueva

# La validación del bonus repite las comprobaciones de transfer.py sin reentrenar.
def validate_bonus(path, meta, portable=False):
    """Recalcula métricas del bonus y comprueba fuentes, pesos y límites declarados.

    En modo portable utiliza las evidencias incluidas; no atribuye valoraciones
    humanas ni resultados externos y falla ante artefactos incompatibles.
    """
    import torch
    import joblib
    from .transfer import LABELS

    folder = path / "transfer"
    result = json.loads((folder / "results.json").read_text(encoding="utf-8"))
    from .source_provenance import verify_source

    verify_source("transfer.py", result["extractor_sha256"])
    if not result["head_sha256"] == digest_file(folder / "head.pt"):
        raise ValueError("Cabeza modificada")
    if not result["protocol_sha256"] == digest_file(folder / "protocol.json"):
        raise ValueError("Protocolo cambiado")
    if not result["dataset_sha256"] == digest_file(folder / "dataset.json"):
        raise ValueError("Dataset cambiado")
    if not (
        result["encoder_sha256_before"] == result["encoder_sha256_after"]
        and result["frozen_encoder_verified"]
    ):
        raise ValueError("Validación del bonus no superada")
    if not result["head_initial_sha256"] != result["head_final_sha256"]:
        raise ValueError("Validación del bonus no superada")
    if not result["test_used_for_selection"] is False:
        raise ValueError("Validación del bonus no superada")
    rows = pd.DataFrame(json.loads((folder / "dataset.json").read_text())["rows"])
    if not (
        len(rows) == 256
        and rows.image_id.is_unique
        and (rows.groupby("source_sha256").split.nunique().max() == 1)
    ):
        raise ValueError("Validación del bonus no superada")
    if not portable:
        for row in rows.itertuples():
            if not digest_file(ROOT / row.crop_path) == row.crop_sha256:
                raise ValueError("Validación del bonus no superada")
    head = torch.nn.Linear(960, 4)
    head.load_state_dict(torch.load(folder / "head.pt", map_location="cpu", weights_only=True))
    head.eval()
    with np.load(folder / "crop_features.npz", allow_pickle=False) as saved:
        x, y, splits = (saved["X"], saved["y"], saved["split"])
        if not (
            np.array_equal(saved["image_ids"], rows.image_id.to_numpy())
            and np.array_equal(splits, rows.split.to_numpy())
        ):
            raise ValueError("Validación del bonus no superada")
    if not (np.isfinite(x).all() and x.shape == (256, 960)):
        raise ValueError("Validación del bonus no superada")
    with torch.inference_mode():
        predicted = head(torch.tensor(x)).argmax(1).numpy()
    for split in ["train", "validation", "test"]:
        mask = splits == split
        expected = result["metrics"][split]
        if not np.isclose(accuracy_score(y[mask], predicted[mask]), expected["accuracy"]):
            raise ValueError("Validación del bonus no superada")
        if not np.isclose(
            f1_score(y[mask], predicted[mask], average="macro"), expected["f1_macro"]
        ):
            raise ValueError("Validación del bonus no superada")
        if (
            not confusion_matrix(y[mask], predicted[mask], labels=list(range(4))).tolist()
            == expected["confusion_matrix"]
        ):
            raise ValueError("Validación del bonus no superada")
    curve = pd.read_csv(folder / "learning_curve.csv")
    if not int(curve.loc[curve.validation_loss.idxmin(), "epoch"]) == result["selected_epoch"]:
        raise ValueError("Validación del bonus no superada")
    selection = json.loads((folder / "video_selection.json").read_text())
    videos = json.loads((folder / "video_results.json").read_text())
    if not selection["features_sha256"] == digest_file(folder / "video_features.npz"):
        raise ValueError("Validación del bonus no superada")
    if not (
        selection["head_sha256"] == result["head_sha256"]
        and (not selection["historical_winner_replaced"])
    ):
        raise ValueError("Validación del bonus no superada")
    if not videos["selection_sha256"] == digest_file(folder / "video_selection.json"):
        raise ValueError("Validación del bonus no superada")
    if not videos["classifier_sha256"] == digest_file(folder / "video_classifier.joblib"):
        raise ValueError("Validación del bonus no superada")
    with np.load(folder / "video_features.npz", allow_pickle=False) as saved:
        vx = saved["X"]
        if not np.array_equal(saved["video_ids"], meta.video_id.to_numpy()):
            raise ValueError("Validación del bonus no superada")
        if not saved["labels"].tolist() == LABELS:
            raise ValueError("Validación del bonus no superada")
    if not (
        vx.shape == (len(meta), 4)
        and np.isfinite(vx).all()
        and (vx >= 0).all()
        and np.allclose(vx.sum(1), 1, atol=1e-05)
    ):
        raise ValueError("Validación del bonus no superada")
    if not portable:
        for i, row in enumerate(meta.itertuples()):
            marker = json.loads(
                (path / "predictions/mobilenet" / row.video_id / "complete.json").read_text()
            )
            with np.load(
                folder / "video_predictions" / (row.video_id + ".npz"), allow_pickle=False
            ) as saved:
                p = saved["probabilities"]
                if not str(saved["head_sha256"]) == result["head_sha256"]:
                    raise ValueError("Validación del bonus no superada")
            if not (p.shape == (marker["n_frames"], 4) and np.isfinite(p).all() and (p >= 0).all()):
                raise ValueError("Validación del bonus no superada")
            if not (
                np.allclose(p.sum(1), 1, atol=1e-05) and np.allclose(p.mean(0), vx[i], atol=1e-07)
            ):
                raise ValueError("Validación del bonus no superada")
    model = joblib.load(folder / "video_classifier.joblib")
    for split in ["train", "validation", "test"]:
        mask = (meta.split == split).to_numpy()
        vp = model.predict(vx[mask])
        truth = meta.loc[mask, "category"]
        if not np.isclose(
            f1_score(truth, vp, average="macro"), videos["classification"][split]["f1_macro"]
        ):
            raise ValueError("Validación del bonus no superada")
    diagnostics = pd.read_csv(folder / "video_test_predictions.csv")
    if not (
        diagnostics.predicted.tolist() == vp.tolist()
        and diagnostics.video_id.tolist() == meta.loc[meta.split == "test", "video_id"].tolist()
    ):
        raise ValueError("Validación del bonus no superada")
    diagnosis = json.loads((folder / "video_errors.json").read_text())
    if not diagnosis["n_errors"] == int((diagnostics.category != diagnostics.predicted).sum()):
        raise ValueError("Validación del bonus no superada")
    if (
        not diagnosis["confusion_matrix"]
        == confusion_matrix(
            diagnostics.category, diagnostics.predicted, labels=diagnosis["labels"]
        ).tolist()
    ):
        raise ValueError("Validación del bonus no superada")
    test = np.flatnonzero((meta.split == "test").to_numpy())
    if not len(videos["queries"]) == len(test):
        raise ValueError("Validación del bonus no superada")
    for i, query in zip(test, videos["queries"]):
        if not query["video_id"] == meta.iloc[i].video_id:
            raise ValueError("Validación del bonus no superada")
        eligible = np.flatnonzero(
            (meta.split != "test").to_numpy() & (meta.group.to_numpy() != meta.iloc[i].group)
        )
        similarities = cosine_similarity(vx[i : i + 1], vx[eligible])[0]
        indices = sorted(
            range(len(eligible)),
            key=lambda k: (-float(similarities[k]), meta.iloc[eligible[k]].video_id),
        )[:10]
        ids = eligible[indices]
        if not meta.iloc[ids].video_id.tolist() == query["recommendations"]:
            raise ValueError("Validación del bonus no superada")
        if not np.isclose(
            np.mean(meta.iloc[ids].category.to_numpy() == meta.iloc[i].category),
            query["precision_at_10"],
        ):
            raise ValueError("Validación del bonus no superada")
    if not np.isclose(
        np.mean([q["precision_at_10"] for q in videos["queries"]]), videos["test_p10"]
    ):
        raise ValueError("Validación del bonus no superada")
    human = json.loads((path / "human_review/protocol.json").read_text())
    if not (human["status"] == "pending_human_input" and human["human_judgments"] == 0):
        raise ValueError("Validación del bonus no superada")
    if not human["csv_sha256"] == digest_file(path / "human_review/valoraciones_pendientes.csv"):
        raise ValueError("Validación del bonus no superada")
    pending = pd.read_csv(path / "human_review/valoraciones_pendientes.csv")
    if not (pending.score.isna().all() and pending.evaluator.isna().all()):
        raise ValueError("Validación del bonus no superada")
    return dict(
        status="passed",
        crops=256,
        video_vectors=len(meta),
        retrieval_queries=len(test),
        frozen_encoder_verified=True,
        human_status=human["status"],
        human_judgments=0,
    )


# ---------------------------------------------------------------- Análisis complementarios

def validate_post_audit(path, run_id):
    """Reproduce rankings posteriores y comprueba sensibilidad y procedencia de caché."""
    folder = path / "reports/post_audit"
    if not folder.exists():
        return {"status": "not_available"}
    manifest = json.loads((folder / "analysis_manifest.json").read_text())
    for name, expected in manifest["files"].items():
        if digest_file(folder / name) != expected:
            raise ValueError("Análisis posterior modificado: " + name)
    all_queries = json.loads((folder / "retrieval_queries.json").read_text())["queries"]
    links = json.loads((path / "reports/near_duplicates_visual_review.json").read_text())[
        "confirmed_group_links"
    ]
    semantic = json.loads((folder / "semantic_review.json").read_text())
    links += semantic["operational_conservative_group_links"]
    records = []
    for method in METHODS:
        meta, x, _, _ = load_features(run_id, method)
        meta = related_catalogue(meta, links)
        norms = np.linalg.norm(x, axis=1)
        lookup = {video: i for i, video in enumerate(meta.video_id)}
        for query in [q for q in all_queries if q["method"] == method]:
            i = lookup[query["video_id"]]
            row = meta.iloc[i]
            splits = ["train"] if query["split"] == "validation" else ["train", "validation"]
            eligible = np.flatnonzero(
                meta.split.isin(splits).to_numpy()
                & meta.group.ne(row.group).to_numpy()
                & (norms > 0)
            )
            if norms[i] == 0:
                expected = []
            else:
                scores = (x[eligible] / norms[eligible, None]) @ (x[i] / norms[i])
                order = np.argsort(-scores, kind="stable")
                if query["diversify"]:
                    seen, positions = set(), []
                    for j in order:
                        group = meta.iloc[eligible[j]].group
                        if group not in seen:
                            seen.add(group)
                            positions.append(j)
                        if len(positions) == 10:
                            break
                    order = positions
                expected = meta.iloc[eligible[np.asarray(order[:10])]].video_id.tolist()
            # El redondeo puede permutar posiciones casi empatadas; si el producto directo difiere,
            # se comprueba el orden admitido con la implementación exacta del coseno de sklearn.
            if expected != query["recommendations"]:
                from .core import neighbors

                hits = neighbors(
                    x[i],
                    x[eligible],
                    meta.iloc[eligible],
                    max_per_group=1 if query["diversify"] else None,
                )
                if hits.video_id.tolist() != query["recommendations"]:
                    raise ValueError("Ranking posterior no reproducible")
            hits = meta.set_index("video_id").loc[query["recommendations"]]
            p10 = float(hits.category.eq(row.category).mean()) if len(hits) else 0.0
            if not np.isclose(p10, query["p10"]):
                raise ValueError("P@10 posterior no reproducible")
            if query["diversify"] and not hits.group.is_unique:
                raise ValueError("La variante diversificada repite grupos")
            records.append(query)
    computed = pd.DataFrame(records)
    summary = pd.read_csv(folder / "retrieval_variants.csv")
    for row in summary.itertuples():
        part = computed.loc[
            (computed.method == row.method)
            & (computed.split == row.split)
            & (computed.diversify == row.diversify)
        ]
        if not np.isclose(part.p10.mean(), row.p10) or not np.isclose(
            part.covered.mean(), row.coverage
        ):
            raise ValueError("Resumen de diversidad no reproducible")
    cache = json.loads((folder / "frame_cache_full_audit.json").read_text())
    if cache["status"] != "passed" or cache["videos"] != len(meta):
        raise ValueError("Auditoría completa de caché no superada")
    from .source_provenance import verify_source

    verify_source("vision.py", cache["extractor_sha256"])
    if cache["source_manifest_sha256"] != digest_file(path / "manifest.csv"):
        raise ValueError("La auditoría de caché corresponde a otro catálogo")
    return dict(
        status="passed",
        rankings_verified=len(records),
        frame_cache_equivalence_videos=cache["videos"],
        semantic_candidates_are_not_proven_duplicates=True,
        human_evaluation="pending",
        external_test="pending",
    )
