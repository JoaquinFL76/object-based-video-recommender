"""Comparación retrospectiva con fuentes relacionadas en una sola partición.

Rehace la partición 60/20/20 uniendo antes las fuentes relacionadas que encontraron las
auditorías, repite la selección con validación y compara el test con el histórico.
"""

import json
from datetime import datetime, timezone
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import Normalizer
from .core import split_groups
from .experiments import METHODS, load_features
from .inference import related_catalogue
from .modeling import metrics, predict_operational, retrieval, group_bootstrap
from .settings import ROOT, load_run, write_json
# Huella de este código que tolera comentarios nuevos (ver source_provenance.py).
from .source_provenance import source_digest as digest_file

# Misma semilla y rejilla de C que el entrenamiento histórico.
STUDY_FOLDER = "reports/event_separation_v1"
SEED = 42
C_GRID = (0.1, 1.0, 10.0)


def reviewed_links(path):
    """Combina relaciones confirmadas y conservadoras; no incluye candidatos sin resolver."""
    # Relaciones de dos revisiones: casi duplicados visuales y posibles eventos compartidos.
    visual = json.loads((path / "reports/near_duplicates_visual_review.json").read_text())
    semantic = json.loads((path / "reports/post_audit/semantic_review.json").read_text())
    rows = [
        {"groups": pair, "basis": "coincidencia visual confirmada"}
        for pair in visual["confirmed_group_links"]
    ]
    rows.append({
        "groups": visual["conservative_event_pair"],
        "basis": "evento similar; unión conservadora ya revisada",
    })
    rows.extend(
        {"groups": pair, "basis": "posible fuente o evento compartido; unión conservadora"}
        for pair in semantic["operational_conservative_group_links"]
    )
    return rows


def event_partition(metadata, links, seed=SEED):
    """Une componentes transitivas antes de dividir; conserva orden e identidad de los clips."""
    meta = metadata.copy()
    originals = set(meta.original_group)
    for pair in links:
        # Cada relación debe unir dos grupos existentes de la misma categoría.
        if len(pair) != 2 or not set(pair).issubset(originals):
            raise ValueError("Relación desconocida o incompleta")
        if meta.loc[meta.original_group.isin(pair), "category"].nunique() != 1:
            raise ValueError("Una relación cruza categorías incompatibles")
    meta["historical_split"] = meta.split
    meta["historical_group"] = meta.group
    # Primero se unen las fuentes relacionadas y después se reparte por grupos completos.
    meta = related_catalogue(meta, links)
    meta = split_groups(meta, seed=seed)
    check_partition(meta, links)
    return meta


def check_partition(meta, links):
    """Exige separación por componente y por fuente, sin afirmar ausencia de relaciones desconocidas."""
    for key in ["group", "original_group", "historical_group"]:
        if meta.groupby(key).split.nunique().max() != 1:
            raise ValueError("Se ha dividido una fuente relacionada: " + key)
    for pair in links:
        if meta.loc[meta.original_group.isin(pair), "split"].nunique() != 1:
            raise ValueError("Una relación conocida cruza particiones")
    if not meta.video_id.is_unique or not meta.sha256.is_unique:
        raise ValueError("Identidades repetidas")
    if any(part.category.nunique() != 3 for _, part in meta.groupby("split")):
        raise ValueError("Falta alguna categoría en una partición")


def _source_files(path):
    """Archivos cuyas huellas fija el acta del estudio."""
    return [
        path / "manifest.csv", path / "selection.json",
        path / "reports/near_duplicates_visual_review.json",
        path / "reports/post_audit/semantic_review.json",
        Path(__file__), ROOT / "video_recommender/core.py",
        ROOT / "video_recommender/modeling.py", ROOT / "video_recommender/inference.py",
        *[path / "features" / (method + ".npz") for method in METHODS],
    ]


def run_event_study(run_id="full-v2"):
    """Fija protocolo y particiones, selecciona con validación y después calcula el test."""
    path, _ = load_run(run_id)
    folder = path / STUDY_FOLDER
    folder.mkdir(parents=True, exist_ok=True)
    original = pd.read_csv(path / "manifest.csv")
    reviewed = reviewed_links(path)
    links = [row["groups"] for row in reviewed]
    meta = event_partition(original, links)
    protocol = dict(
        schema="event-separation-v1", run_id=run_id, seed=SEED, C_grid=list(C_GRID),
        method_order=list(METHODS), relations=reviewed,
        created_at=datetime.now(timezone.utc).isoformat(),
        retrospective=True, external_test=False, human_evaluation="pending",
        interpretation="Nueva partición de datos ya observados, no prueba ciega ni estimación emparejada con el test histórico",
        selection_rule="Clasificación: F1 macro; recuperación: cobertura y P@10 de validación; menor C y orden fijo resuelven empates",
        sources={str(file.relative_to(ROOT)).replace("\\", "/"): digest_file(file)
                 for file in _source_files(path)},
    )
    # Se publica la decisión de diseño antes de realizar cualquier ajuste.
    write_json(folder / "protocol.json", protocol)
    meta.to_csv(folder / "manifest.csv", index=False)
    # crosstab cuenta cuántos vídeos pasan de cada partición histórica a cada partición nueva.
    pd.crosstab(meta.historical_split, meta.split).to_csv(folder / "partition_transitions.csv")
    counts = meta.groupby(["category", "split"]).agg(
        videos=("video_id", "size"), components=("group", "nunique"),
        original_groups=("original_group", "nunique"),
    ).reset_index()
    counts.to_csv(folder / "partition_counts.csv", index=False)
    models, reports, rankings, vectors = {}, {}, {}, {}
    (folder / "models").mkdir(exist_ok=True)
    for method in METHODS:
        feature_meta, x, _, marker = load_features(run_id, method)
        if not np.array_equal(feature_meta.video_id, meta.video_id):
            raise ValueError("Orden de características incompatible")
        train = meta.split.eq("train").to_numpy()
        val = meta.split.eq("validation").to_numpy()
        grid = []
        for c in C_GRID:
            model = make_pipeline(
                Normalizer(), LogisticRegression(C=c, max_iter=3000, random_state=SEED)
            ).fit(x[train], meta.loc[train, "category"])
            score = metrics(meta.loc[val, "category"], predict_operational(model, x[val]))
            grid.append({"C": c, "validation": score, "estimator": model})
        # Mejor C por F1 macro en validación; ante empate, el menor.
        best = max(grid, key=lambda row: (row["validation"]["f1_macro"], -row["C"]))
        models[method] = best["estimator"]
        vectors[method] = x
        reports[method] = dict(
            method=method, selected_C=best["C"], validation=best["validation"],
            train=metrics(meta.loc[train, "category"], predict_operational(models[method], x[train])),
            feature_sha256=marker["feature_sha256"],
            grid=[{key: value for key, value in row.items() if key != "estimator"} for row in grid],
        )
        rankings[method] = retrieval(meta, x, "validation", ["train"])
        joblib.dump(models[method], folder / "models" / (method + ".joblib"))
    classifier = max(METHODS, key=lambda m: (reports[m]["validation"]["f1_macro"], -METHODS.index(m)))
    recommender = max(METHODS, key=lambda m: (
        rankings[m]["coverage"], rankings[m]["precision_at_10"], -METHODS.index(m)
    ))
    selection = dict(classifier=classifier, recommender=recommender, selected_before_scoring_test=True)
    write_json(folder / "selection.json", selection)
    # El test se puntúa sólo después de guardar la selección.
    test = meta.split.eq("test").to_numpy()
    rows = []
    for method in METHODS:
        x = vectors[method]
        predicted = predict_operational(models[method], x[test])
        test_metrics = metrics(meta.loc[test, "category"], predicted)
        test_metrics["accuracy_ci95"] = group_bootstrap(
            meta.loc[test], predicted == meta.loc[test, "category"].to_numpy()
        )
        rank_test = retrieval(meta, x, "test", ["train", "validation"])
        rank_test["p10_ci95"] = group_bootstrap(
            meta.loc[test], [row["precision_at_10"] for row in rank_test["queries"]]
        )
        reports[method]["test"] = test_metrics
        reports[method]["validation_retrieval"] = rankings[method]
        reports[method]["test_retrieval"] = rank_test
        write_json(folder / (method + ".json"), reports[method])
        meta.loc[test, ["video_id", "category", "group"]].assign(predicted=predicted).to_csv(
            folder / (method + "_predictions.csv"), index=False
        )
        rows.append(dict(
            method=method, selected_C=reports[method]["selected_C"],
            validation_f1=reports[method]["validation"]["f1_macro"],
            validation_p10=rankings[method]["precision_at_10"],
            test_accuracy=test_metrics["accuracy"], test_f1=test_metrics["f1_macro"],
            test_p10=rank_test["precision_at_10"], coverage=rank_test["coverage"],
            random_p10=rank_test["random_expected_precision"],
        ))
    pd.DataFrame(rows).to_csv(folder / "comparison.csv", index=False)
    majority = meta.loc[meta.split.eq("train"), "category"].mode().iloc[0]
    historical = json.loads((path / "selection.json").read_text())
    old_class = json.loads((path / "reports" / (historical["classifier"] + "_classification.json")).read_text())
    old_rank = json.loads((path / "reports" / (historical["recommender"] + "_retrieval.json")).read_text())
    # Conjuntos de vídeos de test antiguo y nuevo: se informa de cuántos coinciden.
    old_test = set(original.loc[original.split.eq("test"), "video_id"])
    new_test = set(meta.loc[test, "video_id"])
    summary = dict(
        status="passed", retrospective=True, classifier=classifier, recommender=recommender,
        relations=len(links), known_relations_crossing_splits=0,
        clips=len(meta), historical_components=int(original.group.nunique()),
        components=int(meta.group.nunique()),
        partition_videos=meta.split.value_counts().to_dict(),
        partition_components=meta.groupby("split").group.nunique().to_dict(),
        historical_test_videos=len(old_test), test_overlap=len(old_test & new_test),
        test_added=len(new_test - old_test), test_removed=len(old_test - new_test),
        classification=reports[classifier]["test"],
        retrieval=reports[recommender]["test_retrieval"],
        majority_class=majority,
        majority_accuracy=float(meta.loc[test, "category"].eq(majority).mean()),
        historical=dict(
            classifier=historical["classifier"], recommender=historical["recommender"],
            accuracy=old_class["test"]["accuracy"], f1=old_class["test"]["f1_macro"],
            p10=old_rank["precision_at_10"],
        ),
    )
    write_json(folder / "summary.json", summary)
    write_json(folder / "artifacts.json", {
        str(file.relative_to(folder)).replace("\\", "/"): digest_file(file)
        for file in sorted(folder.rglob("*")) if file.is_file() and file.name != "artifacts.json"
    })
    return summary


def validate_event_study(run_id="full-v2"):
    """Comprueba separación, huellas, modelos y métricas sin escribir ni reentrenar."""
    path, _ = load_run(run_id)
    folder = path / STUDY_FOLDER
    protocol = json.loads((folder / "protocol.json").read_text())
    for name, expected in protocol["sources"].items():
        if digest_file(ROOT / name) != expected:
            raise ValueError("Fuente del estudio de eventos modificada: " + name)
    for name, expected in json.loads((folder / "artifacts.json").read_text()).items():
        if digest_file(folder / name) != expected:
            raise ValueError("Artefacto del estudio de eventos modificado: " + name)
    links = [row["groups"] for row in protocol["relations"]]
    original = pd.read_csv(path / "manifest.csv")
    meta = pd.read_csv(folder / "manifest.csv")
    # La partición se recalcula con la semilla del acta y debe coincidir con la guardada.
    expected = event_partition(original, links, seed=protocol["seed"])
    if not expected[["video_id", "group", "split"]].equals(meta[["video_id", "group", "split"]]):
        raise ValueError("La partición no reproduce el protocolo")
    check_partition(meta, links)
    test = meta.split.eq("test").to_numpy()
    val = meta.split.eq("validation").to_numpy()
    for method in METHODS:
        _, x, _, _ = load_features(run_id, method)
        model = joblib.load(folder / "models" / (method + ".joblib"))
        report = json.loads((folder / (method + ".json")).read_text())
        for split, mask in [("validation", val), ("test", test)]:
            actual = metrics(meta.loc[mask, "category"], predict_operational(model, x[mask]))
            if not np.allclose(
                [actual["accuracy"], actual["f1_macro"]],
                [report[split]["accuracy"], report[split]["f1_macro"]], atol=1e-12,
            ):
                raise ValueError("Métrica de eventos no reproducible")
        rank = retrieval(meta, x, "test", ["train", "validation"])
        if not np.isclose(rank["precision_at_10"], report["test_retrieval"]["precision_at_10"]):
            raise ValueError("Recuperación de eventos no reproducible")
    return json.loads((folder / "summary.json").read_text())
