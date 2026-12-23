"""Validación anidada del proceso de selección y diversidad, sólo en desarrollo.

Nivel externo: cinco pliegues reservados que el selector nunca ve. Nivel interno: dentro
de cada entrenamiento externo se repite la misma selección que en grouped_cv.py.
Así se estima cuánto rinde el procedimiento completo de selección, no un modelo concreto.
"""

import json
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import log_loss
from sklearn.model_selection import StratifiedGroupKFold
from .core import neighbors
from .experiments import METHODS, load_features
from .grouped_cv import C_GRID, N_SPLITS, SEEDS, choose, development, recipe, summarize
from .modeling import group_bootstrap, metrics, predict_operational, retrieval
from .settings import ROOT, write_json
# Huella de este código que tolera comentarios nuevos (ver source_provenance.py).
from .source_provenance import source_digest as digest_file

# Cinco pliegues externos; el nivel interno usa los mismos pliegues y semillas que el modelo final.
FOLDER = "reports/nested_selection_v1"
OUTER_SPLITS = 5
INNER_SPLITS = N_SPLITS
OUTER_SEED = 42
INNER_SEEDS = SEEDS


def fold_plan(meta, outer_splits=OUTER_SPLITS, inner_splits=INNER_SPLITS):
    """Separa componentes en ambos niveles y nunca entrega el pliegue externo al selector."""
    if not meta.video_id.is_unique or meta.groupby("group").category.nunique().max() != 1:
        raise ValueError("Identidades o componentes incompatibles")
    outer = StratifiedGroupKFold(outer_splits, shuffle=True, random_state=OUTER_SEED)
    plans = []
    for fold, (train, held) in enumerate(outer.split(meta, meta.category, meta.group)):
        part = meta.iloc[train]
        assignments = {}
        for seed in INNER_SEEDS:
            inner = StratifiedGroupKFold(inner_splits, shuffle=True, random_state=seed)
            # np.full crea una columna con −1 (sin pliegue interno) que se rellena con el número asignado.
            assignment = np.full(len(meta), -1, dtype=int)
            for number, (fit, valid) in enumerate(inner.split(part, part.category, part.group)):
                if set(part.group.iloc[fit]) & set(part.group.iloc[valid]):
                    raise ValueError("Componente dividida en el nivel interno")
                assignment[train[valid]] = number
            assignments[seed] = assignment
        # Intersección de conjuntos: ninguna fuente puede estar a la vez en ajuste y evaluación.
        if set(meta.group.iloc[train]) & set(meta.group.iloc[held]):
            raise ValueError("Componente dividida en el nivel externo")
        plans.append(dict(fold=fold, train=train, held=held, inner=assignments))
    return plans


def select_inner(meta, vectors, plan):
    """Ajusta candidatos y calcula vecinos exclusivamente dentro del entrenamiento externo."""
    scores, ranks = [], []
    train = plan["train"]
    base = meta.iloc[train].reset_index(drop=True)
    for method in METHODS:
        # Sólo se usan los vídeos de entrenamiento externo; el pliegue reservado no llega aquí.
        x = vectors[method][train]
        for seed in INNER_SEEDS:
            for fold in range(INNER_SPLITS):
                held = plan["inner"][seed][train] == fold
                for c in C_GRID:
                    model = recipe(c).fit(x[~held], base.category[~held])
                    result = metrics(base.category[held], predict_operational(model, x[held]))
                    scores.append(dict(outer_fold=plan["fold"], method=method, C=c,
                                       seed=seed, fold=fold, f1=result["f1_macro"],
                                       log_loss=float(log_loss(base.category[held], model.predict_proba(x[held]),
                                                               labels=model.classes_))))
                rank = retrieval(base.assign(split=np.where(held, "query", "gallery")),
                                 x, "query", ["gallery"])
                ranks.append(dict(outer_fold=plan["fold"], method=method, seed=seed, fold=fold,
                                  p10=rank["precision_at_10"], coverage=rank["coverage"]))
    classification, recommendation = summarize(pd.DataFrame(scores), pd.DataFrame(ranks))
    return choose(classification, recommendation), scores, ranks


def rank_outer(meta, x, plan, diversify=False):
    """Evalúa top-10 base o una fuente por componente; nunca usa la categoría para ordenar."""
    rows, ranking = [], []
    gallery = meta.iloc[plan["train"]]
    for i in plan["held"]:
        query = meta.iloc[i]
        # Candidatos: vectores no nulos de otra fuente; con diversidad hacen falta diez fuentes distintas.
        usable = (np.linalg.norm(x[plan["train"]], axis=1) > 0) & gallery.group.ne(query.group).to_numpy()
        covered = bool(np.linalg.norm(x[i]) > 0 and usable.sum() >= 10)
        if diversify:
            covered = covered and gallery.loc[usable].group.nunique() >= 10
        hits = neighbors(x[i], x[plan["train"]], gallery,
                         exclude_id=query.video_id, exclude_group=query.group,
                         max_per_group=1 if diversify else None) if covered else None
        groups = int(hits.group.nunique()) if covered else 0
        rows.append(dict(outer_fold=plan["fold"], video_id=query.video_id,
                         category=query.category, group=query.group,
                         variant="diversified" if diversify else "base", covered=bool(covered),
                         p10=float(hits.category.eq(query.category).mean()) if covered else 0.0,
                         distinct_groups=groups,
                         mean_similarity=float(hits.similarity.mean()) if covered else 0.0))
        if covered:
            # itertuples recorre las filas como tuplas con nombre; enumerate(…, 1) empieza el rango en 1.
            for number, hit in enumerate(hits.itertuples(), 1):
                ranking.append(dict(outer_fold=plan["fold"], video_id=query.video_id,
                                    variant="diversified" if diversify else "base", rank=number,
                                    candidate_id=hit.video_id, candidate_group=hit.group,
                                    candidate_category=hit.category, similarity=hit.similarity))
    return rows, ranking


def summarize_outer(predictions, queries):
    """Agrupa una predicción externa por clip y pondera también por componente."""
    correct = predictions.category.eq(predictions.predicted).to_numpy()
    result = metrics(predictions.category, predictions.predicted)
    result["accuracy_ci95"] = group_bootstrap(predictions, correct)
    # Media por componente: cada fuente pesa lo mismo, tenga muchos o pocos clips.
    result["component_mean_accuracy"] = float(predictions.assign(correct=correct).groupby("group").correct.mean().mean())
    result["majority_accuracy"] = float(predictions.category.eq(predictions.majority).mean())
    result["log_loss"] = float(predictions.negative_log_likelihood.mean())
    retrieval_summary = {}
    for variant, part in queries.groupby("variant", sort=False):
        retrieval_summary[variant] = dict(
            p10=float(part.p10.mean()), p10_ci95=group_bootstrap(part, part.p10),
            coverage=float(part.covered.mean()), mean_distinct_groups=float(part.distinct_groups.mean()),
            component_mean_p10=float(part.groupby("group").p10.mean().mean()),
        )
    # pivot pone en columnas la P@10 base y la diversificada de cada consulta, para compararlas.
    paired = queries.pivot(index="video_id", columns="variant", values="p10")
    index = predictions.set_index("video_id").loc[paired.index]
    difference = paired.diversified - paired.base
    return dict(classification=result, retrieval=retrieval_summary,
                diversity_p10_difference=float(difference.mean()),
                diversity_difference_ci95=group_bootstrap(index, difference.to_numpy()))


def _sources(path):
    """Archivos cuyas huellas fija el acta: código, manifiesto, revisiones y vectores."""
    return [Path(__file__), ROOT / "video_recommender/grouped_cv.py",
            ROOT / "video_recommender/inference.py", ROOT / "video_recommender/event_study.py",
            ROOT / "video_recommender/core.py", ROOT / "video_recommender/modeling.py",
            path / "manifest.csv", path / "reports/near_duplicates_visual_review.json",
            path / "reports/post_audit/semantic_review.json",
            *[path / "features" / (method + ".npz") for method in METHODS]]


def run_nested_evaluation(run_id="full-v2"):
    """Congela el diseño antes de ajustar; conserva intactos modelos finales y test histórico."""
    path, original, dev = development(run_id)
    meta = original.loc[dev].reset_index(drop=True)
    folder = path / FOLDER
    (folder / "models").mkdir(parents=True, exist_ok=True)
    protocol = dict(
        # Fecha con zona horaria de Madrid (ZoneInfo) en formato ISO 8601.
        run_id=run_id, created_at=datetime.now(ZoneInfo("Europe/Madrid")).isoformat(),
        outer_splits=OUTER_SPLITS, inner_splits=INNER_SPLITS, outer_seed=OUTER_SEED,
        inner_seeds=list(INNER_SEEDS), matches_final_inner_protocol=True, C_grid=list(C_GRID), method_order=list(METHODS),
        development_videos=len(meta), components=int(meta.group.nunique()),
        test_used=False, final_model_changed=False, human_evaluation="pending", external_test="pending",
        prior_exploration="Piloto de implementación con tres pliegues internos; la receta principal reproduce los cinco pliegues y tres repeticiones ya fijados para el modelo final",
        claims="Evaluación anidada retrospectiva de decisiones internas; no prueba externa ciega ni nueva selección del modelo final",
        interval="Bootstrap exploratorio por componentes sobre predicciones externas fijas; no incorpora la variación de reentrenar ni pliegues independientes",
        diversity_rule="Máximo un clip por componente conocido; comparación pareada por consulta externa, sin optimizar el límite",
        sources={str(file.relative_to(ROOT)).replace("\\", "/"): digest_file(file) for file in _sources(path)},
    )
    write_json(folder / "protocol.json", protocol)
    meta.to_csv(folder / "development.csv", index=False)
    vectors = {method: load_features(run_id, method)[1][dev] for method in METHODS}
    plans = fold_plan(meta)
    assignments = meta[["video_id", "category", "group"]].copy()
    assignments["outer_fold"] = -1
    for plan in plans:
        assignments.loc[plan["held"], "outer_fold"] = plan["fold"]
        for seed, inner in plan["inner"].items():
            assignments[f"inner_for_outer_{plan['fold']}_seed_{seed}"] = inner
    assignments.to_csv(folder / "folds.csv", index=False)
    scores, ranks, predictions, queries, neighbors_rows, selections = [], [], [], [], [], []
    for plan in plans:
        print(f"Selección interna del pliegue externo {plan['fold'] + 1}/{OUTER_SPLITS}", flush=True)
        selection, inner_scores, inner_ranks = select_inner(meta, vectors, plan)
        scores.extend(inner_scores)
        ranks.extend(inner_ranks)
        selections.append(dict(outer_fold=plan["fold"], **selection))
        # La selección y sus datos internos se guardan antes de puntuar el pliegue externo.
        write_json(folder / "selections.json", selections)
        x = vectors[selection["classifier"]]
        # Se ajusta la receta elegida con todo el entrenamiento externo y se puntúa el pliegue reservado.
        model = recipe(selection["C"]).fit(x[plan["train"]], meta.category.iloc[plan["train"]])
        joblib.dump(model, folder / "models" / f"outer_{plan['fold']}.joblib")
        predicted = predict_operational(model, x[plan["held"]])
        proba = model.predict_proba(x[plan["held"]])
        majority = meta.category.iloc[plan["train"]].mode().iloc[0]
        for position, i in enumerate(plan["held"]):
            query = meta.iloc[i]
            truth_index = list(model.classes_).index(query.category)
            predictions.append(dict(outer_fold=plan["fold"], video_id=query.video_id,
                                    category=query.category, group=query.group, predicted=predicted[position],
                                    majority=majority, method=selection["classifier"], C=selection["C"],
                                    # Pérdida logarítmica por vídeo; 1e-15 evita log(0).
                                    negative_log_likelihood=-float(np.log(max(proba[position, truth_index], 1e-15)))))
        for diversify in [False, True]:
            rows, neighbors_list = rank_outer(meta, vectors[selection["recommender"]], plan, diversify)
            queries.extend(rows)
            neighbors_rows.extend(neighbors_list)
    pd.DataFrame(scores).to_csv(folder / "inner_classification.csv", index=False)
    pd.DataFrame(ranks).to_csv(folder / "inner_retrieval.csv", index=False)
    predicted = pd.DataFrame(predictions)
    query_frame = pd.DataFrame(queries)
    predicted.to_csv(folder / "outer_predictions.csv", index=False)
    query_frame.to_csv(folder / "outer_queries.csv", index=False)
    pd.DataFrame(neighbors_rows).to_csv(folder / "outer_neighbors.csv", index=False)
    summary = dict(status="passed", run_id=run_id, videos=len(meta), components=int(meta.group.nunique()),
                   outer_folds=OUTER_SPLITS, inner_folds=INNER_SPLITS, inner_repeats=len(INNER_SEEDS), inner_fits=len(scores), test_used=False,
                   final_model_changed=False, **summarize_outer(predicted, query_frame))
    write_json(folder / "summary.json", summary)
    write_json(folder / "artifacts.json", {
        str(file.relative_to(folder)).replace("\\", "/"): digest_file(file)
        for file in sorted(folder.rglob("*")) if file.is_file() and file.name != "artifacts.json"
    })
    return validate_nested_evaluation(run_id)


def validate_nested_evaluation(run_id="full-v2"):
    """Reproduce decisiones, predicciones y vecinos desde modelos externos, sin reajustar."""
    path, original, dev = development(run_id)
    folder = path / FOLDER
    read = lambda name: json.loads((folder / name).read_text(encoding="utf-8"))
    for name, expected in read("artifacts.json").items():
        if digest_file(folder / name) != expected:
            raise ValueError("Artefacto de validación anidada modificado: " + name)
    for name, expected in read("protocol.json")["sources"].items():
        if digest_file(ROOT / name) != expected:
            raise ValueError("Fuente de validación anidada modificada: " + name)
    meta = original.loc[dev].reset_index(drop=True)
    folds = pd.read_csv(folder / "folds.csv")
    vectors = {method: load_features(run_id, method)[1][dev] for method in METHODS}
    scores, ranks = [pd.read_csv(folder / name) for name in ["inner_classification.csv", "inner_retrieval.csv"]]
    predicted = pd.read_csv(folder / "outer_predictions.csv")
    stored_queries = pd.read_csv(folder / "outer_queries.csv")
    stored_neighbors = pd.read_csv(folder / "outer_neighbors.csv")
    if set(predicted.video_id) != set(meta.video_id) or not predicted.video_id.is_unique:
        raise ValueError("Predicciones externas incompletas o repetidas")
    all_queries, all_neighbors = [], []
    # zip(strict=True) falla si el número de pliegues y de selecciones guardadas no coincide.
    for plan, selected in zip(fold_plan(meta), read("selections.json"), strict=True):
        if not (folds.outer_fold.iloc[plan["held"]] == plan["fold"]).all():
            raise ValueError("Pliegue externo no reproducible")
        for seed, inner in plan["inner"].items():
            if not np.array_equal(folds[f"inner_for_outer_{plan['fold']}_seed_{seed}"], inner):
                raise ValueError("Pliegue interno no reproducible")
        a, b = summarize(scores.loc[scores.outer_fold.eq(plan["fold"])], ranks.loc[ranks.outer_fold.eq(plan["fold"])])
        if {k: selected[k] for k in ["classifier", "C", "recommender"]} != choose(a, b):
            raise ValueError("Selección anidada no reproducible")
        model = joblib.load(folder / "models" / f"outer_{plan['fold']}.joblib")
        observed = predicted.set_index("video_id").loc[meta.video_id.iloc[plan["held"]]]
        if model[-1].C != selected["C"]:
            raise ValueError("El modelo externo no corresponde al C elegido")
        if (not np.array_equal(observed.category, meta.category.iloc[plan["held"]])
                or not np.array_equal(observed.group, meta.group.iloc[plan["held"]])):
            raise ValueError("Las etiquetas externas no corresponden al catálogo de desarrollo")
        x = vectors[selected["classifier"]]
        if not np.array_equal(predict_operational(model, x[plan["held"]]), observed.predicted):
            raise ValueError("Predicción externa no reproducible")
        probabilities = model.predict_proba(x[plan["held"]])
        expected_loss = [-np.log(max(probabilities[j, list(model.classes_).index(category)], 1e-15))
                         for j, category in enumerate(observed.category)]
        if not np.allclose(expected_loss, observed.negative_log_likelihood):
            raise ValueError("Pérdida externa no reproducible")
        for diversify in [False, True]:
            rows, hits = rank_outer(meta, vectors[selected["recommender"]], plan, diversify)
            all_queries.extend(rows)
            all_neighbors.extend(hits)
    # assert_frame_equal compara tablas completas y lanza un error ante cualquier diferencia.
    pd.testing.assert_frame_equal(pd.DataFrame(all_queries), stored_queries, check_dtype=False, atol=1e-12)
    pd.testing.assert_frame_equal(pd.DataFrame(all_neighbors), stored_neighbors, check_dtype=False, atol=1e-12)
    actual, stored = summarize_outer(predicted, stored_queries), read("summary.json")
    for key in ["accuracy", "f1_macro", "component_mean_accuracy", "log_loss", "majority_accuracy", "accuracy_ci95"]:
        if not np.allclose(actual["classification"][key], stored["classification"][key], rtol=0, atol=1e-12):
            raise ValueError("Resumen anidado no reproducible")
    for variant in ["base", "diversified"]:
        for key in ["p10", "coverage", "mean_distinct_groups", "component_mean_p10", "p10_ci95"]:
            if not np.allclose(actual["retrieval"][variant][key], stored["retrieval"][variant][key], rtol=0, atol=1e-12):
                raise ValueError("Diversidad anidada no reproducible")
    for key in ["diversity_p10_difference", "diversity_difference_ci95"]:
        if not np.allclose(actual[key], stored[key], rtol=0, atol=1e-12):
            raise ValueError("La diferencia pareada no se reproduce")
    return stored
