"""Selección con validación, evaluación por grupos y persistencia verificable."""

import time
import platform
import importlib.metadata
import numpy as np
import pandas as pd
import joblib
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import Normalizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, f1_score
from .settings import CATEGORIES, load_run, checked_json, digest_json, write_json
from .experiments import METHODS, load_features
from .core import neighbors


# Etiqueta de abstención para vídeos sin ningún objeto (vector de ceros).
ABSTAIN = "__no_objects__"


def predict_operational(model, x):
    """Predice categorías y marca abstención explícita en vectores nulos."""
    predicted = model.predict(x).astype(object)
    # norm(axis=1) es la longitud de cada fila; si vale 0 no hay información para decidir.
    predicted[np.linalg.norm(x, axis=1) == 0] = ABSTAIN
    return predicted


def metrics(truth, predicted):
    """Calcula métricas de las tres categorías contando abstenciones como errores."""
    truth = np.asarray(truth)
    predicted = np.asarray(predicted)
    return dict(
        accuracy=float(accuracy_score(truth, predicted)),
        f1_macro=float(
            f1_score(truth, predicted, labels=CATEGORIES, average="macro", zero_division=0)
        ),
        coverage=float((predicted != ABSTAIN).mean()),
        # classification_report da precisión, exhaustividad y F1 por clase como diccionario.
        report=classification_report(
            truth, predicted, labels=CATEGORIES, output_dict=True, zero_division=0
        ),
        confusion_matrix=confusion_matrix(truth, predicted, labels=CATEGORIES).tolist(),
        abstentions_by_true_class={
            category: int(((truth == category) & (predicted == ABSTAIN)).sum())
            for category in CATEGORIES
        },
    )


def retrieval(meta, x, query_split, gallery_splits, excluded_gallery_groups=None):
    """La relevancia automática se define sólo para evaluar, nunca para ordenar."""
    # Galería: vídeos entre los que se busca. Nunca contiene el grupo de la consulta.
    gallery = meta.split.isin(gallery_splits).to_numpy()
    if excluded_gallery_groups:
        gallery &= ~meta.original_group.isin(excluded_gallery_groups).to_numpy()
    rows = []
    usable = np.linalg.norm(x, axis=1) > 0
    by_id = meta.set_index("video_id")
    for i in np.flatnonzero((meta.split == query_split).to_numpy()):
        query = meta.iloc[i]
        valid_gallery = gallery & usable & (meta.group != query.group).to_numpy()
        available = meta.loc[valid_gallery]
        covered = bool(np.linalg.norm(x[i]) > 0 and len(available) >= 10)
        if covered:
            hits = neighbors(
                x[i],
                x[gallery],
                meta.loc[gallery],
                exclude_id=query.video_id,
                exclude_group=query.group,
            )
            # Relevante = misma categoría; P@10 es la fracción de los diez vecinos relevantes.
            relevant = (hits.category == query.category).to_numpy()
            p10 = float(relevant.mean())
            candidates, scores = hits.video_id.tolist(), hits.similarity.tolist()
        else:
            p10, candidates, scores = 0.0, [], []
        rows.append(
            dict(
                video_id=query.video_id,
                category=query.category,
                group=query.group,
                covered=covered,
                precision_at_10=p10,
                # P@10 esperada al azar: proporción de la categoría de la consulta en la galería.
                random_expected_precision=(
                    float((available.category == query.category).mean()) if len(available) else 0.0
                ),
                recommendations=candidates,
                similarities=scores,
                distinct_recommended_groups=(
                    int(by_id.loc[candidates].group.nunique()) if candidates else 0
                ),
            )
        )
    frame = pd.DataFrame(rows)
    return dict(
        query_split=query_split,
        gallery_splits=list(gallery_splits),
        precision_at_10=float(frame.precision_at_10.mean()),
        coverage=float(frame.covered.mean()),
        random_expected_precision=float(frame.random_expected_precision.mean()),
        per_category=frame.groupby("category").precision_at_10.mean().to_dict(),
        mean_distinct_groups=float(frame.distinct_recommended_groups.mean()),
        relevance="same_category_proxy",
        queries=rows,
    )


def group_bootstrap(meta, values, iterations=1000):
    """IC percentil exploratorio, remuestreando grupos dentro de cada clase."""
    data = meta[["category", "group"]].copy().reset_index(drop=True)
    data["value"] = np.asarray(values, dtype=float)
    buckets = {
        c: {g: rows.value.to_numpy() for g, rows in part.groupby("group")}
        for c, part in data.groupby("category")
    }
    rng = np.random.default_rng(42)
    estimates = []
    for _ in range(iterations):
        samples = []
        for groups in buckets.values():
            keys = list(groups)
            # Remuestreo con reposición de grupos completos dentro de cada categoría.
            samples.extend(groups[key] for key in rng.choice(keys, size=len(keys), replace=True))
        estimates.append(float(np.concatenate(samples).mean()))
    return [float(v) for v in np.quantile(estimates, [0.025, 0.975])]


def train_and_evaluate(run_id="full-v2"):
    """Selecciona C y método con validación y después informa del test histórico.

    Guarda modelos, selección, métricas e intervalos por grupos sin tratar
    el test previamente inspeccionado como una evaluación externa ciega.
    """
    path, config = load_run(run_id)
    (path / "models").mkdir(exist_ok=True)
    (path / "reports").mkdir(exist_ok=True)
    models, reports, validation_ranking, markers = {}, {}, {}, {}
    started = time.perf_counter()
    # Esta fase usa exclusivamente entrenamiento y validación para seleccionar.
    for method in METHODS:
        meta, x, labels, marker = load_features(run_id, method)
        train = (meta.split == "train").to_numpy()
        validation = (meta.split == "validation").to_numpy()
        grid = []
        # Rejilla de C: valores bajos regularizan más; se elige por F1 macro en validación.
        for c in [0.1, 1.0, 10.0]:
            # make_pipeline encadena Normalizer (cada vector con norma 1) y la regresión logística.
            model = make_pipeline(
                Normalizer(), LogisticRegression(C=c, max_iter=3000, random_state=42)
            )
            fit_start = time.perf_counter()
            # fit ajusta el modelo sólo con los vídeos de entrenamiento.
            model.fit(x[train], meta.loc[train, "category"])
            summary = metrics(
                meta.loc[validation, "category"], predict_operational(model, x[validation])
            )
            grid.append(
                dict(
                    C=c,
                    validation_accuracy=summary["accuracy"],
                    validation_f1_macro=summary["f1_macro"],
                    fit_seconds=time.perf_counter() - fit_start,
                    estimator=model,
                )
            )
        # Ante empate se prefiere el C más pequeño (modelo más simple).
        best = max(grid, key=lambda item: (item["validation_f1_macro"], -item["C"]))
        model = best["estimator"]
        ranking = retrieval(meta, x, "validation", ["train"])
        reports[method] = dict(
            run_id=run_id,
            method=method,
            selected_C=best["C"],
            labels=CATEGORIES,
            feature_sha256=marker["feature_sha256"],
            manifest_sha256=config["manifest_sha256"],
            train=metrics(meta.loc[train, "category"], predict_operational(model, x[train])),
            validation=metrics(
                meta.loc[validation, "category"], predict_operational(model, x[validation])
            ),
            evaluation_policy="Zero vectors abstain; abstentions count as errors; macro-F1 uses the three target labels.",
            grid=[{k: v for k, v in entry.items() if k != "estimator"} for entry in grid],
            zero_vectors=int((np.linalg.norm(x, axis=1) == 0).sum()),
        )
        bundle = dict(
            run_id=run_id,
            method=method,
            estimator=model,
            labels=labels,
            manifest_sha256=config["manifest_sha256"],
            feature_sha256=marker["feature_sha256"],
            vision_signature=digest_json(config["vision"]),
            n_features=x.shape[1],
        )
        target = path / "models" / (method + ".joblib")
        # joblib.dump guarda el modelo y sus huellas; se recarga para comprobar que predice igual.
        joblib.dump(bundle, target)
        restored = joblib.load(target)
        if not np.array_equal(
            model.predict(x[validation]), restored["estimator"].predict(x[validation])
        ):
            raise RuntimeError("La persistencia ha alterado las predicciones")
        models[method], validation_ranking[method], markers[method] = model, ranking, marker
        print(
            f'Validación {method}: F1={reports[method]["validation"]["f1_macro"]:.4f}, P@10={ranking["precision_at_10"]:.4f}',
            flush=True,
        )
    # Ganadores: clasificador por F1 en validación; recomendador por cobertura y después P@10.
    classifier = max(
        METHODS, key=lambda name: (reports[name]["validation"]["f1_macro"], -METHODS.index(name))
    )
    recommender = max(
        METHODS,
        key=lambda name: (
            validation_ranking[name]["coverage"],
            validation_ranking[name]["precision_at_10"],
            -METHODS.index(name),
        ),
    )
    selection = dict(
        run_id=run_id,
        classifier=classifier,
        recommender=recommender,
        criterion="Classifier: operational validation macro-F1 (abstentions count as errors). Recommender: validation coverage, then P@10. Fixed method order breaks ties.",
        selected_before_v2_test_evaluation=True,
        historical_test_already_inspected=True,
        manifest_sha256=config["manifest_sha256"],
    )
    write_json(path / "selection.json", selection)
    comparison = []
    # El test histórico se informa después de fijar los ganadores; no es una nueva prueba ciega.
    for method in METHODS:
        meta, x, labels, marker = load_features(run_id, method)
        test = (meta.split == "test").to_numpy()
        prediction = predict_operational(models[method], x[test])
        report = reports[method]
        report["test"] = metrics(meta.loc[test, "category"], prediction)
        report["test"]["accuracy_ci95_group_bootstrap"] = group_bootstrap(
            meta.loc[test], prediction == meta.loc[test, "category"].to_numpy()
        )
        ranking = retrieval(meta, x, "test", ["train", "validation"])
        ranking.update(run_id=run_id, method=method, feature_sha256=marker["feature_sha256"])
        ranking["precision_at_10_ci95_group_bootstrap"] = group_bootstrap(
            meta.loc[test], [q["precision_at_10"] for q in ranking["queries"]]
        )
        report["validation_retrieval"] = validation_ranking[method]
        write_json(path / "reports" / (method + "_classification.json"), report)
        write_json(path / "reports" / (method + "_retrieval.json"), ranking)
        details = meta.loc[test].copy()
        details["predicted"] = prediction
        details.to_csv(path / "reports" / (method + "_test_predictions.csv"), index=False)
        comparison.append(
            dict(
                method=method,
                dimensions=x.shape[1],
                selected_C=report["selected_C"],
                train_accuracy=report["train"]["accuracy"],
                validation_accuracy=report["validation"]["accuracy"],
                test_accuracy=report["test"]["accuracy"],
                validation_f1_macro=report["validation"]["f1_macro"],
                test_f1_macro=report["test"]["f1_macro"],
                classification_coverage=report["test"]["coverage"],
                validation_p10=validation_ranking[method]["precision_at_10"],
                test_p10=ranking["precision_at_10"],
                test_coverage=ranking["coverage"],
                mean_distinct_groups=ranking["mean_distinct_groups"],
                zero_vectors=report["zero_vectors"],
                selected_classifier=method == classifier,
                selected_recommender=method == recommender,
            )
        )
    pd.DataFrame(comparison).to_csv(path / "reports/comparison.csv", index=False)
    # Referencia mínima: predecir siempre la categoría más frecuente en entrenamiento.
    majority = meta.loc[meta.split == "train", "category"].mode().iloc[0]
    baseline = metrics(meta.loc[test, "category"], np.repeat(majority, test.sum()))
    write_json(
        path / "reports/baseline.json", dict(run_id=run_id, majority_class=majority, test=baseline)
    )
    # Versiones de las librerías usadas, para poder reproducir el entorno.
    versions = {
        name: importlib.metadata.version(name)
        for name in [
            "numpy",
            "pandas",
            "torch",
            "torchvision",
            "scikit-learn",
            "Pillow",
            "joblib",
            "matplotlib",
            "nbformat",
            "nbclient",
            "nbconvert",
            "ipykernel",
            "reportlab",
            "deep-learning-objects",
        ]
    }
    write_json(
        path / "reports/environment.json",
        dict(
            run_id=run_id,
            python=platform.python_version(),
            packages=versions,
            modeling_seconds=time.perf_counter() - started,
        ),
    )
    print("Selección fijada con validación:", selection, flush=True)


def selected_method(run_id, task):
    """Carga el ganador de clasificación o recuperación ligado al manifiesto."""
    path, config = load_run(run_id)
    selection = checked_json(path / "selection.json", run_id)
    if selection["manifest_sha256"] != config["manifest_sha256"]:
        raise ValueError("Selección de otro manifiesto")
    return selection["classifier" if task == "classify" else "recommender"]


def load_model(run_id="full-v2", method=None):
    """Carga un modelo guardado y exige compatibilidad con vectores y manifiesto."""
    method = method or selected_method(run_id, "classify")
    meta, x, labels, marker = load_features(run_id, method)
    path, config = load_run(run_id)
    # El modelo sólo se acepta si sus huellas coinciden con los vectores y el manifiesto actuales.
    bundle = joblib.load(path / "models" / (method + ".joblib"))
    if (
        bundle["run_id"] != run_id
        or bundle["method"] != method
        or bundle["labels"] != labels
        or bundle["feature_sha256"] != marker["feature_sha256"]
        or bundle["manifest_sha256"] != config["manifest_sha256"]
        or bundle["vision_signature"] != digest_json(config["vision"])
        or bundle["n_features"] != x.shape[1]
    ):
        raise ValueError("Modelo incompatible con las características actuales")
    return bundle, meta, x
