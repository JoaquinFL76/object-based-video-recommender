"""Selección por validación cruzada agrupada y modelo final que utiliza la CLI.

Una sola validación no distinguía los valores de C (F1 del 100 % con todos). Aquí
los 347 vídeos de desarrollo se dividen en pliegues que no separan fuentes
relacionadas. El test no interviene en ninguna decisión.
"""

import json
from datetime import datetime, timezone
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import Normalizer
from .event_study import reviewed_links
from .experiments import METHODS, load_features
from .inference import related_catalogue
from .modeling import load_model, metrics, predict_operational, retrieval, group_bootstrap
from .settings import ROOT, load_run, write_json
# Huella de este código que tolera comentarios nuevos (ver source_provenance.py).
from .source_provenance import source_digest as digest_file

# Parámetros fijados antes de ejecutar: cinco valores de C, tres repeticiones y cinco pliegues.
FOLDER = "reports/grouped_cv_v1"
C_GRID = (0.1, 1.0, 10.0, 100.0, 1000.0)
SEEDS = (42, 43, 44)
N_SPLITS = 5
RULE = (
    "Clasificador: mayor F1 macro medio en los 15 pliegues; a igualdad, orden fijo de métodos y menor C. "
    "Recomendador: mayor cobertura media, después mayor P@10 media y orden fijo de métodos."
)


def recipe(c):
    """Receta única de clasificación: normalización L2 y regresión logística."""
    return make_pipeline(Normalizer(), LogisticRegression(C=c, max_iter=3000, random_state=42))


def development(run_id):
    """Devuelve el catálogo con fuentes relacionadas unidas y la máscara de desarrollo."""
    path, _ = load_run(run_id)
    meta = related_catalogue(
        pd.read_csv(path / "manifest.csv"), [row["groups"] for row in reviewed_links(path)]
    )
    return path, meta, meta.split.isin(["train", "validation"]).to_numpy()


def assign_folds(meta, dev):
    """Asigna cada vídeo de desarrollo a un pliegue por repetición, sin dividir componentes."""
    part = meta.loc[dev].reset_index(drop=True)
    folds = part[["video_id", "category", "group"]].copy()
    for seed in SEEDS:
        column = np.full(len(part), -1)
        # StratifiedGroupKFold: pliegues con proporciones de clase parecidas y grupos completos.
        splitter = StratifiedGroupKFold(n_splits=N_SPLITS, shuffle=True, random_state=seed)
        # enumerate numera los pliegues; held son los índices que se reservan para evaluar.
        for fold, (_, held) in enumerate(splitter.split(part, part.category, part.group)):
            column[held] = fold
        folds[f"fold_{seed}"] = column
        if folds.groupby("group")[f"fold_{seed}"].nunique().max() != 1:
            raise ValueError("Una fuente relacionada cruza pliegues")
    return folds


def choose(classification, recommendation):
    """Aplica RULE a los resultados medios; no recibe ningún dato de test."""
    order = {method: i for i, method in enumerate(METHODS)}
    rows = classification.to_dict("records")
    # round(…, 12) evita que diferencias de redondeo numérico decidan el desempate.
    best = max(rows, key=lambda r: (round(r["f1_mean"], 12), -order[r["method"]], -r["C"]))
    rank = max(
        recommendation.to_dict("records"),
        key=lambda r: (round(r["coverage"], 12), round(r["p10_mean"], 12), -order[r["method"]]),
    )
    return dict(classifier=best["method"], C=float(best["C"]), recommender=rank["method"])


def cross_validate(run_id, meta, dev, folds):
    """Calcula F1, pérdida logarítmica y P@10 en cada pliegue con ajustes independientes."""
    base = meta.loc[dev].reset_index(drop=True)
    scores, ranks = [], []
    for method in METHODS:
        _, x, _, _ = load_features(run_id, method)
        x = x[dev]
        for seed in SEEDS:
            for fold in range(N_SPLITS):
                held = folds[f"fold_{seed}"].eq(fold).to_numpy()
                truth = base.category[held]
                for c in C_GRID:
                    # ~held invierte la máscara: se entrena con los otros cuatro pliegues.
                    model = recipe(c).fit(x[~held], base.category[~held])
                    result = metrics(truth, predict_operational(model, x[held]))
                    scores.append(dict(
                        method=method, C=c, seed=seed, fold=fold, f1=result["f1_macro"],
                        # La pérdida logarítmica mide la calidad de las probabilidades, no sólo del acierto.
                        log_loss=float(log_loss(truth, model.predict_proba(x[held]), labels=model.classes_)),
                    ))
                # Para recomendar, el pliegue reservado hace de consultas y el resto de galería.
                split = base.assign(split=np.where(held, "query", "gallery"))
                rank = retrieval(split, x, "query", ["gallery"])
                ranks.append(dict(method=method, seed=seed, fold=fold,
                                  p10=rank["precision_at_10"], coverage=rank["coverage"]))
    return pd.DataFrame(scores), pd.DataFrame(ranks)


def summarize(scores, ranks):
    """Resume medias y dispersión entre pliegues; la dispersión no es un error estándar."""
    # Media y desviación típica de los 15 pliegues por método y valor de C.
    classification = scores.groupby(["method", "C"], as_index=False).agg(
        f1_mean=("f1", "mean"), f1_sd=("f1", "std"), log_loss=("log_loss", "mean")
    )
    recommendation = ranks.groupby("method", as_index=False).agg(
        p10_mean=("p10", "mean"), p10_sd=("p10", "std"), coverage=("coverage", "mean")
    )
    return classification, recommendation


def score_test(meta, x, model, dev):
    """Evalúa el test histórico completo y sin las fuentes relacionadas con desarrollo."""
    test = meta.split.eq("test").to_numpy()
    # Vídeos de test cuya fuente está unida a otra de desarrollo: se informa también sin ellos.
    related = test & meta.group.isin(meta.loc[dev, "group"]).to_numpy()
    report = {}
    for name, mask in [("all", test), ("without_related_sources", test & ~related)]:
        predicted = predict_operational(model, x[mask])
        truth = meta.loc[mask, "category"]
        result = metrics(truth, predicted)
        report[name] = dict(
            videos=int(mask.sum()), accuracy=result["accuracy"], f1_macro=result["f1_macro"],
            log_loss=float(log_loss(truth, model.predict_proba(x[mask]), labels=model.classes_)),
            accuracy_ci95=group_bootstrap(meta.loc[mask], predicted == truth.to_numpy()),
            errors=meta.loc[mask, "video_id"][predicted != truth.to_numpy()].tolist(),
        )
    return report


def run_grouped_cv(run_id="full-v2"):
    """Fija el protocolo, selecciona en desarrollo, reajusta con 347 vídeos y evalúa al final."""
    path, meta, dev = development(run_id)
    folder = path / FOLDER
    folder.mkdir(parents=True, exist_ok=True)
    sources = [path / "manifest.csv", Path(__file__),
               *[path / "features" / (method + ".npz") for method in METHODS]]
    # El acta guarda la regla y las huellas de las fuentes antes de calcular nada.
    write_json(folder / "protocol.json", dict(
        run_id=run_id, created_at=datetime.now(timezone.utc).isoformat(), rule=RULE,
        C_grid=list(C_GRID), seeds=list(SEEDS), n_splits=N_SPLITS, method_order=list(METHODS),
        development_videos=int(dev.sum()), components=int(meta.loc[dev, "group"].nunique()),
        test_used_for_selection=False,
        prior_knowledge=(
            "La regla se escribió después de un ensayo exploratorio de la misma validación cruzada "
            "con C en 0,1, 1 y 10 y de conocer el test histórico con los modelos anteriores."
        ),
        sources={str(f.relative_to(ROOT)).replace("\\", "/"): digest_file(f) for f in sources},
    ))
    folds = assign_folds(meta, dev)
    folds.to_csv(folder / "folds.csv", index=False)
    scores, ranks = cross_validate(run_id, meta, dev, folds)
    scores.to_csv(folder / "classification_folds.csv", index=False)
    ranks.to_csv(folder / "retrieval_folds.csv", index=False)
    classification, recommendation = summarize(scores, ranks)
    classification.to_csv(folder / "classification.csv", index=False)
    recommendation.to_csv(folder / "recommendation.csv", index=False)
    selection = dict(run_id=run_id, **choose(classification, recommendation))
    write_json(folder / "selection.json", selection)

    method = selection["classifier"]
    _, x, _, _ = load_features(run_id, method)
    # Modelo final: la receta elegida, reajustada con los 347 vídeos de desarrollo.
    final = recipe(selection["C"]).fit(x[dev], meta.loc[dev, "category"])
    historical, _, _ = load_model(run_id, method)
    bundle = {**historical, "estimator": final, "C": selection["C"],
              "training": "347 vídeos de desarrollo", "training_videos": int(dev.sum())}
    joblib.dump(bundle, folder / "final_model.joblib")
    # El test se puntúa una sola vez, con la selección y el modelo ya guardados.
    write_json(folder / "test.json", dict(
        run_id=run_id, retrospective=True, final=score_test(meta, x, final, dev),
        historical=score_test(meta, x, historical["estimator"], dev),
    ))
    write_json(folder / "artifacts.json", {
        f.name: digest_file(f) for f in sorted(folder.iterdir()) if f.name != "artifacts.json"
    })
    return validate_grouped_cv(run_id)


def load_final_model(run_id="full-v2"):
    """Carga el modelo final de la CLI; devuelve None en ejecuciones sin este estudio."""
    path, config = load_run(run_id)
    folder = path / FOLDER
    if not (folder / "final_model.joblib").is_file():
        return None
    expected = json.loads((folder / "artifacts.json").read_text(encoding="utf-8"))
    if digest_file(folder / "final_model.joblib") != expected["final_model.joblib"]:
        raise ValueError("Modelo final modificado")
    bundle = joblib.load(folder / "final_model.joblib")
    _, _, labels, marker = load_features(run_id, bundle["method"])
    if (bundle["run_id"] != run_id or bundle["labels"] != labels
            or bundle["feature_sha256"] != marker["feature_sha256"]
            or bundle["manifest_sha256"] != config["manifest_sha256"]):
        raise ValueError("Modelo final incompatible con las características actuales")
    return bundle


def validate_grouped_cv(run_id="full-v2"):
    """Comprueba huellas, pliegues, selección, modelo final y test sin escribir archivos."""
    path, meta, dev = development(run_id)
    folder = path / FOLDER
    # Función breve para leer un JSON de la carpeta del estudio.
    read = lambda name: json.loads((folder / name).read_text(encoding="utf-8"))  # noqa: E731
    for name, expected in read("artifacts.json").items():
        if digest_file(folder / name) != expected:
            raise ValueError("Artefacto de la validación cruzada modificado: " + name)
    for name, expected in read("protocol.json")["sources"].items():
        if digest_file(ROOT / name) != expected:
            raise ValueError("Fuente de la validación cruzada modificada: " + name)
    folds = pd.read_csv(folder / "folds.csv")
    # Los pliegues se recalculan y deben ser idénticos a los guardados.
    if not folds.equals(assign_folds(meta, dev).astype(folds.dtypes.to_dict())):
        raise ValueError("Los pliegues no reproducen el protocolo")
    classification, recommendation = summarize(
        pd.read_csv(folder / "classification_folds.csv"), pd.read_csv(folder / "retrieval_folds.csv")
    )
    selection = read("selection.json")
    if choose(classification, recommendation) != {k: selection[k] for k in ["classifier", "C", "recommender"]}:
        raise ValueError("La selección no reproduce la regla")
    bundle = load_final_model(run_id)
    _, x, _, _ = load_features(run_id, selection["classifier"])
    refit = recipe(selection["C"]).fit(x[dev], meta.loc[dev, "category"])
    if not np.allclose(refit.predict_proba(x), bundle["estimator"].predict_proba(x), atol=1e-6):
        raise ValueError("El modelo final no reproduce el ajuste con desarrollo")
    stored = read("test.json")
    actual = score_test(meta, x, bundle["estimator"], dev)
    for name, result in actual.items():
        if not np.isclose(result["accuracy"], stored["final"][name]["accuracy"]):
            raise ValueError("El test del modelo final no se reproduce")
    return dict(status="passed", selection=selection, test=stored,
                development_videos=int(dev.sum()), components=int(meta.loc[dev, "group"].nunique()))
