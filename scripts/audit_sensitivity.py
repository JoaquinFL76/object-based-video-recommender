"""Sensibilidad a grupos relacionados: análisis posterior, sin alterar el histórico."""

from pathlib import Path
import sys
import numpy as np
import pandas as pd
import joblib
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import Normalizer
from sklearn.linear_model import LogisticRegression

# Añade la raíz del proyecto a la ruta de importación.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from video_recommender.settings import load_run, write_json, digest_file
from video_recommender.experiments import METHODS, load_features
from video_recommender.modeling import metrics, predict_operational, retrieval


def main():
    """Reentrena cada método sin los grupos sospechosos y compara selección y métricas."""
    path, _ = load_run("full-v2")
    output = path / "models/sensitivity"
    output.mkdir(exist_ok=True)
    # Cuatro escenarios: grupos de entrenamiento excluidos, del más estricto al acumulado.
    scenarios = {
        "confirmed_biking": ["Biking_g11"],
        "conservative_biking_horse": ["Biking_g11", "HorseRiding_g10"],
        "semantic_events": ["HorseRiding_g23"],
        "cumulative_events": ["Biking_g11", "HorseRiding_g10", "HorseRiding_g23"],
    }
    records = []
    details = {}
    for scenario, excluded in scenarios.items():
        for method in METHODS:
            meta, x, labels, marker = load_features("full-v2", method)
            # Se usa original_group para no depender de cómo se escriben los grupos fusionados.
            rejected = meta.original_group.isin(excluded).to_numpy()
            # Se quitan del entrenamiento los grupos excluidos; validación y test no cambian.
            train = (meta.split == "train").to_numpy() & ~rejected
            val = (meta.split == "validation").to_numpy()
            test = (meta.split == "test").to_numpy()
            if not rejected.any():
                raise ValueError("Los grupos de sensibilidad no existen")
            grid = []
            models = []
            for c in [0.1, 1.0, 10.0]:
                model = make_pipeline(
                    Normalizer(), LogisticRegression(C=c, max_iter=2000, random_state=42)
                )
                model.fit(x[train], meta.loc[train, "category"])
                score = metrics(meta.loc[val, "category"], predict_operational(model, x[val]))[
                    "f1_macro"
                ]
                grid.append(dict(C=c, validation_f1_macro=score))
                models.append(model)
            chosen = max(range(3), key=lambda i: (grid[i]["validation_f1_macro"], -grid[i]["C"]))
            model = models[chosen]
            gallery_meta = meta.copy()
            gallery_rejected = rejected.copy()
            # En los escenarios de eventos también se quita Rowing g03 de la galería de recomendación.
            if scenario in ["semantic_events", "cumulative_events"]:
                gallery_rejected |= meta.original_group.eq("Rowing_g03").to_numpy()
            excluded_gallery = sorted(
                meta.loc[gallery_rejected, "original_group"].unique().tolist()
            )
            validation = retrieval(
                gallery_meta, x, "validation", ["train"], excluded_gallery_groups=excluded_gallery
            )
            testing = retrieval(
                gallery_meta,
                x,
                "test",
                ["train", "validation"],
                excluded_gallery_groups=excluded_gallery,
            )
            vm = metrics(meta.loc[val, "category"], predict_operational(model, x[val]))
            tm = metrics(meta.loc[test, "category"], predict_operational(model, x[test]))
            file = output / (scenario + "_" + method + ".joblib")
            joblib.dump(model, file)
            reloaded = joblib.load(file)
            # El modelo recargado debe predecir lo mismo que el de memoria.
            assert np.array_equal(
                predict_operational(model, x[test]), predict_operational(reloaded, x[test])
            )
            records.append(
                dict(
                    scenario=scenario,
                    method=method,
                    train_videos=int(train.sum()),
                    excluded_train_videos=int(
                        ((meta.split == "train").to_numpy() & rejected).sum()
                    ),
                    selected_C=grid[chosen]["C"],
                    validation_f1_macro=vm["f1_macro"],
                    test_accuracy=tm["accuracy"],
                    test_f1_macro=tm["f1_macro"],
                    validation_p10=validation["precision_at_10"],
                    validation_coverage=validation["coverage"],
                    test_p10=testing["precision_at_10"],
                )
            )
            details[scenario + "_" + method] = dict(
                grid=grid,
                classification_validation=vm,
                classification_test=tm,
                feature_sha256=marker["feature_sha256"],
                model_sha256=digest_file(file),
                labels=labels,
                excluded_original_groups=excluded,
                excluded_gallery_groups=sorted(
                    meta.loc[gallery_rejected, "original_group"].unique().tolist()
                ),
            )
            print(records[-1], flush=True)
    frame = pd.DataFrame(records)
    frame.to_csv(path / "reports/sensitivity_comparison.csv", index=False)
    selection = {}
    # Ganadores por escenario con el mismo criterio de validación que el histórico.
    for scenario, part in frame.groupby("scenario", sort=False):
        selection[scenario] = dict(
            classifier=part.sort_values("validation_f1_macro", ascending=False, kind="stable").iloc[
                0
            ]["method"],
            recommender=part.sort_values(
                ["validation_coverage", "validation_p10"], ascending=False, kind="stable"
            ).iloc[0]["method"],
        )
    write_json(
        path / "reports/sensitivity_summary.json",
        dict(
            run_id="full-v2",
            scenarios=scenarios,
            selection=selection,
            details=details,
            historical_models_changed=False,
            limitation="Post-audit exploratory sensitivity on historical validation/test; no independent preregistration or new blind test. Conservative horse exclusion reflects visually similar event, not proven file duplication.",
        ),
    )


if __name__ == "__main__":
    main()
