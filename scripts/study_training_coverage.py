"""Audita cobertura y estudia presupuesto y regularización de la cabeza en validación.

Uso: python scripts/study_training_coverage.py. Ya ejecutado; su huella queda en
reports/revision_profesor_20261118/study.json. No modifica la cabeza ni el modelo usados.
"""

from pathlib import Path
import json
import sys
import time
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score, accuracy_score

ROOT = Path(__file__).resolve().parents[1]
# Añade la raíz del proyecto a la ruta de importación para usar el paquete sin instalarlo.
sys.path.insert(0, str(ROOT))
from video_recommender.settings import load_run, digest_file, write_json
from video_recommender.experiments import load_features
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import Normalizer
from sklearn.linear_model import LogisticRegression
import joblib


def main():
    """Ejecuta los diagnósticos con fuentes verificadas y conserva los candidatos aparte."""
    path, _ = load_run("full-v2")
    folder = path / "reports/revision_profesor_20261118"
    folder.mkdir(exist_ok=True)
    meta = pd.read_csv(path / "manifest.csv")
    mobile = pd.read_csv(path / "mobilenet_timing.csv").set_index("video_id")
    mask = pd.read_csv(path / "maskrcnn_timing.csv").set_index("video_id")
    rows = []
    # Cobertura por partición: vídeos, fuentes, categorías y fotogramas procesados por cada red.
    for split, part in meta.groupby("split", sort=False):
        rows.append(
            dict(
                split=split,
                videos=len(part),
                sources=part.group.nunique(),
                categories=part.category.nunique(),
                mobile_frames=int(mobile.loc[part.video_id, "n_frames"].sum()),
                mask_frames=int(mask.loc[part.video_id, "n_frames"].sum()),
            )
        )
    coverage = pd.DataFrame(rows)
    coverage.to_csv(folder / "coverage.csv", index=False)
    if (
        meta.video_id.duplicated().any()
        or meta.sha256.duplicated().any()
        or meta.groupby("group").split.nunique().max() != 1
    ):
        raise ValueError("Identidad o particiones incoherentes")
    if not meta.category.isin(["Biking", "HorseRiding", "Rowing"]).all():
        raise ValueError("Categoría fuera del objetivo")
    # El estudio utiliza los vectores congelados de recortes asignados a train y validación.
    # Los tensores de prueba no se construyen ni participan en la elección.
    source = path / "transfer/crop_features.npz"
    with np.load(source, allow_pickle=False) as data:
        split = data["split"]
        x_train = torch.from_numpy(data["X"][split == "train"])
        y_train = torch.from_numpy(data["y"][split == "train"]).long()
        x_val = torch.from_numpy(data["X"][split == "validation"])
        y_val = torch.from_numpy(data["y"][split == "validation"]).long()
    # Comprobación del tamaño documentado: 160 recortes de entrenamiento y 48 de validación.
    if len(x_train) != 160 or len(x_val) != 48:
        raise ValueError("El estudio requiere el corte de recortes documentado")
    torch.set_num_threads(4)
    curves = []
    summaries = []
    started = time.perf_counter()
    # Tres regularizaciones con 240 épocas; mismo bucle de entrenamiento que transfer.py.
    for weight_decay in [0.0001, 0.001, 0.01]:
        torch.manual_seed(42)
        head = torch.nn.Linear(960, 4)
        optimizer = torch.optim.Adam(head.parameters(), lr=0.003, weight_decay=weight_decay)
        criterion = torch.nn.CrossEntropyLoss()
        best_loss = float("inf")
        best_epoch = None
        best_f1 = None
        checkpoint = folder / ("head_wd_" + str(weight_decay) + ".pt")
        for epoch in range(1, 241):
            head.train()
            optimizer.zero_grad()
            loss = criterion(head(x_train), y_train)
            # backward calcula los gradientes y step actualiza los pesos de la cabeza.
            loss.backward()
            optimizer.step()
            head.eval()
            with torch.inference_mode():
                logits_train = head(x_train)
                logits_val = head(x_val)
                row = dict(
                    weight_decay=weight_decay,
                    epoch=epoch,
                    train_loss=float(criterion(logits_train, y_train)),
                    validation_loss=float(criterion(logits_val, y_val)),
                    train_accuracy=float((logits_train.argmax(1) == y_train).float().mean()),
                    validation_accuracy=float((logits_val.argmax(1) == y_val).float().mean()),
                    validation_f1=float(
                        f1_score(
                            y_val.numpy(),
                            logits_val.argmax(1).numpy(),
                            labels=list(range(4)),
                            average="macro",
                            zero_division=0,
                        )
                    ),
                )
            curves.append(row)
            if row["validation_loss"] < best_loss:
                best_loss = row["validation_loss"]
                best_epoch = epoch
                best_f1 = row["validation_f1"]
                torch.save(head.state_dict(), checkpoint)
        summaries.append(
            dict(
                weight_decay=weight_decay,
                best_epoch=best_epoch,
                validation_loss=best_loss,
                validation_f1=best_f1,
                checkpoint=checkpoint.name,
                sha256=digest_file(checkpoint),
            )
        )
    seconds = time.perf_counter() - started
    curve = pd.DataFrame(curves)
    curve.to_csv(folder / "head_curve.csv", index=False)
    summary = pd.DataFrame(summaries)
    summary.to_csv(folder / "head_candidates.csv", index=False)
    old_curve = pd.read_csv(path / "transfer/learning_curve.csv")
    # Las 60 primeras épocas con la regularización original deben repetir la curva guardada.
    repeat = curve.loc[curve.weight_decay.eq(0.0001) & curve.epoch.le(60)]
    max_delta = max(
        float(np.max(np.abs(repeat[c].to_numpy() - old_curve[c].to_numpy())))
        for c in ["train_loss", "validation_loss", "train_accuracy", "validation_accuracy"]
    )
    if max_delta > 1e-5:
        raise ValueError("El tramo común no reproduce el entrenamiento guardado")
    best = min(summaries, key=lambda row: (row["validation_loss"], row["weight_decay"]))
    original_rows = json.loads((path / "transfer/dataset.json").read_text(encoding="utf-8"))["rows"]
    crops = pd.DataFrame(original_rows)
    if not crops.image_id.is_unique or crops.groupby("source_sha256").split.nunique().max() != 1:
        raise ValueError("Recortes con fuentes compartidas entre particiones")

    selection = json.loads((path / "selection.json").read_text(encoding="utf-8"))
    method = selection["classifier"]
    reference = json.loads(
        (path / "reports" / (method + "_classification.json")).read_text(encoding="utf-8")
    )
    feature_meta, features, _, feature_marker = load_features("full-v2", method)
    development = feature_meta.split.isin(["train", "validation"]).to_numpy()
    test = feature_meta.split.eq("test").to_numpy()
    # Candidato de desarrollo: misma receta histórica reajustada con entrenamiento y validación.
    recipe = make_pipeline(
        Normalizer(), LogisticRegression(C=reference["selected_C"], max_iter=3000, random_state=42)
    )
    fit_started = time.perf_counter()
    recipe.fit(features[development], feature_meta.loc[development, "category"])
    fit_seconds = time.perf_counter() - fit_started
    prediction = recipe.predict(features[test])
    refit_file = folder / "development_classifier.joblib"
    joblib.dump(recipe, refit_file)
    restored = joblib.load(refit_file)
    if not np.array_equal(prediction, restored.predict(features[test])):
        raise ValueError("La persistencia del candidato altera predicciones")
    refit_report = dict(
        method=method,
        selected_C=reference["selected_C"],
        selection_source_sha256=digest_file(path / "selection.json"),
        feature_sha256=feature_marker["feature_sha256"],
        train_videos=int(development.sum()),
        train_sources=int(feature_meta.loc[development, "group"].nunique()),
        historical_train_videos=int(feature_meta.split.eq("train").sum()),
        historical_test_videos=int(test.sum()),
        train_ids=feature_meta.loc[development, "video_id"].tolist(),
        test_ids=feature_meta.loc[test, "video_id"].tolist(),
        fit_seconds=fit_seconds,
        accuracy=float(accuracy_score(feature_meta.loc[test, "category"], prediction)),
        f1_macro=float(
            f1_score(
                feature_meta.loc[test, "category"],
                prediction,
                labels=["Biking", "HorseRiding", "Rowing"],
                average="macro",
            )
        ),
        historical_accuracy=reference["test"]["accuracy"],
        historical_f1_macro=reference["test"]["f1_macro"],
        checkpoint=refit_file.name,
        checkpoint_sha256=digest_file(refit_file),
        selected_before_scoring_test=True,
        production_model_replaced=False,
        scope="Candidato de receta congelada sobre todo desarrollo; evaluación retrospectiva, sin nueva selección por test",
    )
    feature_meta.loc[test, ["video_id", "category", "group"]].assign(predicted=prediction).to_csv(
        folder / "development_test_predictions.csv", index=False
    )
    write_json(folder / "development_refit.json", refit_report)

    report = dict(
        status="passed",
        purpose="Diagnóstico posterior sobre train y validación para estudiar el límite de 60 épocas y la regularización",
        train_crops=len(x_train),
        validation_crops=len(x_val),
        head_test_evaluated=False,
        classifier_historical_test_evaluated=True,
        seed=42,
        epochs=240,
        learning_rate=0.003,
        weight_decay_grid=[0.0001, 0.001, 0.01],
        frozen_features_sha256=digest_file(source),
        source_dataset_sha256=digest_file(path / "transfer/dataset.json"),
        shared_60_epochs_max_delta=max_delta,
        seconds=seconds,
        selected_by="minimum validation cross entropy; lower weight decay breaks ties",
        best_validation_candidate=best,
        production_head_replaced=False,
        coverage=rows,
        classes_per_crop_split=crops.groupby(["split", "label"])
        .size()
        .unstack()
        .to_dict(orient="index"),
        limitations="La validación ya formó parte del desarrollo. Los candidatos se estudian como diagnóstico posterior y no acreditan mejora externa. No hay aumento de imágenes sobre vectores congelados.",
    )
    report["study_source_sha256"] = digest_file(Path(__file__))
    report["development_refit"] = refit_report
    write_json(folder / "study.json", report)
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
