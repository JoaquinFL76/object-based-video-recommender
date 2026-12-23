"""Añade diagnóstico de errores sin ajustar ni seleccionar nuevos modelos."""

from pathlib import Path
import sys
import json
import numpy as np
import pandas as pd
import joblib
from sklearn.metrics import confusion_matrix, classification_report

# Añade la raíz del proyecto a la ruta de importación.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from video_recommender.settings import load_run, write_json, digest_file

if __name__ == "__main__":
    path, _ = load_run("full-v2")
    folder = path / "transfer"
    meta = pd.read_csv(path / "manifest.csv")
    result = json.loads((folder / "video_results.json").read_text())
    # El clasificador guardado debe ser el mismo que produjo video_results.json.
    if result["classifier_sha256"] != digest_file(folder / "video_classifier.joblib"):
        raise ValueError("Modelo modificado")
    with np.load(folder / "video_features.npz", allow_pickle=False) as saved:
        x = saved["X"]
    test = (meta.split == "test").to_numpy()
    model = joblib.load(folder / "video_classifier.joblib")
    # Sólo se predice con el modelo ya elegido; no se ajusta nada nuevo.
    predictions = model.predict(x[test])
    labels = sorted(meta.category.unique())
    rows = meta.loc[test, ["video_id", "category", "group"]].copy()
    rows["predicted"] = predictions
    rows.to_csv(folder / "video_test_predictions.csv", index=False)
    write_json(
        folder / "video_errors.json",
        dict(
            classifier_sha256=result["classifier_sha256"],
            labels=labels,
            confusion_matrix=confusion_matrix(
                rows.category, rows.predicted, labels=labels
            ).tolist(),
            classification_report=classification_report(
                rows.category, rows.predicted, labels=labels, output_dict=True, zero_division=0
            ),
            n_errors=int((rows.category != rows.predicted).sum()),
            total=len(rows),
            errors=rows.loc[rows.category != rows.predicted].to_dict("records"),
        ),
    )
    print(
        "Diagnóstico de transfer learning:",
        int((rows.category != rows.predicted).sum()),
        "errores de",
        len(rows),
    )
