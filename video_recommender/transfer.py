"""Transfer learning: cabeza de cuatro objetos sobre MobileNet congelada."""

import hashlib
import json
import time
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image
from .settings import ROOT, load_run, digest_file, write_json
from .vision import torch_runtime, frame_files
from .source_provenance import verify_source
from .training_contract import validate_training_protocol, validate_training_state

# Cuatro objetos de COCO (persona, bicicleta, barco, caballo); el orden fija la salida de la cabeza.
LABELS = ["person", "bicycle", "boat", "horse"]


def state_digest(module):
    """Calcula la huella de parámetros y buffers, incluyendo BatchNorm."""
    digest = hashlib.sha256()
    # state_dict contiene todos los pesos y buffers; su SHA-256 detecta cualquier cambio.
    for name, tensor in sorted(module.state_dict().items()):
        digest.update(name.encode())
        digest.update(tensor.detach().cpu().numpy().tobytes())
    return digest.hexdigest()


def frozen_encoder():
    """Carga MobileNet sin clasificador, congela sus parámetros y activa evaluación."""
    from torchvision.models import mobilenet_v3_large, MobileNet_V3_Large_Weights

    torch, device = torch_runtime()
    weights = MobileNet_V3_Large_Weights.IMAGENET1K_V2
    model = mobilenet_v3_large(weights=weights)
    # Identity sustituye al clasificador de 1.000 clases: la red devuelve el vector de 960 valores.
    model.classifier = torch.nn.Identity()
    # requires_grad_(False) congela el extractor: el optimizador no puede modificarlo.
    model.requires_grad_(False)
    model.to(device).eval()
    return torch, device, model, weights.transforms()


def embeddings(files, encoder, transform, device, torch):
    """Extrae vectores de 960 componentes por lotes sin calcular gradientes."""
    output = []
    with torch.inference_mode():
        for start in range(0, len(files), 32):
            batch = []
            for file in files[start : start + 32]:
                with Image.open(file) as image:
                    batch.append(transform(image.convert("RGB")))
            # .cpu().numpy() devuelve el resultado a la CPU como matriz de NumPy.
            output.append(encoder(torch.stack(batch).to(device)).cpu().numpy())
    return np.concatenate(output).astype(np.float32)


class TransferClassifier:
    """Misma API frame/class/confidence; cabeza verificada, sin reentrenar."""

    def __init__(self, run_id="full-v2"):
        """Verifica procedencia y cabeza guardada y carga el extractor congelado."""
        path, _ = load_run(run_id)
        folder = path / "transfer"
        result = json.loads((folder / "results.json").read_text(encoding="utf-8"))
        if digest_file(folder / "head.pt") != result["head_sha256"]:
            raise ValueError("La cabeza entrenada ha cambiado")
        verify_source("transfer.py", result["extractor_sha256"])
        self.torch, self.device, self.encoder, self.transform = frozen_encoder()
        if state_digest(self.encoder) != result["encoder_sha256_after"]:
            raise ValueError("Extractor incompatible con la cabeza")
        # Capa lineal 960 → 4 con los pesos entrenados (load_state_dict).
        self.head = self.torch.nn.Linear(960, len(LABELS)).to(self.device)
        self.head.load_state_dict(
            self.torch.load(folder / "head.pt", map_location=self.device, weights_only=True)
        )
        self.head.eval()
        self.labels = LABELS

    def probabilities(self, files):
        """Devuelve probabilidades de los cuatro objetos con la cabeza guardada."""
        features = embeddings(files, self.encoder, self.transform, self.device, self.torch)
        with self.torch.inference_mode():
            return (
                self.head(self.torch.from_numpy(features).to(self.device)).softmax(1).cpu().numpy()
            )

    def predict_directory(self, directory):
        """Devuelve frame, class y confidence conservando los números de fotograma."""
        files = frame_files(directory)
        p = self.probabilities(files)
        return pd.DataFrame(
            {
                "frame": [int(f.stem) for f in files],
                "class": [LABELS[i] for i in p.argmax(1)],
                "confidence": p.max(1),
            }
        )


def train_head(run_id="full-v2"):
    """Entrena sólo la cabeza con el protocolo histórico verificado.

    Valida particiones y hashes; selecciona por pérdida de validación, guarda
    pesos, curvas y resultados separados y exige congelación también con -O.
    """
    from sklearn.metrics import accuracy_score, f1_score, confusion_matrix

    path, _ = load_run(run_id)
    folder = path / "transfer"
    protocol = json.loads((folder / "protocol.json").read_text(encoding="utf-8"))
    validate_training_protocol(protocol)
    data = json.loads((folder / "dataset.json").read_text(encoding="utf-8"))
    if data["protocol_sha256"] != digest_file(folder / "protocol.json"):
        raise ValueError("Protocolo modificado después de preparar datos")
    rows = pd.DataFrame(data["rows"])
    # Ninguna imagen puede estar en dos particiones: evita fugas entre entrenamiento y test.
    if rows.image_id.duplicated().any() or rows.groupby("source_sha256").split.nunique().max() > 1:
        raise ValueError("Las particiones comparten fuentes")
    files = [ROOT / name for name in rows.crop_path]
    for file, sha in zip(files, rows.crop_sha256):
        if digest_file(file) != sha:
            raise ValueError("Recorte modificado")
    torch, device, encoder, transform = frozen_encoder()
    # Semilla fija: la inicialización aleatoria de la cabeza es reproducible.
    torch.manual_seed(42)
    before = state_digest(encoder)
    started = time.perf_counter()
    # Los vectores del extractor se calculan una vez; sólo la cabeza se entrena sobre ellos.
    x = embeddings(files, encoder, transform, device, torch)
    y = np.array([LABELS.index(v) for v in rows.label])
    # Los vectores guardados son evidencia portable: el entrenamiento se repite sin redistribuir fotos.
    np.savez_compressed(
        folder / "crop_features.npz",
        X=x,
        y=y,
        split=rows.split.to_numpy(dtype=str),
        image_ids=rows.image_id.to_numpy(),
    )
    head = torch.nn.Linear(960, len(LABELS)).to(device)
    initial = state_digest(head)
    # Adam actualiza sólo los parámetros de la cabeza; weight_decay es una regularización L2 suave.
    optimizer = torch.optim.Adam(head.parameters(), lr=0.003, weight_decay=0.0001)
    # CrossEntropyLoss aplica softmax internamente: la cabeza devuelve logits sin normalizar.
    loss_fn = torch.nn.CrossEntropyLoss()
    tensors = {
        split: (
            # torch.tensor convierte cada partición de NumPy en tensores de PyTorch.
            torch.tensor(x[rows.split == split], device=device),
            torch.tensor(y[rows.split == split], device=device),
        )
        for split in ["train", "validation", "test"]
    }
    log = []
    best = float("inf")
    best_epoch = None
    # Bucle de entrenamiento: 60 épocas con lote completo (todos los recortes de entrenamiento).
    for epoch in range(1, 61):
        # Paso de entrenamiento: borrar gradientes, predecir, medir la pérdida,
        # retropropagar (backward) y actualizar los pesos (step).
        head.train()
        optimizer.zero_grad()
        logits = head(tensors["train"][0])
        loss = loss_fn(logits, tensors["train"][1])
        loss.backward()
        optimizer.step()
        # Después se mide la pérdida y la exactitud en entrenamiento y validación sin gradientes.
        head.eval()
        record = {"epoch": epoch}
        with torch.inference_mode():
            for split in ["train", "validation"]:
                values, targets = tensors[split]
                logits = head(values)
                record[split + "_loss"] = float(loss_fn(logits, targets))
                record[split + "_accuracy"] = float((logits.argmax(1) == targets).float().mean())
        log.append(record)
        # Se guarda el checkpoint de la época con menor pérdida de validación; el test no interviene.
        if record["validation_loss"] < best:
            best = record["validation_loss"]
            best_epoch = epoch
            torch.save(head.state_dict(), folder / "head.pt")
    # Se recupera la mejor época para evaluarla en las tres particiones.
    head.load_state_dict(torch.load(folder / "head.pt", map_location=device, weights_only=True))
    results = {}
    with torch.inference_mode():
        for split, (values, targets) in tensors.items():
            predicted = head(values).argmax(1).cpu().numpy()
            true = targets.cpu().numpy()
            results[split] = dict(
                n=len(true),
                accuracy=accuracy_score(true, predicted),
                f1_macro=f1_score(
                    true, predicted, labels=list(range(4)), average="macro", zero_division=0
                ),
                confusion_matrix=confusion_matrix(true, predicted, labels=list(range(4))).tolist(),
            )
            part = rows.loc[rows.split == split, ["image_id", "annotation_id", "label"]].copy()
            part["predicted"] = [LABELS[i] for i in predicted]
            part.to_csv(folder / (split + "_predictions.csv"), index=False)
    after = state_digest(encoder)
    # El extractor debe seguir idéntico y la cabeza debe haber cambiado.
    validate_training_state(encoder, before, after, initial, state_digest(head))
    write_json(
        folder / "results.json",
        dict(
            protocol_sha256=digest_file(folder / "protocol.json"),
            dataset_sha256=digest_file(folder / "dataset.json"),
            head_sha256=digest_file(folder / "head.pt"),
            extractor_sha256=digest_file(Path(__file__)),
            encoder_sha256_before=before,
            encoder_sha256_after=after,
            frozen_encoder_verified=before == after,
            head_initial_sha256=initial,
            head_final_sha256=state_digest(head),
            labels=LABELS,
            selected_epoch=best_epoch,
            seconds=time.perf_counter() - started,
            metrics=results,
            trainable_parameters=sum(p.numel() for p in head.parameters()),
            frozen_parameters=sum(p.numel() for p in encoder.parameters()),
            test_used_for_selection=False,
        ),
    )
    pd.DataFrame(log).to_csv(folder / "learning_curve.csv", index=False)
    # Se recarga la cabeza guardada y se compara con la de memoria antes de usarla con vídeos.
    reloaded = TransferClassifier(run_id)
    actual = reloaded.probabilities(files[:3])
    with torch.inference_mode():
        expected = head(torch.tensor(x[:3], device=device)).softmax(1).cpu().numpy()
    if not np.allclose(actual, expected, atol=1e-6):
        raise ValueError("Recarga inconsistente")
    print(json.dumps(results, indent=2), flush=True)


def evaluate_videos(run_id="full-v2"):
    """Extensión exploratoria separada: no altera los seis modelos históricos."""
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import Normalizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import f1_score, accuracy_score
    from sklearn.metrics.pairwise import cosine_similarity
    import joblib

    path, config = load_run(run_id)
    folder = path / "transfer"
    meta = pd.read_csv(path / "manifest.csv")
    detector = TransferClassifier(run_id)
    vectors = []
    timings = []
    pred_folder = folder / "video_predictions"
    pred_folder.mkdir(exist_ok=True)
    for n, row in enumerate(meta.itertuples(), 1):
        marker = json.loads(
            (path / "predictions/mobilenet" / row.video_id / "complete.json").read_text()
        )
        files = frame_files(ROOT / marker["frame_folder"])
        started = time.perf_counter()
        output = pred_folder / (row.video_id + ".npz")
        if output.exists():
            with np.load(output, allow_pickle=False) as saved:
                if str(saved["head_sha256"]) != digest_file(folder / "head.pt"):
                    raise ValueError("Caché de cabeza incompatible")
                probabilities = saved["probabilities"]
        else:
            probabilities = detector.probabilities(files)
            np.savez_compressed(
                output, probabilities=probabilities, head_sha256=digest_file(folder / "head.pt")
            )
        # Vector de vídeo: promedio de las probabilidades de los cuatro objetos en sus fotogramas.
        vectors.append(probabilities.mean(0))
        timings.append(
            dict(video_id=row.video_id, n_frames=len(files), seconds=time.perf_counter() - started)
        )
        if n % 25 == 0:
            print(f"Transfer vídeos: {n}/{len(meta)}", flush=True)
    x = np.asarray(vectors)
    np.savez_compressed(
        folder / "video_features.npz",
        X=x,
        video_ids=meta.video_id.to_numpy(dtype=str),
        labels=np.array(LABELS),
    )
    pd.DataFrame(timings).to_csv(folder / "video_timing.csv", index=False)
    train = (meta.split == "train").to_numpy()
    val = (meta.split == "validation").to_numpy()
    test = (meta.split == "test").to_numpy()
    grid = []
    models = []
    # Misma rejilla y criterio que los métodos históricos, eligiendo C con validación.
    for c in [0.1, 1, 10]:
        model = make_pipeline(Normalizer(), LogisticRegression(C=c, max_iter=3000, random_state=42))
        model.fit(x[train], meta.loc[train, "category"])
        models.append(model)
        grid.append(
            dict(
                C=c,
                validation_f1_macro=f1_score(
                    meta.loc[val, "category"], model.predict(x[val]), average="macro"
                ),
            )
        )
    index = max(range(3), key=lambda i: (grid[i]["validation_f1_macro"], -grid[i]["C"]))
    model = models[index]
    selection = dict(
        C=grid[index]["C"],
        grid=grid,
        criterion="validation F1 macro; tie lower C",
        manifest_sha256=config["manifest_sha256"],
        features_sha256=digest_file(folder / "video_features.npz"),
        head_sha256=digest_file(folder / "head.pt"),
        historical_winner_replaced=False,
    )
    write_json(folder / "video_selection.json", selection)
    joblib.dump(model, folder / "video_classifier.joblib")
    metrics = {}
    for split, mask in [("train", train), ("validation", val), ("test", test)]:
        predicted = model.predict(x[mask])
        truth = meta.loc[mask, "category"]
        metrics[split] = dict(
            accuracy=accuracy_score(truth, predicted),
            f1_macro=f1_score(truth, predicted, average="macro"),
        )
    scores = []
    for i in np.flatnonzero(test):
        # Galería: entrenamiento y validación sin el grupo de la consulta.
        eligible = np.flatnonzero((train | val) & (meta.group.to_numpy() != meta.iloc[i].group))
        similarity = cosine_similarity(x[i : i + 1], x[eligible])[0]
        order = sorted(
            range(len(eligible)),
            key=lambda k: (-float(similarity[k]), meta.iloc[eligible[k]].video_id),
        )[:10]
        ids = eligible[order]
        scores.append(
            dict(
                video_id=meta.iloc[i].video_id,
                precision_at_10=float(
                    np.mean(meta.iloc[ids].category.to_numpy() == meta.iloc[i].category)
                ),
                recommendations=meta.iloc[ids].video_id.tolist(),
            )
        )
    write_json(
        folder / "video_results.json",
        dict(
            classification=metrics,
            test_p10=float(np.mean([r["precision_at_10"] for r in scores])),
            queries=scores,
            selection_sha256=digest_file(folder / "video_selection.json"),
            classifier_sha256=digest_file(folder / "video_classifier.joblib"),
            scope="Exploratory crop-to-video domain transfer; four classes, not a controlled backbone-only ablation",
        ),
    )
    print(json.dumps(metrics, indent=2), flush=True)
