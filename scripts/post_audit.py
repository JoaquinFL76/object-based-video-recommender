"""Análisis exploratorios posteriores: no seleccionan modelos con el test.

Uso: python scripts/post_audit.py. Ya ejecutado; escribe en runs/full-v2/reports/post_audit.
El estado «pending» de su manifiesto refleja la fecha en que se ejecutó.
"""

from pathlib import Path
import json
import sys

import numpy as np
import pandas as pd

# Añade la raíz del proyecto a la ruta de importación.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from video_recommender.settings import load_run, write_json, digest_file
from video_recommender.experiments import METHODS, load_features
from video_recommender.core import neighbors
from video_recommender.inference import related_catalogue
from video_recommender.modeling import group_bootstrap


def classifier_uncertainty(path, folder):
    """Intervalo bootstrap por grupos de la diferencia de F1 entre el ganador y el segundo."""
    from sklearn.metrics import f1_score
    from video_recommender.modeling import load_model, predict_operational

    selection = json.loads((path / "selection.json").read_text())
    winner = selection["classifier"]
    comparison = pd.read_csv(path / "reports/comparison.csv")
    runner_up = (
        comparison.loc[comparison.method.ne(winner)]
        .sort_values("validation_f1_macro", ascending=False, kind="stable")
        .iloc[0]
        .method
    )
    predictions = []
    for method in [winner, runner_up]:
        meta, x, _, _ = load_features("full-v2", method)
        mask = meta.split.eq("validation").to_numpy()
        bundle, _, _ = load_model("full-v2", method)
        predictions.append(predict_operational(bundle["estimator"], x[mask]))
    part = meta.loc[mask].reset_index(drop=True)
    truth = part.category.to_numpy()
    categories = sorted(meta.category.unique())
    buckets = [
        [rows.index.to_numpy() for _, rows in group.groupby("group")]
        for _, group in part.groupby("category")
    ]
    random = np.random.default_rng(42)
    deltas = []
    # 2.000 réplicas remuestreando grupos completos dentro de cada categoría.
    for _ in range(2000):
        indices = np.concatenate(
            [
                np.concatenate([groups[i] for i in random.integers(len(groups), size=len(groups))])
                for groups in buckets
            ]
        )
        scores = [
            f1_score(
                truth[indices], pred[indices], labels=categories, average="macro", zero_division=0
            )
            for pred in predictions
        ]
        deltas.append(scores[0] - scores[1])
    observed = [
        f1_score(truth, pred, labels=categories, average="macro", zero_division=0)
        for pred in predictions
    ]
    write_json(
        folder / "classification_paired_bootstrap.json",
        dict(
            selected=winner,
            runner_up=runner_up,
            split="validation",
            delta_f1_macro=float(observed[0] - observed[1]),
            ci95=[float(v) for v in np.quantile(deltas, [0.025, 0.975])],
            iterations=2000,
            seed=42,
            groups=int(part.group.nunique()),
            method="Paired predictions; resample source groups within category; no refitting or test selection.",
            limitation="Conditional on fitted models and historical data, not training variability.",
        ),
    )


def retrieval_variants(path, folder):
    """Compara la recomendación base y diversificada uniendo las fuentes relacionadas."""
    records, queries, paired = [], [], []
    links = json.loads((path / "reports/near_duplicates_visual_review.json").read_text())[
        "confirmed_group_links"
    ]
    # Eventos probables: política operativa conservadora, etiquetada aparte más abajo.
    links += [["HorseRiding_g23", "HorseRiding_g24"], ["Rowing_g03", "Rowing_g17"]]
    validation_by_method = {}
    for method in METHODS:
        meta, x, _, _ = load_features("full-v2", method)
        meta = related_catalogue(meta, links)
        for split, gallery in [("validation", ["train"]), ("test", ["train", "validation"])]:
            gallery_mask = meta.split.isin(gallery).to_numpy()
            qmeta = meta.loc[meta.split.eq(split)]
            for diversify in [False, True]:
                rows = []
                for i in qmeta.index:
                    row = meta.loc[i]
                    # try/except: una consulta sin candidatos suficientes se registra como no cubierta.
                    try:
                        hits = neighbors(
                            x[i],
                            x[gallery_mask],
                            meta.loc[gallery_mask],
                            exclude_id=row.video_id,
                            exclude_group=row.group,
                            max_per_group=1 if diversify else None,
                        )
                        tied = bool(np.any(np.abs(np.diff(hits.similarity)) <= 1e-12))
                        item = dict(
                            method=method,
                            split=split,
                            diversify=diversify,
                            video_id=row.video_id,
                            category=row.category,
                            group=row.original_group,
                            covered=True,
                            p10=float(hits.category.eq(row.category).mean()),
                            distinct_groups=int(hits.group.nunique()),
                            ties=tied,
                            recommendations=hits.video_id.tolist(),
                        )
                    except ValueError:
                        if np.linalg.norm(x[i]) != 0:
                            raise
                        item = dict(
                            method=method,
                            split=split,
                            diversify=diversify,
                            video_id=row.video_id,
                            category=row.category,
                            group=row.original_group,
                            covered=False,
                            p10=0.0,
                            distinct_groups=0,
                            ties=False,
                            recommendations=[],
                        )
                    rows.append(item)
                frame = pd.DataFrame(rows)
                queries.extend(rows)
                records.append(
                    dict(
                        method=method,
                        split=split,
                        diversify=diversify,
                        p10=float(frame.p10.mean()),
                        coverage=float(frame.covered.mean()),
                        mean_groups=float(frame.distinct_groups.mean()),
                        tied_queries=int(frame.ties.sum()),
                        covered_queries=int(frame.covered.sum()),
                    )
                )
                if split == "validation" and not diversify:
                    validation_by_method[method] = frame
        print("Diversidad y empates:", method, flush=True)
    pd.DataFrame(records).to_csv(folder / "retrieval_variants.csv", index=False)
    write_json(
        folder / "retrieval_queries.json",
        dict(
            queries=queries,
            relevance="same_category_proxy",
            policy="Known and probable related event groups excluded equally in both variants; no category in ranking.",
            tie_break="Exact ties retain catalogue order; no probabilities secondary criterion.",
        ),
    )
    selection = json.loads((path / "selection.json").read_text())
    winner = selection["recommender"]
    # Cada método se empareja con el ganador; cada réplica reutiliza las mismas consultas y grupos.
    first = validation_by_method[winner]
    for method, second in validation_by_method.items():
        if method == winner:
            continue
        if first.video_id.tolist() != second.video_id.tolist():
            raise ValueError("Consultas desalineadas")
        delta = first.p10.to_numpy() - second.p10.to_numpy()
        interval = group_bootstrap(first, delta, iterations=2000)
        paired.append(
            dict(
                selected=winner,
                alternative=method,
                split="validation",
                delta_p10=float(delta.mean()),
                ci95=interval,
            )
        )
    write_json(
        folder / "paired_bootstrap.json",
        dict(
            comparisons=paired,
            iterations=2000,
            method="Paired query differences; groups sampled within category, retaining all clips of sampled groups.",
            limitation="15 validation groups; exploratory post-audit comparison; no new model selection.",
        ),
    )


def transfer_diagnostics(path, folder):
    """Describe los vectores de la cabeza de cuatro objetos por categoría y su recuperación."""
    meta, _, _, _ = load_features("full-v2", "probabilities")
    with np.load(path / "transfer/video_features.npz") as saved:
        x = saved["X"]
    labels = ["person", "bicycle", "boat", "horse"]
    table = pd.DataFrame(x, columns=labels)
    table["category"] = meta.category.to_numpy()
    means = table.groupby("category")[labels].mean()
    means.to_csv(folder / "transfer_category_means.csv")
    tenth = []
    gallery = meta.split.isin(["train", "validation"]).to_numpy()
    for i in meta.index[meta.split.eq("test")]:
        hits = neighbors(
            x[i],
            x[gallery],
            meta.loc[gallery],
            exclude_id=meta.loc[i, "video_id"],
            exclude_group=meta.loc[i, "group"],
        )
        tenth.append(float(hits.similarity.iloc[-1]))
    result = json.loads((path / "transfer/results.json").read_text())
    cm = np.asarray(result["metrics"]["test"]["confusion_matrix"])
    n, correct = int(cm.sum()), int(np.trace(cm))
    p, z = correct / n, 1.959963984540054
    center = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    write_json(
        folder / "transfer_diagnostics.json",
        dict(
            crop_test_correct=correct,
            crop_test_n=n,
            accuracy=p,
            accuracy_wilson95=[center - half, center + half],
            mean_tenth_cosine=float(np.mean(tenth)),
            limitation="Four-way softmax forces one known object; no background class or multilabel annotations. "
            "Wilson interval concerns crop accuracy, not macro-F1. Background and multilabel require a new labelled experiment.",
        ),
    )


def semantic_audit(path, folder):
    """Busca posibles eventos compartidos con embeddings de 960 valores de dos miniaturas por clip."""
    from video_recommender.transfer import frozen_encoder, embeddings

    meta, _, _, _ = load_features("full-v2", "probabilities")
    files = [
        path / "reports/documentos/assets/thumbs" / (r.video_id + suffix + ".jpg")
        for r in meta.itertuples()
        for suffix in ["_first", "_middle"]
    ]
    cache = folder / "semantic_embeddings.npz"
    if cache.exists():
        with np.load(cache) as saved:
            if saved["video_ids"].tolist() != meta.video_id.tolist():
                raise ValueError("Caché semántica desalineada")
            x = saved["X"]
    else:
        torch, device, encoder, transform = frozen_encoder()
        x = embeddings(files, encoder, transform, device, torch)
        np.savez_compressed(cache, X=x, video_ids=meta.video_id.to_numpy(dtype=str))
    # Con vectores de norma 1, el producto matricial da la matriz completa de cosenos.
    normalized = x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)
    similarity = normalized @ normalized.T
    records = []
    for i in range(len(meta)):
        for j in range(i + 1, len(meta)):
            a, b = meta.iloc[i], meta.iloc[j]
            if a.split == b.split:
                continue
            block = similarity[2 * i : 2 * i + 2, 2 * j : 2 * j + 2]
            first, second = np.unravel_index(block.argmax(), block.shape)
            records.append(
                dict(
                    video_a=a.video_id,
                    video_b=b.video_id,
                    split_a=a.split,
                    split_b=b.split,
                    category_a=a.category,
                    category_b=b.category,
                    group_a=a.original_group,
                    group_b=b.original_group,
                    cosine=float(block.max()),
                    thumb_a=int(first),
                    thumb_b=int(second),
                )
            )
    frame = pd.DataFrame(records).sort_values(
        ["cosine", "video_a", "video_b"], ascending=[False, True, True]
    )
    frame.to_csv(folder / "near_duplicates_embeddings_all_pairs.csv", index=False)
    frame.head(100).to_csv(folder / "near_duplicates_embeddings_candidates.csv", index=False)
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image

    pairs = [
        ("v_Biking_g05_c07", "v_Biking_g11_c02"),
        ("v_HorseRiding_g23_c05", "v_HorseRiding_g24_c05"),
        ("v_Rowing_g03_c04", "v_Rowing_g17_c01"),
    ]
    fig, axes = plt.subplots(3, 2, figsize=(10, 8.4))
    for row_axes, pair in zip(axes, pairs):
        for axis, video in zip(row_axes, pair):
            item = meta.loc[meta.video_id.eq(video)].iloc[0]
            with Image.open(path / "reports/documentos/assets/thumbs" / (video + "_first.jpg")) as picture:
                axis.imshow(picture)
            axis.set_title(video + " | " + item.split, fontsize=11)
            axis.axis("off")
    fig.tight_layout()
    fig.savefig(path / "reports/documentos/assets/figures/semantic_events.png", dpi=170)
    plt.close(fig)
    reviewed = [
        dict(
            groups=["Biking_g05", "Biking_g11"],
            status="visually_near_identical",
            reason="Two previously documented near-identical frame pairs.",
        ),
        dict(
            groups=["HorseRiding_g23", "HorseRiding_g24"],
            status="probable_shared_event_or_source",
            reason="White horse, rider clothing and beach visually consistent; not proof of identical files.",
        ),
        dict(
            groups=["Rowing_g03", "Rowing_g17"],
            status="possible_shared_broadcast_or_event",
            reason="Broadcast logo and regatta views resemble each other; logo alone does not identify an event.",
        ),
        dict(
            groups=["Biking_g06", "Biking_g12"],
            status="unresolved_candidate",
            reason="High embedding cosine; no independent provenance confirmation.",
        ),
        dict(
            groups=["Biking_g15", "Biking_g17"],
            status="unresolved_candidate",
            reason="High embedding cosine; no independent provenance confirmation.",
        ),
        dict(
            groups=["HorseRiding_g10", "HorseRiding_g11"],
            status="conservative_prior_candidate",
            reason="Already included in the previous conservative sensitivity.",
        ),
    ]
    write_json(
        folder / "semantic_review.json",
        dict(
            reviewer="No independent human review",
            encoder="Frozen MobileNetV3 Large IMAGENET1K_V2; 960-dimensional average-pooled features",
            sampling="First and middle thumbnail per clip; maximum of four cross-thumbnail cosines",
            cross_split_video_pairs=len(frame),
            thumbnails=len(files),
            automatic_rule="Ranking for inspection, not a validated duplicate detector; no universal cosine cutoff.",
            reviewed=reviewed,
            operational_conservative_group_links=[
                ["HorseRiding_g23", "HorseRiding_g24"],
                ["Rowing_g03", "Rowing_g17"],
            ],
            limitation="Thumbnails and embeddings do not prove event identity or absence of other dependencies. "
            "Sensitivity exclusions are conservative and post hoc. Historical test is not blind.",
        ),
    )
    print("Cribado semántico:", len(frame), "parejas", flush=True)


def main():
    """Ejecuta los cuatro análisis y guarda las huellas de sus archivos."""
    path, _ = load_run("full-v2")
    folder = path / "reports/post_audit"
    folder.mkdir(exist_ok=True)
    retrieval_variants(path, folder)
    classifier_uncertainty(path, folder)
    transfer_diagnostics(path, folder)
    semantic_audit(path, folder)
    write_json(
        folder / "analysis_manifest.json",
        dict(
            files={
                p.name: digest_file(p)
                for p in folder.iterdir()
                if p.is_file() and p.name != "analysis_manifest.json"
            },
            historical_models_changed=False,
            human_evaluation="pending",
            external_test="pending",
        ),
    )


if __name__ == "__main__":
    main()
