"""Puntuación transparente de una revisión visual; no equivale a un estudio de usuarios."""

import json
import numpy as np
import pandas as pd
from .settings import load_run, write_json


def dcg(relevance):
    """Ganancia acumulada descontada de una lista de relevancias en su orden."""
    # DCG: suma de (2^relevancia − 1) / log2(posición + 1); las primeras posiciones pesan más.
    values = np.asarray(relevance, dtype=float)
    return float(((2**values - 1) / np.log2(np.arange(len(values)) + 2)).sum())


def ndcg(relevance, pooled_relevance, k=10):
    """DCG normalizado entre 0 y 1 respecto al mejor orden posible de los candidatos revisados."""
    # El ideal ordena de mayor a menor las relevancias de todos los candidatos revisados.
    ideal = dcg(sorted(pooled_relevance, reverse=True)[:k])
    return dcg(list(relevance)[:k]) / ideal if ideal else 0.0


def score_judgments(run_id="full-v2"):
    """Puntúa las valoraciones 0, 1 o 2 de la revisión visual y guarda su resumen."""
    path, _ = load_run(run_id)
    file = path / "qualitative/judgments.csv"
    if not file.exists():
        return dict(
            run_id=run_id,
            status="pending",
            limitation="No independent human ratings have been collected.",
        )
    data = pd.read_csv(file)
    template = pd.read_csv(path / "qualitative/judgments_template.csv")
    # Las valoraciones deben cubrir exactamente los candidatos de la plantilla, sin repetir.
    keys = ["query_id", "candidate_id", "method", "rank"]
    if data[keys].duplicated().any() or set(map(tuple, data[keys].to_numpy())) != set(
        map(tuple, template[keys].to_numpy())
    ):
        raise ValueError("Las valoraciones no corresponden al conjunto de candidatos prefijado")
    if data.relevance.isna().any() or not data.relevance.isin([0, 1, 2]).all():
        raise ValueError("Cada candidato requiere una valoración 0, 1 o 2")
    if (data.groupby(["query_id", "candidate_id"]).relevance.nunique() > 1).any():
        raise ValueError(
            "Un mismo candidato recibe valoraciones incompatibles para la misma consulta"
        )
    rows = []
    protocol = json.loads((path / "qualitative/protocol.json").read_text(encoding="utf-8"))
    for query in protocol["queries"]:
        candidates = data.loc[data.query_id == query]
        # Conjunto común de candidatos de los tres métodos para calcular el nDCG ideal.
        pool = candidates.drop_duplicates("candidate_id").relevance.tolist()
        for method in protocol["methods"]:
            part = candidates.loc[candidates.method == method].sort_values("rank")
            values = part.relevance.to_numpy()
            rows.append(
                dict(
                    query_id=query,
                    method=method,
                    n_candidates=len(values),
                    ndcg_at_10=ndcg(values, pool),
                    # Estricta: sólo cuenta el 2; aceptable: cuenta el 1 y el 2.
                    strict_precision_at_10=float((values == 2).sum() / 10),
                    acceptable_precision_at_10=float((values >= 1).sum() / 10),
                )
            )
    result = pd.DataFrame(rows)
    result.to_csv(path / "qualitative/per_query_scores.csv", index=False)
    summary = (
        result.groupby("method")[
            ["ndcg_at_10", "strict_precision_at_10", "acceptable_precision_at_10"]
        ]
        .mean()
        .to_dict(orient="index")
    )
    report = dict(
        run_id=run_id,
        status="complete",
        n_queries=len(protocol["queries"]),
        n_judgments=len(data),
        assessor="Visual inspection; not independent human ratings",
        blinding=False,
        methods=summary,
        ideal_ranking="Top 10 graded candidates from the union of all audited methods, not the entire catalogue",
        limitations=[
            "Stills do not show full temporal behaviour",
            "Method names and file categories are visible to the assessor",
            "Exploratory subjective audit, not an independent user study or unbiased estimate of user satisfaction",
        ],
    )
    write_json(path / "qualitative/summary.json", report)
    return report
