"""Éléments communs aux moteurs NumPy et Spark : grille d'hyperparamètres, sorties."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

K = 10
MIN_RATING = 4.0          # une note >= 4 compte comme « film aimé »
ITERATIONS = 10
GRID = [
    {"rank": r, "reg": g, "alpha": a}
    for r in (8, 16, 32)
    for g in (0.5, 2.0)
    for a in (5.0, 10.0, 20.0)
]


def best_config(tuning: list[dict], metric: str = "ndcg@10") -> dict:
    best = max(tuning, key=lambda row: row[metric])
    return {k: best[k] for k in ("rank", "reg", "alpha")}


def write_outputs(out_dir, metrics: dict, recs: pd.DataFrame, item_ids, item_factors, popular: pd.DataFrame):
    """recs : userId, rank, movieId, score. Écrit les fichiers lus par l'API."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    recs.to_csv(out / "recommendations.csv", index=False)
    popular.to_csv(out / "popular_items.csv", index=False)
    np.savez_compressed(out / "item_factors.npz", item_ids=np.asarray(item_ids), factors=np.asarray(item_factors))
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")


def segment_metrics(n_train: dict, als_recs: dict, pop_recs: dict, truth: dict, n_items: int) -> dict:
    """NDCG@10 de l'ALS et de la popularité par tiers d'activité (nombre de notes en entraînement)."""
    from .metrics import ranking_metrics

    users = sorted(truth)
    counts = np.array([n_train.get(u, 0) for u in users])
    q1, q2 = np.quantile(counts, [1 / 3, 2 / 3])
    groups = {
        "peu_actifs": [u for u, c in zip(users, counts) if c <= q1],
        "actifs": [u for u, c in zip(users, counts) if q1 < c <= q2],
        "tres_actifs": [u for u, c in zip(users, counts) if c > q2],
    }
    out = {}
    for name, keep in groups.items():
        sub_truth = {u: truth[u] for u in keep}
        out[name] = {
            "n_users": len(keep),
            "als_ndcg@10": ranking_metrics({u: als_recs[u] for u in keep}, sub_truth, n_items, K)["ndcg@10"],
            "popularity_ndcg@10": ranking_metrics({u: pop_recs[u] for u in keep}, sub_truth, n_items, K)["ndcg@10"],
        }
    return out
