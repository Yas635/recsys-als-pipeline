"""Métriques de classement (top-N). Pertinence binaire : un film est pertinent s'il est aimé
dans la période de test."""
import numpy as np


def ranking_metrics(recommended: dict, relevant: dict, n_items: int, k: int = 10) -> dict:
    """recommended : {user: [items classés]} ; relevant : {user: set(items pertinents)}.
    Seuls les utilisateurs ayant au moins un film pertinent sont évalués."""
    precisions, recalls, ndcgs, aps, hits = [], [], [], [], []
    discounts = 1.0 / np.log2(np.arange(2, k + 2))
    all_recommended = set()
    for user, rel in relevant.items():
        if not rel or user not in recommended:
            continue
        rec = list(recommended[user])[:k]
        all_recommended.update(rec)
        hit = np.array([1.0 if item in rel else 0.0 for item in rec])
        n_hit = hit.sum()
        precisions.append(n_hit / k)
        recalls.append(n_hit / len(rel))
        hits.append(1.0 if n_hit > 0 else 0.0)
        dcg = float((hit * discounts[:len(hit)]).sum())
        idcg = float(discounts[:min(len(rel), k)].sum())
        ndcgs.append(dcg / idcg)
        cum = np.cumsum(hit)
        aps.append(float((cum / np.arange(1, len(hit) + 1) * hit).sum() / min(len(rel), k)))
    return {
        f"precision@{k}": round(float(np.mean(precisions)), 4),
        f"recall@{k}": round(float(np.mean(recalls)), 4),
        f"ndcg@{k}": round(float(np.mean(ndcgs)), 4),
        f"map@{k}": round(float(np.mean(aps)), 4),
        f"hit_rate@{k}": round(float(np.mean(hits)), 4),
        "catalog_coverage": round(len(all_recommended) / n_items, 4),
        "n_users_evaluated": len(precisions),
    }
