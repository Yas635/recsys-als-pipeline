"""Moteur NumPy : mêmes étapes que le moteur Spark, sans Java (tests, CI, petits volumes)."""
import time

import numpy as np
import pandas as pd

from .als import ImplicitALS
from .baselines import popularity_recommend, random_recommend
from .common import GRID, ITERATIONS, K, MIN_RATING, best_config, segment_metrics, write_outputs
from .data import Index, load_ratings, temporal_split
from .metrics import ranking_metrics


def _relevant(idx: Index, df: pd.DataFrame) -> dict:
    pos = df[df["rating"] >= MIN_RATING]
    u, i = idx.encode(pos)
    relevant = {}
    for a, b in zip(u, i):
        relevant.setdefault(int(a), set()).add(int(b))
    return relevant


def _evaluate(recs_by_user: dict, relevant: dict, n_items: int) -> dict:
    return ranking_metrics(recs_by_user, relevant, n_items, K)


def run(data_path, out_dir, tune=True, config=None, iterations=ITERATIONS):
    t_start = time.time()
    df = temporal_split(load_ratings(data_path))
    idx = Index(df)
    n_items = len(idx.items)
    train, val, test = (df[df.split == s] for s in ("train", "val", "test"))
    pos = lambda d: idx.matrix(d[d.rating >= MIN_RATING])  # noqa: E731

    # --- 1) Réglage des hyperparamètres sur la validation (jamais sur le test) -----------
    tuning = []
    if tune and config is None:
        seen, truth = idx.matrix(train), _relevant(idx, val)
        users = np.array(sorted(truth))
        for cfg in GRID:
            model = ImplicitALS(iterations=iterations, **cfg).fit(pos(train))
            top, _ = model.recommend(seen, K, users)
            m = _evaluate({int(u): list(r) for u, r in zip(users, top)}, truth, n_items)
            tuning.append({**cfg, **m})
        config = best_config(tuning)
    config = config or {"rank": 16, "reg": 2.0, "alpha": 10.0}

    # --- 2) Évaluation finale sur le test (entraînement = train + val) -------------------
    fit_df = pd.concat([train, val])
    seen, truth = idx.matrix(fit_df), _relevant(idx, test)
    users = np.array(sorted(truth))
    model = ImplicitALS(iterations=iterations, **config).fit(pos(fit_df))
    top, _ = model.recommend(seen, K, users)
    als_recs = {int(u): list(r) for u, r in zip(users, top)}
    pop_recs = {int(u): list(r) for u, r in zip(users, popularity_recommend(pos(fit_df), seen, users, K))}
    rnd_recs = {int(u): list(r) for u, r in zip(users, random_recommend(seen, users, K))}
    results = {
        "als": _evaluate(als_recs, truth, n_items),
        "popularity": _evaluate(pop_recs, truth, n_items),
        "random": _evaluate(rnd_recs, truth, n_items),
    }

    # Analyse par niveau d'activité : l'ALS profite-t-il d'un historique plus long ?
    n_train = {int(u): int(c) for u, c in enumerate(np.asarray(seen.sum(axis=1)).ravel())}
    segments = segment_metrics(n_train, als_recs, pop_recs, truth, n_items)

    # --- 3) Modèle de production : entraîné sur toutes les données ---------------------------
    all_seen = idx.matrix(df)
    final = ImplicitALS(iterations=iterations, **config).fit(pos(df))
    top, score = final.recommend(all_seen, K)
    rows = [(int(idx.users[u]), r + 1, int(idx.items[top[u, r]]), float(score[u, r]))
            for u in range(top.shape[0]) for r in range(K)]
    recs = pd.DataFrame(rows, columns=["userId", "rank", "movieId", "score"])
    counts = np.asarray(pos(df).sum(axis=0)).ravel()
    order = np.argsort(-counts)[:100]
    popular = pd.DataFrame({"movieId": idx.items[order], "n_likes": counts[order].astype(int)})

    metrics = {
        "engine": "numpy",
        "n_users": int(len(idx.users)), "n_items": int(n_items), "n_ratings": int(len(df)),
        "split_sizes": df["split"].value_counts().to_dict(),
        "config": config, "tuning": tuning, "test": results, "segments": segments,
        "k": K, "min_rating": MIN_RATING, "seconds": round(time.time() - t_start, 1),
    }
    write_outputs(out_dir, metrics, recs, idx.items, final.item_factors_, popular)
    return metrics
