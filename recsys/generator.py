"""Génère des interactions utilisateurs-films **synthétiques** au format MovieLens.

Le format (userId, movieId, rating, timestamp + movies.csv) est identique à celui de MovieLens :
le même code fonctionne donc sur les vrais jeux de données publics (voir le README).

Ce que simule le générateur (pour que l'évaluation ressemble au monde réel) :
- des goûts latents par utilisateur et par film (la structure que l'ALS doit retrouver) ;
- une popularité en « longue traîne » : quelques films concentrent la plupart des notes ;
- un biais de sélection : on note surtout les films qu'on a des chances d'aimer ;
- un nombre de notes très variable selon les utilisateurs ;
- une chronologie par utilisateur (pour un découpage temporel train / validation / test).
"""
import numpy as np
import pandas as pd

GENRES = ["Action", "Comedy", "Drama", "Sci-Fi", "Romance", "Thriller"]


def generate_dataset(n_users=3000, n_items=1500, n_factors=8, seed=42, mean_ratings=70):
    rng = np.random.default_rng(seed)
    U = rng.normal(size=(n_users, n_factors))
    V = rng.normal(size=(n_items, n_factors))
    popularity = 1.0 / (rng.permutation(n_items) + 1) ** 0.7        # longue traîne
    popularity /= popularity.sum()

    counts = np.clip(rng.lognormal(np.log(mean_ratings * 0.7), 0.8, n_users), 12, 600).astype(int)
    counts = np.minimum(counts, n_items // 2)

    rows = []
    t0 = pd.Timestamp("2022-01-01").value // 10**9
    span = 2 * 365 * 24 * 3600
    for u in range(n_users):
        affinity = U[u] @ V.T / np.sqrt(n_factors)                   # écart-type ~ 1
        p = popularity * np.exp(0.9 * affinity)                       # on note ce qu'on a des chances d'aimer
        p /= p.sum()
        items = rng.choice(n_items, size=counts[u], replace=False, p=p)
        rating = 3.2 + 0.9 * affinity[items] + rng.normal(0, 0.5, len(items))
        rating = np.clip(np.round(rating * 2) / 2, 0.5, 5.0)
        ts = np.sort(rng.integers(t0, t0 + span, len(items)))
        rng.shuffle(items)                                            # l'ordre dans le temps est indépendant
        rows.append(pd.DataFrame({"userId": u + 1, "movieId": items + 1, "rating": rating, "timestamp": ts}))
    ratings = pd.concat(rows, ignore_index=True)

    genre = np.array(GENRES)[np.argmax(V[:, :len(GENRES)], axis=1)]
    movies = pd.DataFrame({
        "movieId": np.arange(1, n_items + 1),
        "title": [f"Film {i:04d}" for i in range(1, n_items + 1)],
        "genres": genre,
    })
    return ratings, movies


def save_dataset(ratings, movies, out_dir, fmt="auto"):
    from pathlib import Path

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    if fmt == "auto":
        try:
            import pyarrow  # noqa: F401
            fmt = "parquet"
        except ImportError:
            fmt = "csv"
    if fmt == "parquet":
        ratings.to_parquet(out / "ratings.parquet", index=False)
        path = out / "ratings.parquet"
    else:
        ratings.to_csv(out / "ratings.csv", index=False)
        path = out / "ratings.csv"
    movies.to_csv(out / "movies.csv", index=False)
    return path
