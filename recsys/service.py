"""Logique de l'API (sans FastAPI, donc testable seule)."""
from pathlib import Path

import numpy as np
import pandas as pd


class RecommendationService:
    def __init__(self, results_dir="results", data_dir="data"):
        results, data = Path(results_dir), Path(data_dir)
        self.recs = {}
        if (results / "recommendations.csv").exists():
            df = pd.read_csv(results / "recommendations.csv").sort_values(["userId", "rank"])
            self.recs = {int(u): list(zip(g["movieId"].astype(int), g["score"])) for u, g in df.groupby("userId")}
        self.popular = (pd.read_csv(results / "popular_items.csv")
                        if (results / "popular_items.csv").exists() else pd.DataFrame(columns=["movieId", "n_likes"]))
        self.item_ids, self.factors = np.array([], dtype=int), np.zeros((0, 1))
        if (results / "item_factors.npz").exists():
            npz = np.load(results / "item_factors.npz")
            self.item_ids = npz["item_ids"].astype(int)
            f = npz["factors"]
            self.factors = f / (np.linalg.norm(f, axis=1, keepdims=True) + 1e-12)
        self.item_pos = {int(i): p for p, i in enumerate(self.item_ids)}
        self.movies = {}
        if (data / "movies.csv").exists():
            m = pd.read_csv(data / "movies.csv")
            self.movies = {int(r.movieId): {"title": r.title, "genres": r.genres} for r in m.itertuples()}

    @property
    def ready(self) -> bool:
        return bool(self.recs)

    def _item(self, movie_id: int, **extra) -> dict:
        return {"movie_id": int(movie_id), **self.movies.get(int(movie_id), {}), **extra}

    def recommend(self, user_id: int, k: int = 10) -> dict:
        if user_id in self.recs:
            items = [self._item(m, score=round(float(s), 4)) for m, s in self.recs[user_id][:k]]
            return {"user_id": user_id, "personalized": True, "items": items}
        # Utilisateur inconnu (démarrage à froid) : on retombe sur les films les plus populaires
        items = [self._item(m, n_likes=int(n)) for m, n in self.popular.head(k)[["movieId", "n_likes"]].to_numpy()]
        return {"user_id": user_id, "personalized": False, "items": items}

    def similar(self, movie_id: int, k: int = 10) -> list[dict] | None:
        if movie_id not in self.item_pos:
            return None
        sims = self.factors @ self.factors[self.item_pos[movie_id]]
        sims[self.item_pos[movie_id]] = -np.inf
        top = np.argsort(-sims)[:k]
        return [self._item(self.item_ids[i], similarity=round(float(sims[i]), 4)) for i in top]

    def top_popular(self, k: int = 10) -> list[dict]:
        return [self._item(m, n_likes=int(n)) for m, n in self.popular.head(k)[["movieId", "n_likes"]].to_numpy()]
