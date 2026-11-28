"""ALS à feedback implicite (Hu, Koren & Volinsky, 2008), implémentation de référence en NumPy.

Pour chaque utilisateur u on résout, avec Y la matrice des facteurs des films :
    x_u = (YᵀY + α·Σ_{i∈P_u} y_i y_iᵀ + λ·n_u·I)⁻¹ · (1 + α)·Σ_{i∈P_u} y_i
où P_u est l'ensemble des films aimés par u et n_u leur nombre (régularisation pondérée,
comme dans Spark MLlib). On alterne ensuite avec le rôle des films.

Cette version sert de référence lisible, de base de tests et de moteur sans Java ;
la version distribuée (Spark MLlib) est dans `spark_als.py`.
"""
import numpy as np
import scipy.sparse as sp


class ImplicitALS:
    def __init__(self, rank=32, reg=0.05, alpha=20.0, iterations=10, seed=42):
        self.rank, self.reg, self.alpha, self.iterations, self.seed = rank, reg, alpha, iterations, seed

    def fit(self, interactions: sp.csr_matrix) -> "ImplicitALS":
        rng = np.random.default_rng(self.seed)
        n_users, n_items = interactions.shape
        self.user_factors_ = rng.normal(0, 0.1, (n_users, self.rank))
        self.item_factors_ = rng.normal(0, 0.1, (n_items, self.rank))
        by_user, by_item = interactions.tocsr(), interactions.T.tocsr()
        for _ in range(self.iterations):
            self.user_factors_ = self._solve(by_user, self.item_factors_)
            self.item_factors_ = self._solve(by_item, self.user_factors_)
        return self

    def _solve(self, mat: sp.csr_matrix, fixed: np.ndarray) -> np.ndarray:
        k = self.rank
        gram = fixed.T @ fixed
        out = np.zeros((mat.shape[0], k))
        eye = np.eye(k)
        for row in range(mat.shape[0]):
            start, end = mat.indptr[row], mat.indptr[row + 1]
            n = end - start
            if n == 0:
                continue
            Y = fixed[mat.indices[start:end]]
            A = gram + self.alpha * (Y.T @ Y) + self.reg * n * eye
            b = (1.0 + self.alpha) * Y.sum(axis=0)
            out[row] = np.linalg.solve(A, b)
        return out

    def recommend(self, seen: sp.csr_matrix, k=10, user_indices=None, chunk=1000):
        """Top-k films par utilisateur, en excluant ceux déjà vus. Retourne (indices, scores)."""
        users = np.arange(seen.shape[0]) if user_indices is None else np.asarray(user_indices)
        top_idx = np.zeros((len(users), k), dtype=int)
        top_score = np.zeros((len(users), k))
        for s in range(0, len(users), chunk):
            block = users[s:s + chunk]
            scores = self.user_factors_[block] @ self.item_factors_.T
            rows, cols = seen[block].nonzero()
            scores[rows, cols] = -np.inf
            part = np.argpartition(-scores, k - 1, axis=1)[:, :k]
            part_scores = np.take_along_axis(scores, part, axis=1)
            order = np.argsort(-part_scores, axis=1)
            top_idx[s:s + len(block)] = np.take_along_axis(part, order, axis=1)
            top_score[s:s + len(block)] = np.take_along_axis(part_scores, order, axis=1)
        return top_idx, top_score

    def similar_items(self, item_index: int, k=10):
        """Films les plus proches (similarité cosinus des facteurs)."""
        F = self.item_factors_
        norms = np.linalg.norm(F, axis=1) + 1e-12
        sims = (F @ F[item_index]) / (norms * norms[item_index])
        sims[item_index] = -np.inf
        top = np.argsort(-sims)[:k]
        return top, sims[top]
