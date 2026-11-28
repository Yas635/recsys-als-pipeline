"""Références de comparaison : sans elles, un score de recommandation ne veut rien dire."""
import numpy as np
import scipy.sparse as sp


def popularity_recommend(train_pos: sp.csr_matrix, seen: sp.csr_matrix, user_indices, k=10):
    """Recommande les films les plus aimés de tous (hors films déjà vus)."""
    pop = np.asarray(train_pos.sum(axis=0)).ravel()
    order = np.argsort(-pop)
    out = np.zeros((len(user_indices), k), dtype=int)
    for r, u in enumerate(user_indices):
        seen_items = set(seen.indices[seen.indptr[u]:seen.indptr[u + 1]])
        picks = []
        for item in order:
            if item not in seen_items:
                picks.append(item)
                if len(picks) == k:
                    break
        out[r] = picks
    return out


def random_recommend(seen: sp.csr_matrix, user_indices, k=10, seed=0):
    rng = np.random.default_rng(seed)
    n_items = seen.shape[1]
    out = np.zeros((len(user_indices), k), dtype=int)
    for r, u in enumerate(user_indices):
        seen_items = set(seen.indices[seen.indptr[u]:seen.indptr[u + 1]])
        picks = []
        while len(picks) < k:
            cand = int(rng.integers(n_items))
            if cand not in seen_items and cand not in picks:
                picks.append(cand)
        out[r] = picks
    return out
