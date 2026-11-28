import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from recsys.als import ImplicitALS  # noqa: E402
from recsys.data import Index, temporal_split  # noqa: E402
from recsys.generator import generate_dataset  # noqa: E402
from recsys.metrics import ranking_metrics  # noqa: E402
from recsys.numpy_runner import run  # noqa: E402
from recsys.service import RecommendationService  # noqa: E402


def test_metrics_match_hand_computed_values():
    m = ranking_metrics({1: [1, 2, 3]}, {1: {2, 5}}, n_items=10, k=3)
    assert m["precision@3"] == round(1 / 3, 4)
    assert m["recall@3"] == 0.5
    assert m["ndcg@3"] == round((1 / np.log2(3)) / (1 + 1 / np.log2(3)), 4)   # 0.3869
    assert m["map@3"] == 0.25
    assert m["hit_rate@3"] == 1.0 and m["catalog_coverage"] == 0.3


def test_perfect_ranking_gives_ndcg_one():
    assert ranking_metrics({1: [4, 7]}, {1: {4, 7}}, n_items=10, k=2)["ndcg@2"] == 1.0


def test_generator_is_reproducible_and_movielens_shaped():
    r1, m1 = generate_dataset(n_users=50, n_items=80, seed=1)
    r2, _ = generate_dataset(n_users=50, n_items=80, seed=1)
    pd.testing.assert_frame_equal(r1, r2)
    assert list(r1.columns) == ["userId", "movieId", "rating", "timestamp"]
    assert r1["rating"].between(0.5, 5).all() and list(m1.columns) == ["movieId", "title", "genres"]
    assert not r1.duplicated(["userId", "movieId"]).any()


def test_temporal_split_has_no_leakage():
    ratings, _ = generate_dataset(n_users=80, n_items=120, seed=2)
    df = temporal_split(ratings)
    for _, g in df.groupby("userId"):
        t = {s: g[g.split == s]["timestamp"] for s in ("train", "val", "test")}
        assert t["train"].max() <= t["val"].min() <= t["val"].max() <= t["test"].min()
    share = df["split"].value_counts(normalize=True)
    assert abs(share["train"] - 0.7) < 0.05 and abs(share["test"] - 0.2) < 0.05


def test_als_recovers_block_structure_and_excludes_seen_items():
    # 2 groupes d'utilisateurs, 2 groupes de films : chacun n'aime que « son » groupe
    rng = np.random.default_rng(0)
    n_u, n_i = 60, 40
    rows, cols, held = [], [], {}
    for u in range(n_u):
        block = range(0, 20) if u < 30 else range(20, 40)
        liked = rng.choice(list(block), size=10, replace=False)
        held[u] = int(liked[0])                                  # un film aimé est caché
        rows += [u] * 9
        cols += list(liked[1:])
    train = sp.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(n_u, n_i))
    model = ImplicitALS(rank=4, reg=0.1, alpha=20, iterations=15).fit(train)
    top, _ = model.recommend(train, k=5)
    for u in range(n_u):
        assert not set(top[u]) & set(train[u].indices)           # aucun film déjà vu
    in_block = np.mean([(held[u] in top[u]) for u in range(n_u)])
    assert in_block > 0.5                                         # le film caché est retrouvé
    top2, _ = ImplicitALS(rank=4, reg=0.1, alpha=20, iterations=15).fit(train).recommend(train, k=5)
    assert (top == top2).all()                                    # reproductible (graine fixe)


def test_end_to_end_beats_random_and_writes_outputs():
    ratings, movies = generate_dataset(n_users=400, n_items=300, seed=4, mean_ratings=50)
    with tempfile.TemporaryDirectory() as tmp:
        data = Path(tmp) / "ratings.csv"
        ratings.to_csv(data, index=False)
        movies.to_csv(Path(tmp) / "movies.csv", index=False)
        m = run(data, Path(tmp) / "out", tune=False)
        assert m["test"]["als"]["ndcg@10"] > 3 * m["test"]["random"]["ndcg@10"]
        for name in ("recommendations.csv", "popular_items.csv", "item_factors.npz", "metrics.json"):
            assert (Path(tmp) / "out" / name).exists(), name

        service = RecommendationService(Path(tmp) / "out", tmp)
        assert service.ready
        known = service.recommend(1, 10)
        assert known["personalized"] and len(known["items"]) == 10
        seen = set(ratings[ratings.userId == 1]["movieId"])
        assert not seen & {i["movie_id"] for i in known["items"]}      # exclut ce qui est déjà vu
        cold = service.recommend(99999, 5)
        assert cold["personalized"] is False and len(cold["items"]) == 5
        similar = service.similar(known["items"][0]["movie_id"], 5)
        assert len(similar) == 5 and known["items"][0]["movie_id"] not in {i["movie_id"] for i in similar}
        assert service.similar(-1, 5) is None
