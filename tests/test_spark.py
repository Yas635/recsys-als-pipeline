"""Vérifie le moteur Spark sur un petit jeu de données. Ignoré si PySpark n'est pas installé."""
import sys
from pathlib import Path

import pandas as pd
import pytest

pytest.importorskip("pyspark")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from recsys.generator import generate_dataset  # noqa: E402


def test_spark_engine_produces_valid_recommendations(tmp_path):
    from recsys.spark_als import run

    ratings, movies = generate_dataset(n_users=300, n_items=200, seed=3, mean_ratings=50)
    ratings.to_csv(tmp_path / "ratings.csv", index=False)
    metrics = run(tmp_path / "ratings.csv", tmp_path / "out", tune=False,
                  config={"rank": 8, "reg": 1.0, "alpha": 10.0}, iterations=5, master="local[2]")
    assert metrics["engine"] == "spark" and metrics["test"]["als"]["ndcg@10"] > 0

    recs = pd.read_csv(tmp_path / "out" / "recommendations.csv")
    assert recs.groupby("userId").size().eq(10).all()
    seen = set(zip(ratings.userId, ratings.movieId))
    assert not any((u, m) in seen for u, m in zip(recs.userId, recs.movieId))   # rien de déjà vu
