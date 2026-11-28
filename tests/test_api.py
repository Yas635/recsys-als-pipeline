"""Tests de l'API. Ignorés si FastAPI / httpx ne sont pas installés."""
import importlib
import os
import sys
from pathlib import Path

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fastapi.testclient import TestClient  # noqa: E402

from recsys.generator import generate_dataset  # noqa: E402
from recsys.numpy_runner import run  # noqa: E402


@pytest.fixture()
def client(tmp_path):
    ratings, movies = generate_dataset(n_users=200, n_items=150, seed=5, mean_ratings=40)
    ratings.to_csv(tmp_path / "ratings.csv", index=False)
    movies.to_csv(tmp_path / "movies.csv", index=False)
    run(tmp_path / "ratings.csv", tmp_path / "out", tune=False)
    os.environ["RESULTS_DIR"], os.environ["DATA_DIR"] = str(tmp_path / "out"), str(tmp_path)
    import api.main as main
    importlib.reload(main)
    return TestClient(main.app)


def test_known_user_gets_personalised_recommendations(client):
    r = client.get("/recommendations/1", params={"k": 5}).json()
    assert r["personalized"] is True and len(r["items"]) == 5 and "title" in r["items"][0]


def test_unknown_user_falls_back_to_popular(client):
    r = client.get("/recommendations/987654").json()
    assert r["personalized"] is False and len(r["items"]) == 10


def test_similar_and_popular_and_errors(client):
    movie = client.get("/recommendations/1").json()["items"][0]["movie_id"]
    assert len(client.get(f"/similar/{movie}", params={"k": 3}).json()["similar"]) == 3
    assert client.get("/similar/-5").status_code == 404
    assert client.get("/popular", params={"k": 4}).json()["items"].__len__() == 4
    assert client.get("/recommendations/1", params={"k": 50}).status_code == 422
