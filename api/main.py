"""API FastAPI : recommandations personnalisées et films similaires.

Lancement : uvicorn api.main:app --reload   puis http://127.0.0.1:8000/docs
"""
import os

from fastapi import FastAPI, HTTPException, Query

from recsys.service import RecommendationService

app = FastAPI(
    title="Recommender API",
    description="Recommandations par filtrage collaboratif (ALS) calculées avec PySpark.",
    version="0.1.0",
)
service = RecommendationService(os.environ.get("RESULTS_DIR", "results"), os.environ.get("DATA_DIR", "data"))


@app.get("/health")
def health():
    return {"status": "ok", "users_with_recommendations": len(service.recs)}


@app.get("/recommendations/{user_id}")
def recommendations(user_id: int, k: int = Query(10, ge=1, le=10)):
    """Top-k personnalisé ; pour un utilisateur inconnu, retourne les films populaires (`personalized: false`)."""
    return service.recommend(user_id, k)


@app.get("/similar/{movie_id}")
def similar(movie_id: int, k: int = Query(10, ge=1, le=50)):
    items = service.similar(movie_id, k)
    if items is None:
        raise HTTPException(status_code=404, detail="Film inconnu")
    return {"movie_id": movie_id, "similar": items}


@app.get("/popular")
def popular(k: int = Query(10, ge=1, le=100)):
    return {"items": service.top_popular(k)}
