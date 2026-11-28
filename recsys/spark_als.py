"""Moteur PySpark : découpage temporel, ALS (MLlib) distribué, évaluation et recommandations.

Même démarche que `numpy_runner.py`, avec Spark pour la partie volumineuse :
- découpage chronologique par utilisateur avec des fonctions de fenêtre ;
- entraînement de `pyspark.ml.recommendation.ALS` (feedback implicite) ;
- recommandations pour tous les utilisateurs, avec exclusion des films déjà vus (anti-jointure).
Les métriques sont calculées à partir des seuls top-10 collectés sur le driver.
"""
import time

import numpy as np
import pandas as pd

from .common import GRID, ITERATIONS, K, MIN_RATING, best_config, segment_metrics, write_outputs
from .data import MIN_INTERACTIONS, TRAIN_FRAC, VAL_FRAC
from .metrics import ranking_metrics

SEEN_CAP = 500   # nombre maximal de films déjà vus qu'on sait écarter (voir le README)


def build_spark(master="local[*]"):
    from pyspark.sql import SparkSession

    return (
        SparkSession.builder.appName("recsys-als").master(master)
        .config("spark.sql.shuffle.partitions", "16")
        .config("spark.sql.execution.arrow.pyspark.enabled", "true")
        .getOrCreate()
    )


def _split(spark, data_path):
    from pyspark.sql import Window
    from pyspark.sql import functions as F

    path = str(data_path)
    raw = spark.read.parquet(path) if path.endswith(".parquet") else spark.read.csv(path, header=True, inferSchema=True)
    df = raw.select(
        F.col("userId").cast("int"), F.col("movieId").cast("int"),
        F.col("rating").cast("double"), F.col("timestamp").cast("long"),
    ).dropna()
    by_user = Window.partitionBy("userId")
    chrono = Window.partitionBy("userId").orderBy("timestamp", "movieId")
    df = (
        df.withColumn("n", F.count("*").over(by_user))
        .filter(F.col("n") >= MIN_INTERACTIONS)
        .withColumn("frac", (F.row_number().over(chrono) - 1) / F.col("n"))
        .withColumn("split", F.when(F.col("frac") < TRAIN_FRAC, "train")
                    .when(F.col("frac") < TRAIN_FRAC + VAL_FRAC, "val").otherwise("test"))
        .drop("n", "frac")
    )
    return df.cache()


def _fit(positives, cfg, iterations):
    from pyspark.ml.recommendation import ALS
    from pyspark.sql import functions as F

    als = ALS(
        userCol="userId", itemCol="movieId", ratingCol="rating", implicitPrefs=True,
        rank=int(cfg["rank"]), regParam=float(cfg["reg"]), alpha=float(cfg["alpha"]),
        maxIter=iterations, seed=42, coldStartStrategy="drop",
    )
    return als.fit(positives.select("userId", "movieId", F.lit(1.0).alias("rating")))


def _top_k(recs, seen, k):
    """recs : userId, movieId, score -> retire les films déjà vus puis garde les k meilleurs."""
    from pyspark.sql import Window
    from pyspark.sql import functions as F

    rank_window = Window.partitionBy("userId").orderBy(F.col("score").desc())
    kept = recs.join(seen.select("userId", "movieId").distinct(), ["userId", "movieId"], "left_anti")
    return kept.withColumn("rank", F.row_number().over(rank_window)).filter(F.col("rank") <= k)


def _als_recs(model, users, seen, k):
    from pyspark.sql import functions as F

    max_seen = seen.groupBy("userId").count().agg(F.max("count")).first()[0] or 0
    n = k + min(int(max_seen), SEEN_CAP)
    raw = model.recommendForUserSubset(users.select("userId"), n)
    exploded = raw.select("userId", F.explode("recommendations").alias("r")).select(
        "userId", F.col("r.movieId").alias("movieId"), F.col("r.rating").alias("score"))
    return _top_k(exploded, seen, k)


def _popularity_recs(positives, users, seen, k):
    from pyspark.sql import functions as F

    max_seen = seen.groupBy("userId").count().agg(F.max("count")).first()[0] or 0
    popular = (positives.groupBy("movieId").count().withColumnRenamed("count", "score")
               .orderBy(F.col("score").desc()).limit(k + min(int(max_seen), SEEN_CAP)))
    return _top_k(users.select("userId").crossJoin(popular), seen, k)


def _to_dict(recs):
    pdf = recs.toPandas().sort_values(["userId", "rank"])
    return pdf.groupby("userId")["movieId"].apply(list).to_dict()


def _truth(df):
    pdf = df.filter(f"rating >= {MIN_RATING}").select("userId", "movieId").toPandas()
    return pdf.groupby("userId")["movieId"].apply(set).to_dict()


def run(data_path, out_dir, tune=True, config=None, iterations=ITERATIONS, master="local[*]"):
    from pyspark.sql import functions as F

    t_start = time.time()
    spark = build_spark(master)
    df = _split(spark, data_path)
    n_items = df.select("movieId").distinct().count()
    train, val, test = (df.filter(F.col("split") == s) for s in ("train", "val", "test"))
    positives = lambda d: d.filter(F.col("rating") >= MIN_RATING)  # noqa: E731

    # --- 1) Réglage sur la validation -------------------------------------------------------
    tuning = []
    if tune and config is None:
        truth = _truth(val)
        users = spark.createDataFrame(pd.DataFrame({"userId": sorted(truth)}))
        for cfg in GRID:
            model = _fit(positives(train), cfg, iterations)
            rec = _to_dict(_als_recs(model, users, train, K))
            tuning.append({**cfg, **ranking_metrics(rec, truth, n_items, K)})
        config = best_config(tuning)
    config = config or {"rank": 16, "reg": 2.0, "alpha": 10.0}

    # --- 2) Évaluation sur le test (entraînement = train + val) ------------------------------------
    fit_df = df.filter(F.col("split").isin("train", "val"))
    truth = _truth(test)
    users = spark.createDataFrame(pd.DataFrame({"userId": sorted(truth)}))
    model = _fit(positives(fit_df), config, iterations)
    als_recs = _to_dict(_als_recs(model, users, fit_df, K))
    pop_recs = _to_dict(_popularity_recs(positives(fit_df), users, fit_df, K))
    results = {
        "als": ranking_metrics(als_recs, truth, n_items, K),
        "popularity": ranking_metrics(pop_recs, truth, n_items, K),
    }
    n_train = fit_df.groupBy("userId").count().toPandas().set_index("userId")["count"].to_dict()
    segments = segment_metrics(n_train, als_recs, pop_recs, truth, n_items)

    # --- 3) Modèle de production : toutes les données -------------------------------------------
    all_users = df.select("userId").distinct()
    final = _fit(positives(df), config, iterations)
    recs = _als_recs(final, all_users, df, K).select("userId", "rank", "movieId", "score").toPandas()
    recs = recs.sort_values(["userId", "rank"]).reset_index(drop=True)
    factors = final.itemFactors.toPandas()
    item_ids = factors["id"].to_numpy()
    item_factors = np.vstack(factors["features"].to_numpy())
    popular = (positives(df).groupBy("movieId").count().withColumnRenamed("count", "n_likes")
               .orderBy(F.col("n_likes").desc()).limit(100).toPandas())

    sizes = {r["split"]: r["count"] for r in df.groupBy("split").count().collect()}
    metrics = {
        "engine": "spark", "n_users": all_users.count(), "n_items": int(n_items), "n_ratings": df.count(),
        "split_sizes": sizes, "config": config, "tuning": tuning, "test": results, "segments": segments,
        "k": K, "min_rating": MIN_RATING, "seconds": round(time.time() - t_start, 1),
    }
    write_outputs(out_dir, metrics, recs, item_ids, item_factors, popular)
    spark.stop()
    return metrics
