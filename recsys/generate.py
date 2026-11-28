"""Génère le jeu de données synthétique : python -m recsys.generate"""
import argparse

from .generator import generate_dataset, save_dataset

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--users", type=int, default=3000)
    ap.add_argument("--items", type=int, default=1500)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="data")
    ap.add_argument("--format", default="auto", choices=["auto", "parquet", "csv"])
    a = ap.parse_args()
    ratings, movies = generate_dataset(a.users, a.items, seed=a.seed)
    print(f"{len(ratings):,} notes -> {save_dataset(ratings, movies, a.out, a.format)}")
