"""Chargement, découpage temporel et construction des matrices d'interactions."""
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

TRAIN_FRAC, VAL_FRAC = 0.7, 0.1      # le reste (20 %) sert de test
MIN_INTERACTIONS = 10                # utilisateurs avec moins de notes : ignorés


def load_ratings(path) -> pd.DataFrame:
    path = str(path)
    df = pd.read_parquet(path) if path.endswith(".parquet") else pd.read_csv(path)
    return df[["userId", "movieId", "rating", "timestamp"]]


def temporal_split(ratings: pd.DataFrame) -> pd.DataFrame:
    """Ajoute `split` (train / val / test) : pour CHAQUE utilisateur, les 70 % de notes les plus
    anciennes sont l'entraînement, les 10 % suivantes la validation et les 20 % les plus récentes
    le test. On prédit donc le futur à partir du passé (pas de fuite d'information)."""
    df = ratings.copy()
    g = df.groupby("userId")
    df["_n"] = g["userId"].transform("size")
    df = df[df["_n"] >= MIN_INTERACTIONS].copy()
    df = df.sort_values(["userId", "timestamp", "movieId"])
    df["_pos"] = df.groupby("userId").cumcount()
    frac = df["_pos"] / df["_n"]
    df["split"] = np.where(frac < TRAIN_FRAC, "train", np.where(frac < TRAIN_FRAC + VAL_FRAC, "val", "test"))
    return df.drop(columns=["_n", "_pos"]).reset_index(drop=True)


class Index:
    """Convertit les identifiants userId / movieId en indices 0..n-1 (et inversement)."""

    def __init__(self, ratings: pd.DataFrame):
        self.users = np.sort(ratings["userId"].unique())
        self.items = np.sort(ratings["movieId"].unique())
        self.user_to_idx = pd.Series(np.arange(len(self.users)), index=self.users)
        self.item_to_idx = pd.Series(np.arange(len(self.items)), index=self.items)

    def encode(self, df: pd.DataFrame):
        return self.user_to_idx[df["userId"]].to_numpy(), self.item_to_idx[df["movieId"]].to_numpy()

    def matrix(self, df: pd.DataFrame) -> sp.csr_matrix:
        u, i = self.encode(df)
        m = sp.csr_matrix((np.ones(len(u)), (u, i)), shape=(len(self.users), len(self.items)))
        m.data[:] = 1.0                      # pas de doublons : valeur binaire
        return m
