"""Graphiques du README à partir de results/metrics.json : python scripts/make_figures.py"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

m = json.loads(Path("results/metrics.json").read_text(encoding="utf-8"))
fig, axes = plt.subplots(1, 2, figsize=(11, 4))

methods = [("random", "aléatoire"), ("popularity", "popularité"), ("als", "ALS")]
vals = [m["test"][k]["ndcg@10"] for k, _ in methods]
bars = axes[0].bar([n for _, n in methods], vals, color=["#9aa5b1", "#f0ad4e", "#4f46e5"])
axes[0].bar_label(bars, fmt="%.3f")
axes[0].set(title="NDCG@10 sur la période de test", ylabel="NDCG@10")

seg = m["segments"]
names = ["peu_actifs", "actifs", "tres_actifs"]
x, w = np.arange(len(names)), 0.38
axes[1].bar(x - w / 2, [seg[n]["popularity_ndcg@10"] for n in names], w, label="popularité", color="#f0ad4e")
axes[1].bar(x + w / 2, [seg[n]["als_ndcg@10"] for n in names], w, label="ALS", color="#4f46e5")
axes[1].set_xticks(x, ["peu actifs", "actifs", "très actifs"])
axes[1].set(title="NDCG@10 selon l'historique de l'utilisateur", ylabel="NDCG@10")
axes[1].legend()
fig.tight_layout()
Path("docs").mkdir(exist_ok=True)
fig.savefig("docs/results.png", dpi=130)
print("docs/results.png écrit")
