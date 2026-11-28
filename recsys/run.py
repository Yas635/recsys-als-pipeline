"""Lance le pipeline : python -m recsys.run --engine numpy|spark"""
import argparse
import json
from pathlib import Path


def find_data(data_dir="data"):
    for name in ("ratings.parquet", "ratings.csv"):
        if (Path(data_dir) / name).exists():
            return Path(data_dir) / name
    raise SystemExit("Aucune donnée dans data/. Lancez : python -m recsys.generate")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--engine", choices=["numpy", "spark"], default="numpy")
    ap.add_argument("--data", default=None, help="ratings.csv / ratings.parquet (format MovieLens)")
    ap.add_argument("--out", default="results")
    ap.add_argument("--no-tune", action="store_true", help="saute la recherche d'hyperparamètres")
    ap.add_argument("--rank", type=int)
    ap.add_argument("--reg", type=float)
    ap.add_argument("--alpha", type=float)
    ap.add_argument("--iterations", type=int, default=10)
    args = ap.parse_args()

    config = None
    if args.rank and args.reg and args.alpha:
        config = {"rank": args.rank, "reg": args.reg, "alpha": args.alpha}
    runner = __import__(f"recsys.{'spark_als' if args.engine == 'spark' else 'numpy_runner'}", fromlist=["run"])
    metrics = runner.run(args.data or find_data(), args.out, tune=not args.no_tune, config=config,
                         iterations=args.iterations)
    summary = {k: metrics[k] for k in ("engine", "n_users", "n_items", "n_ratings", "config", "seconds")}
    summary["test"] = metrics["test"]
    print(json.dumps(summary, indent=2, ensure_ascii=False))
