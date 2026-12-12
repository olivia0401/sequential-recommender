"""Write dataset behaviour and sparsity summaries without training a model."""
import argparse
import json
import os

import pandas as pd

from experiments.run_benchmark import dataset_summary
from src.data import load_movielens_1m, load_retailrocket


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=["movielens", "retailrocket"], default="movielens")
    parser.add_argument("--data", default=None)
    parser.add_argument("--output", default="results/data_summary.csv")
    args = parser.parse_args()
    path = args.data or ("data/ml-1m/ratings.dat" if args.dataset == "movielens" else "data/events.csv")
    data = load_movielens_1m(path) if args.dataset == "movielens" else load_retailrocket(path)
    result = dataset_summary(data, args.dataset)
    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    pd.DataFrame([result]).to_csv(args.output, index=False)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
