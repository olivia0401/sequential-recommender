"""Run a comparable benchmark, segment analysis and paired significance tests.

Example: python -m experiments.run_benchmark --dataset movielens --seeds 42 43 44
The data is split by time per user. Candidate negatives are sampled from items
unseen in that user's evaluated history and are held identical across models.
"""
import argparse
import json
import os
import time

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from src.baselines import MarkovModel, PopularityModel
from src.data import load_movielens_1m, load_retailrocket, sample_negatives
from src.metrics import paired_bootstrap
from src.train import set_seed


def user_segments(length):
    if length <= 10:
        return "low_5_10"
    if length <= 30:
        return "medium_11_30"
    if length <= 100:
        return "high_31_100"
    return "very_high_101_plus"


def make_cases(data, seed, n_neg):
    rng = np.random.default_rng(seed)
    cases = []
    for user, target in data.test.items():
        history = list(data.train[user]) + [data.val[user]]
        negatives = sample_negatives(target, data.n_items, set(history), rng, n_neg)
        cases.append({"user": user, "history": history,
                      "candidates": [target] + negatives,
                      "segment": user_segments(len(data.train[user]))})
    return cases


def rank_scores(scores):
    """Use project convention: ties count against the held-out target."""
    return int(np.sum(np.asarray(scores) >= scores[0]))


def score_neural(model, cases, max_len, device, batch_size=256):
    import torch
    from src.data import PAD

    model.to(device).eval()
    ranks = []
    started = time.perf_counter()
    with torch.no_grad():
        for start in range(0, len(cases), batch_size):
            batch = cases[start:start + batch_size]
            seqs = []
            for case in batch:
                seq = case["history"][-max_len:]
                seqs.append([PAD] * (max_len - len(seq)) + seq)
            logits = model(torch.tensor(seqs, device=device))[:, -1, :]
            scores = []
            for i, case in enumerate(batch):
                scores.append(logits[i, case["candidates"]].cpu().numpy())
            ranks.extend(rank_scores(row) for row in scores)
    elapsed = time.perf_counter() - started
    return ranks, elapsed / max(1, len(cases)) * 1000


def score_baseline_timed(model, cases):
    ranks = []
    started = time.perf_counter()
    for case in cases:
        scores = model.score(case["history"])[case["candidates"]]
        ranks.append(rank_scores(scores))
    elapsed = time.perf_counter() - started
    return ranks, elapsed / max(1, len(cases)) * 1000


def record_rows(dataset, seed, name, cases, ranks, latency):
    rows = []
    for case, rank in zip(cases, ranks):
        rows.append({"dataset": dataset, "seed": seed, "model": name,
                     "user": case["user"], "segment": case["segment"],
                     "rank": rank, "Recall@10": float(rank <= 10),
                     "NDCG@10": float(1 / np.log2(rank + 1)) if rank <= 10 else 0.0,
                     "MRR": 1 / rank, "inference_ms_per_user": latency})
    return rows


def dataset_summary(data, name):
    lengths = np.array([len(s) + 2 for s in data.train.values()], dtype=int)
    interactions = np.concatenate(list(data.train.values()))
    pop = np.bincount(interactions, minlength=data.n_items)[1:]
    nonzero = pop[pop > 0]
    top_n = max(1, int(np.ceil(len(pop) * .01)))
    return {
        "dataset": name, "users": len(data.train), "catalog_items": data.n_items - 1,
        "train_interactions": int(len(interactions)),
        "user_item_sparsity": float(1 - len(interactions) / (len(data.train) * max(1, data.n_items - 1))),
        "sequence_length_p50": float(np.quantile(lengths, .5)),
        "sequence_length_p90": float(np.quantile(lengths, .9)),
        "sequence_length_p99": float(np.quantile(lengths, .99)),
        "within_user_repeat_interaction_rate": float(
            sum(len(seq) - len(set(seq)) for seq in data.train.values()) / max(1, len(interactions))
        ),
        "top_1pct_item_interaction_share": float(np.sort(pop)[-top_n:].sum() / max(1, pop.sum())),
        "item_popularity_gini": float(gini(nonzero)),
    }


def gini(values):
    x = np.sort(np.asarray(values, dtype=np.float64))
    if len(x) == 0 or x.sum() == 0:
        return 0.0
    n = len(x)
    return float((2 * np.dot(np.arange(1, n + 1), x) / (n * x.sum())) - (n + 1) / n)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=["movielens", "retailrocket"], default="movielens")
    parser.add_argument("--data", default=None)
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    parser.add_argument("--n-neg", type=int, default=100)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--max-len", type=int, default=50)
    parser.add_argument("--output-dir", default="results")
    args = parser.parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    path = args.data or ("data/ml-1m/ratings.dat" if args.dataset == "movielens" else "data/events.csv")
    data = load_movielens_1m(path) if args.dataset == "movielens" else load_retailrocket(path)
    summary = dataset_summary(data, args.dataset)
    pd.DataFrame([summary]).to_csv(os.path.join(args.output_dir, "data_summary.csv"), index=False)
    all_rows = []
    import torch
    from src.models import GRU4Rec, SASRec, train_model
    device = "cuda" if torch.cuda.is_available() else "cpu"

    for seed in args.seeds:
        set_seed(seed)
        cases = make_cases(data, seed=seed, n_neg=args.n_neg)
        for name, model in (("popularity", PopularityModel(data)), ("markov", MarkovModel(data))):
            ranks, latency = score_baseline_timed(model, cases)
            all_rows.extend(record_rows(args.dataset, seed, name, cases, ranks, latency))
        for name in ("gru4rec", "sasrec"):
            set_seed(seed)
            model = GRU4Rec(data.n_items) if name == "gru4rec" else SASRec(data.n_items, args.max_len)
            model = train_model(model, data, max_len=args.max_len, epochs=args.epochs,
                                batch_size=args.batch_size, device=device)
            ranks, latency = score_neural(model, cases, args.max_len, device)
            all_rows.extend(record_rows(args.dataset, seed, name, cases, ranks, latency))

    frame = pd.DataFrame(all_rows)
    frame.to_csv(os.path.join(args.output_dir, "user_metrics.csv"), index=False)
    summary_rows = []
    for (model, seed), group in frame.groupby(["model", "seed"]):
        row = {"dataset": args.dataset, "model": model, "seed": int(seed)}
        for metric in ("Recall@10", "NDCG@10", "MRR", "inference_ms_per_user"):
            row[metric] = float(group[metric].mean())
        summary_rows.append(row)
    run_summary = pd.DataFrame(summary_rows)
    run_summary.to_csv(os.path.join(args.output_dir, "model_comparison_by_seed.csv"), index=False)
    agg = run_summary.groupby("model").agg({m: ["mean", "std"] for m in
        ("Recall@10", "NDCG@10", "MRR", "inference_ms_per_user")})
    agg.to_csv(os.path.join(args.output_dir, "model_comparison.csv"))

    segment = frame.groupby(["model", "segment"], as_index=False).agg(
        users=("user", "nunique"), **{m: (m, "mean") for m in ("Recall@10", "NDCG@10", "MRR")})
    segment.to_csv(os.path.join(args.output_dir, "segment_results.csv"), index=False)

    comparisons = []
    # Paired per-user test ranks, aligned by seed and user, with Holm correction.
    names = sorted(frame.model.unique())
    pairs = [(a, b) for i, a in enumerate(names) for b in names[i + 1:]]
    raw_p = []
    for a, b in pairs:
        merged = frame[frame.model.isin([a, b])].pivot(index=["seed", "user"], columns="model", values="NDCG@10").dropna()
        # Average seed-specific scores per user so repeated seeds do not inflate n.
        per_user = merged.groupby(level="user")[[a, b]].mean()
        boot = paired_bootstrap(per_user[a].values, per_user[b].values, seed=42)
        p = float(wilcoxon(per_user[a], per_user[b], zero_method="zsplit").pvalue) if len(per_user) else 1.0
        comparisons.append({"model_a": a, "model_b": b, **boot, "wilcoxon_p": p})
        raw_p.append(p)
    # Holm step-down adjusted p-values, kept in original pair order.
    order = np.argsort(raw_p)
    adjusted = np.empty(len(raw_p))
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, min(1.0, (len(raw_p) - rank) * raw_p[idx]))
        adjusted[idx] = running
    for row, p in zip(comparisons, adjusted):
        row["wilcoxon_p_holm"] = float(p)
    pd.DataFrame(comparisons).to_csv(os.path.join(args.output_dir, "statistical_results.csv"), index=False)
    print(json.dumps({"dataset_summary": summary, "runs": len(args.seeds),
                      "users_per_run": len(data.test), "output_dir": args.output_dir}, indent=2))


if __name__ == "__main__":
    main()
