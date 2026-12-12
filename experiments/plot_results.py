"""Render publication-ready PNG charts from benchmark CSV outputs."""
import argparse
import os

import matplotlib.pyplot as plt
import pandas as pd


COLORS = {
    "popularity": "#4C78A8",
    "markov": "#F58518",
    "gru4rec": "#54A24B",
    "sasrec": "#B279A2",
}
LABELS = {"popularity": "Popularity", "markov": "Markov",
          "gru4rec": "GRU4Rec", "sasrec": "SASRec"}


def style():
    plt.style.use("seaborn-v0_8-whitegrid")
    plt.rcParams.update({"font.size": 11, "axes.titlesize": 13,
                         "axes.titleweight": "bold", "axes.labelsize": 11,
                         "figure.dpi": 150, "savefig.dpi": 180})


def load_comparison(path):
    df = pd.read_csv(path, header=[0, 1], index_col=0)
    df.index.name = "model"
    return df


def plot_model_comparison(path, output):
    df = load_comparison(path)
    metrics = [("Recall@10", "Recall@10"), ("NDCG@10", "NDCG@10"), ("MRR", "MRR")]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.3))
    order = ["popularity", "markov", "gru4rec", "sasrec"]
    for ax, (column, title) in zip(axes, metrics):
        values = df.loc[order, (column, "mean")]
        errors = df.loc[order, (column, "std")]
        bars = ax.bar([LABELS[x] for x in order], values, yerr=errors,
                      color=[COLORS[x] for x in order], capsize=3,
                      edgecolor="white", linewidth=.6)
        ax.set_title(title)
        ax.set_ylabel("Score")
        ax.set_ylim(0, max(values + errors) * 1.20)
        ax.tick_params(axis="x", rotation=25)
        ax.spines[["top", "right"]].set_visible(False)
        for bar, value in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + max(values)*.025,
                    f"{value:.3f}", ha="center", va="bottom", fontsize=9)
    fig.suptitle("Markov leads all models on MovieLens-1M", fontsize=15, fontweight="bold")
    fig.text(.5, .01, "Mean ± SD across 3 seeds; 100 sampled negatives per test user",
             ha="center", fontsize=9, color="#555555")
    fig.tight_layout(rect=(0, .06, 1, .92))
    fig.savefig(output, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_segments(path, output):
    df = pd.read_csv(path)
    segment_order = ["medium_11_30", "high_31_100", "very_high_101_plus"]
    segment_labels = ["Medium\n(11–30)", "High\n(31–100)", "Very high\n(101+)"]
    model_order = ["popularity", "markov", "gru4rec", "sasrec"]
    width = .19
    x = range(len(segment_order))
    fig, ax = plt.subplots(figsize=(9, 5))
    for idx, model in enumerate(model_order):
        vals = [float(df[(df.model == model) & (df.segment == segment)]["NDCG@10"].iloc[0])
                for segment in segment_order]
        positions = [pos + (idx - 1.5) * width for pos in x]
        bars = ax.bar(positions, vals, width, label=LABELS[model], color=COLORS[model])
        for bar, value in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width()/2, value + .006,
                    f"{value:.2f}", ha="center", va="bottom", fontsize=8, rotation=90)
    ax.set_xticks(list(x), segment_labels)
    ax.set_ylabel("NDCG@10")
    ax.set_title("Markov performs best in every user-history segment")
    ax.set_ylim(0, .58)
    ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(.5, -0.14), frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.text(.5, .01, "Segment defined by training-history length; values pooled across 3 seeds",
             ha="center", fontsize=9, color="#555555")
    fig.tight_layout(rect=(0, .08, 1, 1))
    fig.savefig(output, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_data_profile(path, output):
    row = pd.read_csv(path).iloc[0]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))
    ax = axes[0]
    percentiles = [row.sequence_length_p50, row.sequence_length_p90, row.sequence_length_p99]
    bars = ax.bar(["P50", "P90", "P99"], percentiles,
                  color=["#9ecae9", "#4292c6", "#08519c"], width=.62)
    ax.set_ylabel("Interactions per user")
    ax.set_title("User histories are highly skewed")
    ax.spines[["top", "right"]].set_visible(False)
    for bar, val in zip(bars, percentiles):
        ax.text(bar.get_x()+bar.get_width()/2, val+12, f"{val:.0f}", ha="center", fontsize=10)
    ax = axes[1]
    values = [row.user_item_sparsity * 100, row.top_1pct_item_interaction_share * 100]
    bars = ax.barh(["User–item sparsity", "Top 1% item share"], values,
                   color=["#4C78A8", "#F58518"], height=.5)
    ax.set_xlim(0, 100)
    ax.set_xlabel("Percent")
    ax.set_title("Interactions are sparse and concentrated")
    ax.spines[["top", "right"]].set_visible(False)
    for bar, val in zip(bars, values):
        ax.text(val + 1, bar.get_y()+bar.get_height()/2, f"{val:.1f}%", va="center")
    fig.suptitle(f"MovieLens-1M profile: {int(row.users):,} users, {int(row.catalog_items):,} items",
                 fontsize=14, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, .90))
    fig.savefig(output, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", default="results")
    parser.add_argument("--output-dir", default="results/figures")
    args = parser.parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    style()
    plot_model_comparison(os.path.join(args.results_dir, "model_comparison.csv"),
                          os.path.join(args.output_dir, "model_comparison.png"))
    plot_segments(os.path.join(args.results_dir, "segment_results.csv"),
                  os.path.join(args.output_dir, "segment_ndcg.png"))
    plot_data_profile(os.path.join(args.results_dir, "data_summary.csv"),
                      os.path.join(args.output_dir, "dataset_profile.png"))
    print(f"Charts saved to {args.output_dir}")


if __name__ == "__main__":
    main()
