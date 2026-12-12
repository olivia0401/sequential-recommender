# Sequential Recommendation

Compare popularity and first-order Markov baselines with GRU4Rec and SASRec on MovieLens-1M and RetailRocket. Ranking metrics measure next-item prediction; the SNIPS off-policy estimate is a separate, assumption-dependent estimate from logged data, not evidence of live business impact.

## Setup and data

```bash
pip install -r requirements.txt
```

Download MovieLens-1M or RetailRocket and place files as described in [`data/README.md`](data/README.md).

## Train and serve

```bash
python -m src.train --model sasrec --dataset movielens --epochs 15 --save model.pt
```

Set `MODEL_PATH` to the saved checkpoint and run:

```bash
# macOS/Linux
MODEL_PATH=model.pt python -m uvicorn api.app
```

## Reproducible research experiments

The supplied data files are intentionally not committed. Run either command after downloading the data:

```bash
# Behaviour profile only
python -m experiments.run_eda --dataset movielens

# Four-model comparison, user segments, repeated seeds, paired tests and latency
python -m experiments.run_benchmark --dataset movielens --seeds 42 43 44 --epochs 20

# Render figures from the generated CSV files
python -m experiments.plot_results --results-dir results --output-dir results/figures
```

Use `--dataset retailrocket` for RetailRocket. Override the data location with `--data`,
the output directory with `--output-dir`, and the sampled negative count with `--n-neg`.
The benchmark keeps each seed's candidate set identical across models. Metrics are
sampled-candidate next-item ranking metrics, not full-catalog ranking. Results are
written to `results/`: dataset summary, per-user metrics, per-seed model scores,
segment scores, and paired user-level bootstrap/Wilcoxon comparisons with Holm
correction. The reported inference time is recommendation scoring time per user;
it excludes data loading and model training.

MovieLens-1M contains timestamps but not exposure propensities or conversion labels.
RetailRocket is observational event data, not a randomized recommendation log.
Consequently the SNIPS module is exploratory: its popularity logging-policy
probabilities are a proxy, and estimates do not establish causal business impact.
See [RESEARCH_REPORT.md](RESEARCH_REPORT.md) for the research questions, protocol,
and interpretation limits. The MovieLens-1M results below are preliminary; run the
benchmark locally for other datasets or to change its configuration.

The first MovieLens-1M quick benchmark (3 seeds, 3 neural epochs) is documented in
[MOVIELENS_RESULTS.md](MOVIELENS_RESULTS.md), with figures and machine-readable CSVs in
[`results/`](results/). These are preliminary sampled-candidate results, not a full
hyperparameter search or full-catalog evaluation.

![MovieLens-1M model comparison](results/figures/model_comparison.png)
