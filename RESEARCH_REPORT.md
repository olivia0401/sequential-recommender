# Sequential Recommender: Research Plan and Results

## Status

This repository contains a reproducible experiment pipeline and a preliminary
MovieLens-1M quick benchmark. See [MOVIELENS_RESULTS.md](MOVIELENS_RESULTS.md) for
the measured results and figures. The datasets are not included in the repository.
The quick benchmark is not a completed hyperparameter search or final paper result.

## Research questions

1. **RQ1 — Behaviour:** How concentrated and sparse are interactions, and how long
   are user histories?
2. **RQ2 — Ranking:** How do popularity, first-order Markov, GRU4Rec, and SASRec
   compare on the same temporally held-out next-item task?
3. **RQ3 — Segments:** Does performance vary with the amount of training history?
4. **RQ4 — Reliability and cost:** Are paired user-level differences stable across
   seeds, and how much scoring latency does each model require?
5. **RQ5 — Offline policy value:** What can the RetailRocket SNIPS estimate say under
   its explicit logged-policy assumptions?

## Experimental protocol

- Each user's sequence is ordered by timestamp and split leave-last-two-out:
  training history, validation target, then test target. Neural model selection
  should use validation results only.
- Ranking compares each held-out positive with 100 sampled items not in the
  evaluated history (or all eligible items when fewer than 100 exist). Within each
  seed, all models use exactly the same candidates for a user. This is sampled
  candidate ranking; it is not full-catalog ranking.
- Three seeds (42, 43, 44) are the default. They change neural initialization,
  training order, and sampled candidates. Report mean and standard deviation across
  seeds, and paired user-level bootstrap confidence intervals and Wilcoxon tests.
  Holm correction is applied across model pairs.
- User segments use training-history lengths 5–10, 11–30, 31–100, and 101+.
  This matches the dataset loaders' minimum sequence length. Review the actual
  segment counts before interpreting segment metrics.
- Inference latency is measured for scoring only, averaged per test user. It is
  hardware-dependent and excludes training and data loading.
- The EDA item concentration and sparsity statistics use training interactions.
  The sequence length summary adds the two held-out items back to each user's
  training length.

Run:

```bash
python -m experiments.run_eda --dataset movielens
python -m experiments.run_benchmark --dataset movielens --seeds 42 43 44 --epochs 20
```

Repeat with `--dataset retailrocket`. Benchmark CSV outputs are in `results/`.

## Results to populate after running

### RQ1 — Dataset profile

| Dataset | Users | Items | Training interactions | Sparsity | P50 / P90 sequence length | Top 1% item share | Gini |
|---|---:|---:|---:|---:|---:|---:|---:|
| MovieLens-1M | Pending run | | | | | | |
| RetailRocket | Pending run | | | | | | |

### RQ2 — Model comparison

Fill from `results/model_comparison.csv`; include sampled-candidate definition and
mean ± standard deviation across seeds when reporting.

| Dataset | Model | Recall@10 | NDCG@10 | MRR | Inference ms/user |
|---|---|---:|---:|---:|---:|
| | Popularity | | | | |
| | Markov | | | | |
| | GRU4Rec | | | | |
| | SASRec | | | | |

### RQ3 — User segments

Populate from `results/segment_results.csv`, including user counts per segment.
Discuss differences only where segments have enough users and compare the paired
statistics in `results/statistical_results.csv`.

### RQ4 — Reliability

Use `results/statistical_results.csv`. Report paired NDCG@10 difference (model A
minus model B), 95% bootstrap interval, Wilcoxon p-value, and Holm-adjusted p-value.
An interval containing zero and a non-significant adjusted test do not support a
reliable advantage.

## Interpretation and limitations

- Results depend on dataset preprocessing, minimum user/item frequencies, temporal
  split, and sampled negatives. The supplied data loaders drop users shorter than
  five events; RetailRocket also filters rare items and collapses immediate repeats.
- A held-out interaction is treated as relevant. This is not equivalent to observed
  satisfaction or exposure-aware relevance.
- Negative items may simply not have been exposed or chosen at that time. Sampled
  ranking scores should not be compared directly with full-catalog benchmark scores.
- Repeated seeds quantify some training and sampling variation, not uncertainty
  across datasets or time periods. One dataset per domain does not establish broad
  generalization.
- RetailRocket SNIPS uses an estimated popularity logging policy because true
  exposure propensities are unavailable. It is a sensitivity-oriented exploratory
  estimate, not a causal claim about conversion uplift. Do not claim live revenue
  impact from these logs.

## Conclusion (complete only after results exist)

State which model performs best on each dataset and segment, the size and uncertainty
of paired differences, and whether any gains justify measured inference cost. If the
evidence is mixed or intervals overlap zero, say that directly. Do not infer a
business winner from ranking metrics alone.
