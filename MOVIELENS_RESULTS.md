# MovieLens-1M Results (Quick Benchmark)

Run date: 2026-12-12. The experiment used the MovieLens-1M `ratings.dat` file
(1,000,209 rows), ordered events by timestamp, and applied the repository's
per-user leave-last-two-out split. All four models ranked the test item against
the same 100 sampled unseen items per user. Neural models used three random seeds
(42, 43, 44), three training epochs, and batch size 512. Checkpoints were selected
by validation NDCG@10. These are sampled-candidate metrics, not full-catalog ranks.

## Dataset profile

![MovieLens-1M user history and catalog profile](results/figures/dataset_profile.png)

| Users | Items | Training interactions | User–item sparsity | History length P50 / P90 / P99 | Top 1% item interaction share | Popularity Gini | Within-user repeat rate |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 6,040 | 3,706 | 988,129 | 95.59% | 96 / 400 / 907 | 8.92% | 0.634 | 0% |

## Test-set model comparison

![Ranking metrics for four models](results/figures/model_comparison.png)

Values are mean ± standard deviation across three seeds. Latency is average CPU
scoring time per user and depends on hardware and system load.

| Model | Recall@10 | NDCG@10 | MRR | Inference ms/user |
|---|---:|---:|---:|---:|
| Popularity | 0.4563 ± 0.0018 | 0.2514 ± 0.0002 | 0.2117 ± 0.0008 | 0.0105 |
| **Markov** | **0.5499 ± 0.0007** | **0.4056 ± 0.0003** | **0.3670 ± 0.0008** | 0.0673 |
| GRU4Rec | 0.4755 ± 0.0008 | 0.2645 ± 0.0033 | 0.2224 ± 0.0041 | 0.3981 |
| SASRec | 0.4706 ± 0.0038 | 0.2598 ± 0.0032 | 0.2181 ± 0.0035 | 0.3386 |

## User-history segments

![NDCG at 10 across user-history segments](results/figures/segment_ndcg.png)

History segments use the number of training interactions. There are no users in
the 5–10 segment in this dataset after preprocessing; the observed groups are
11–30, 31–100, and 101+.

| History segment | Users | Popularity NDCG@10 | Markov NDCG@10 | GRU4Rec NDCG@10 | SASRec NDCG@10 |
|---|---:|---:|---:|---:|---:|
| 11–30 | 915 | 0.3127 | **0.5062** | 0.3323 | 0.3163 |
| 31–100 | 2,268 | 0.2675 | **0.4625** | 0.2793 | 0.2750 |
| 101+ | 2,857 | 0.2190 | **0.3283** | 0.2311 | 0.2297 |

## Findings

- Markov leads in this setup: NDCG@10 is 0.4056, about 0.1411 above GRU4Rec.
  The paired user-level bootstrap 95% confidence interval for Markov minus
  GRU4Rec is [0.1306, 0.1522]. The Holm-adjusted Wilcoxon p-value is approximately
  1.36 × 10⁻¹¹⁵.
- Neither deep model beats the Markov baseline. GRU4Rec is slightly above
  Popularity in NDCG@10 (difference 0.0131; 95% CI [0.0101, 0.0161]; adjusted
  p ≈ 3.21 × 10⁻⁶). SASRec is below GRU4Rec (difference −0.0047; 95% CI
  [−0.0070, −0.0023]; adjusted p ≈ 0.0046).
- Markov is more accurate and faster at scoring than either neural model in this
  run. This benchmark provides no evidence that the additional neural model
  complexity is worthwhile for this particular setup.

## Scope and limitations

This is a quick three-epoch benchmark, not a completed hyperparameter search or
final paper result. The planned 20-epoch run was not completed because training on
the available CPU was slow. The ranking task evaluates one final held-out item per
user against sampled negatives rather than the full catalog. Results therefore
depend on the candidate sampling and temporal split and are not directly
comparable with full-catalog results. Statistical tests describe this user sample
and evaluation design; they do not remove dataset or metric bias. RetailRocket was
not run because its download requires Kaggle access. SNIPS was not run; the
repository's popularity logging-policy probabilities are estimated proxies and
cannot establish causal conversion lift.

Machine-readable outputs are in `results/`: `model_comparison.csv`,
`model_comparison_by_seed.csv`, `segment_results.csv`, `statistical_results.csv`,
`user_metrics.csv`, and `data_summary.csv`.
