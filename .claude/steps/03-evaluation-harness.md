# Step 03 — Evaluation Harness

## Goal
One trusted, tested way to score any model. Every later gate relies on it.

## Tasks
- [ ] `eval/metrics.py`: precision, recall, F1 (spam), FPR, ROC-AUC, PR-AUC, confusion matrix.
- [ ] Stratified 5-fold CV on **train only**; report mean ± std.
- [ ] Threshold tuning on CV predictions: pick the threshold that keeps FPR ≤ `max_fpr`, maximize recall.
- [ ] Latency benchmark: 1,000 single predictions, report p50/p95/p99.
- [ ] `eval/report.py` → `artifacts/reports/eval_<model>_<date>.md` + `.json`
      (metrics table, confusion matrix, PR curve PNG, 20 worst errors).
- [ ] Re-score `baseline_clean` through the harness.

## Tests (`tests/unit/test_metrics.py`, marker `step03`)
| Test | Asserts |
|---|---|
| `test_metrics_golden_fixture` | on a hand-made 10-row fixture, every metric equals the hand-computed value |
| `test_fpr_edge_cases` | all-ham predictions → FPR 0; all-spam → FPR 1 |
| `test_metrics_match_sklearn` (hypothesis) | our F1/precision/recall == sklearn for random label arrays |
| `test_threshold_respects_fpr` | chosen threshold yields FPR ≤ max_fpr on CV preds |
| `test_report_generated` | report files exist with required sections |
| `test_cv_uses_train_only` | CV never sees test indices |

## Gate 03 — boundary
| Check | Pass condition |
|---|---|
| Metric correctness | golden + property tests pass |
| Report | generated for baseline_clean |
| Coverage | ≥ 80% total |
| Gates 00–02 | pass |
