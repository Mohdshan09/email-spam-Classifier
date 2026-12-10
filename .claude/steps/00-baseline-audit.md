# Step 00 — Baseline Audit & Freeze

## Goal
Get the original project running exactly as it was, measure it honestly, and freeze those
numbers as the baseline every later step is compared against. **No improvements here.**

## Tasks
- [ ] Recover original code, notebook, and dataset into `legacy/` (untouched).
- [ ] Record the dataset source, version, row count, and SHA-256 of the raw file in `data/raw/SOURCE.md`.
- [ ] Pin the environment that runs it (`requirements-legacy.txt`).
- [ ] Run the original pipeline end to end with `SEED=42`.
- [ ] Compute accuracy, precision, recall, F1 (spam class), FPR, and confusion matrix.
- [ ] Write `artifacts/baseline.json` and `artifacts/reports/00-audit.md` listing known problems
      (e.g. accuracy-only evaluation, no fixed seed, fit vectorizer on full data = leakage).

## Tests (`tests/regression/test_step00.py`, marker `step00`)
| Test | Asserts |
|---|---|
| `test_raw_data_hash_matches` | raw file SHA-256 equals the value in SOURCE.md |
| `test_legacy_pipeline_runs` | legacy entrypoint exits 0 |
| `test_baseline_json_schema` | baseline.json has all required metric keys, values in [0,1] |
| `test_baseline_reproducible` | two runs with SEED=42 give identical metrics |

## Gate 00 — boundary
| Check | Pass condition |
|---|---|
| Legacy runs | exit code 0 |
| Reproducible | identical metrics on 2 runs |
| Baseline frozen | `artifacts/baseline.json` committed |
| Audit written | `00-audit.md` lists ≥ 3 concrete issues |

## Exit artifacts
`legacy/`, `data/raw/SOURCE.md`, `artifacts/baseline.json`, `artifacts/reports/00-audit.md`
