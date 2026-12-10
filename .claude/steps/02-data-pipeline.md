# Step 02 — Data Pipeline & Leakage Checks

## Goal
Make the data trustworthy: deduplicated, validated, split correctly, and frozen.
First step allowed to change metrics — they may **drop**, because leakage is being removed. That's expected.

## Tasks
- [ ] Schema validation (pandera or pydantic): `text: str (non-empty)`, `label ∈ {ham, spam}`.
- [ ] Remove exact duplicates **and** near-duplicates (normalized text) before splitting.
- [ ] Stratified split with `SEED=42`, `test_size` from thresholds.
- [ ] Fit vectorizer **only on train** (inside a sklearn `Pipeline`) — fixes classic leakage.
- [ ] Freeze the test split: `data/processed/test.parquet` + SHA-256 in `data/processed/SPLIT.lock`.
- [ ] Data report `artifacts/reports/02-data.md`: rows before/after, dup count, class balance, length stats.
- [ ] Re-baseline: write `artifacts/baseline_clean.json` (the honest baseline for Steps 03+).

## Tests (`tests/data/`, marker `step02`)
| Test | Asserts |
|---|---|
| `test_schema_valid` | no nulls, no empty text, labels only ham/spam |
| `test_no_duplicates_after_clean` | duplicate rate == 0 |
| `test_no_train_test_overlap` | zero normalized texts shared across splits |
| `test_stratification` | spam % in train and test differ ≤ `max_class_ratio_drift` |
| `test_min_class_ratio` | spam ≥ 10% in each split |
| `test_split_is_frozen` | test.parquet hash == SPLIT.lock |
| `test_vectorizer_fit_on_train_only` | vocabulary contains no token that appears only in test |

## Gate 02 — boundary
| Check | Pass condition |
|---|---|
| All data tests | pass |
| Leakage | overlap = 0, vectorizer train-only |
| Split frozen | lock file committed |
| Re-baseline | `baseline_clean.json` written and committed |
| Gates 00–01 | pass (Gate 01 now compares against legacy code path only) |

⚠️ After this gate, `data/raw/` and the frozen test split are read-only for the rest of the project.
