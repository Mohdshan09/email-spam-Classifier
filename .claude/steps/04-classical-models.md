# Step 04 — Classical Model Improvement

## Goal
Beat the clean baseline with better classical models and hit the production thresholds.
The best model here becomes the first **champion**.

## Tasks
- [ ] Candidates (all as sklearn Pipelines): MultinomialNB, ComplementNB, LogisticRegression,
      LinearSVC (+ CalibratedClassifierCV for probabilities).
- [ ] Features: word TF-IDF (1–2 grams) + char TF-IDF (3–5 grams) via FeatureUnion;
      optional hand features (URL count, digit ratio, caps ratio, length).
- [ ] Hyperparameter search with `GridSearchCV`/`RandomizedSearchCV` on train, scoring = F1 with FPR constraint.
- [ ] Probability calibration check (reliability curve, Brier score).
- [ ] Evaluate the winner once on the frozen test split via the Step 03 harness.
- [ ] Register as champion: `artifacts/models/champion.json` → name, version, metrics, threshold.

## Tests (`tests/model/`, marker `step04`)
| Test | Asserts |
|---|---|
| `test_champion_meets_thresholds` | F1, recall, precision, FPR, PR-AUC all meet `metrics.*` |
| `test_beats_clean_baseline` | F1 ≥ baseline_clean F1 + 0.01 |
| `test_cv_stable` | CV F1 std ≤ `max_cv_std_f1` |
| `test_no_test_set_tuning` | search object's CV splits contain no test indices |
| `test_known_spam_examples` | 10 obvious spam fixtures predicted spam |
| `test_known_ham_examples` | 10 real-looking recruiter/contact messages predicted ham |
| `test_invariance` | adding trailing whitespace / changing case doesn't flip labels |

## Gate 04 — boundary
| Check | Pass condition |
|---|---|
| Production thresholds | all met on frozen test |
| Improvement | beats clean baseline |
| Champion registered | champion.json committed |
| Gates 00–03 | pass |

From here on, the **regression boundary** in GATES.md applies to every change.
