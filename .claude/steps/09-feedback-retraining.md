# Step 09 — Feedback Loop & Retraining

## Goal
Use my admin corrections to improve the model safely with a champion/challenger process.

## Tasks
- [ ] Export labelled contact-form messages (admin-corrected only) to `data/feedback/` — anonymized,
      no emails/names/IPs, just text + label.
- [ ] Keep feedback data **separate** from the frozen test split. Build a second frozen split:
      `feedback_test` (20% of feedback, locked once it reaches ≥ 50 rows).
- [ ] `make retrain`: trains a challenger on train + feedback_train.
- [ ] Promotion rule — challenger replaces champion only if:
      1. passes the regression boundary on the original frozen test split, **and**
      2. improves F1 or FPR on `feedback_test`, **and**
      3. passes Gates 06–08 with the new artifact.
- [ ] Every promotion bumps model semver and appends to `artifacts/models/HISTORY.md`.

## Tests (marker `step09`)
| Test | Asserts |
|---|---|
| `test_feedback_anonymized` | no email/URL-with-name/IP patterns in exported data |
| `test_feedback_test_frozen` | lock hash unchanged once created |
| `test_promotion_blocked_on_regression` | synthetic worse challenger → not promoted |
| `test_promotion_allowed_on_improvement` | synthetic better challenger → promoted, version bumped |
| `test_rollback` | `make rollback` restores previous champion and API serves it |

## Gate 09 — boundary
| Check | Pass condition |
|---|---|
| Promotion logic | block/allow/rollback tests pass |
| Privacy | anonymization test passes |
| Gates 00–08 | pass |
