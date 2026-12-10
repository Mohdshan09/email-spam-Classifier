# Step 08 — Portfolio Integration

## Goal
The portfolio contact form uses this model. Spam is flagged, never silently dropped,
and the form keeps working if the classifier is down.

## Portfolio-side changes (Express + MongoDB)
- [ ] `Message` model: add `spamScore: Number|null`, `status` gains `spam`, `modelVersion: String|null`.
- [ ] `POST /api/contact`: after validation + honeypot, call `/predict` with timeout `api.timeout_ms`.
- [ ] Score ≥ threshold → save with `status: "spam"`, **skip email notification**. Else normal flow.
- [ ] **Fail-open:** timeout/error → save with `spamScore: null`, `status: "new"`, notify as usual, log a warning.
- [ ] Admin inbox: "Spam" tab, "Not spam" / "Mark as spam" buttons (these become Step 09 labels).
- [ ] Add a new spec `specs/09-spam-filter.md` to the portfolio's `.claude/` pointing here.

## Tests (`tests/integration/` + portfolio Supertest, marker `step08`)
| Test | Asserts |
|---|---|
| `test_ham_message_flow` | saved as `new`, email sent |
| `test_spam_message_flow` | saved as `spam`, no email |
| `test_classifier_down_fail_open` | service stopped → message saved as `new`, email sent, 200 returned |
| `test_classifier_timeout` | slow mock → request completes within timeout + 200ms |
| `test_admin_relabel` | "Not spam" updates status and records a label event |
| `test_contract_pinned` | Express client validates the `/predict` response shape |

## Gate 08 — boundary
| Check | Pass condition |
|---|---|
| End-to-end flows | ham, spam, down, timeout all pass |
| No lost messages | every submission is stored regardless of classifier state |
| Portfolio security checklist | still passes |
| Gates 00–07 | pass |
