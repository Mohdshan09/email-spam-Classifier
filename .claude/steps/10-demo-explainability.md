# Step 10 — Demo & Explainability

## Goal
A public demo on the portfolio: paste text → verdict, confidence, and the words that drove it.

## Tasks
- [ ] API: `POST /explain` → top-k tokens with contribution weights (linear model coefficients × TF-IDF;
      LIME for non-linear models).
- [ ] Portfolio page `/projects/spam-classifier/demo` in the Terminal Press style:
      TerminalWindow input, verdict line `> SPAM (0.97)`, highlighted tokens (`--signal` spam, `--acid` ham).
- [ ] Demo requests go through Express (public rate limit 10/min/IP), never directly to the service.
- [ ] Demo inputs are **not** stored or used for training.
- [ ] Case study page: then vs now, comparison table from Step 05, architecture diagram.

## Tests (marker `step10`)
| Test | Asserts |
|---|---|
| `test_explain_deterministic` | same input → same tokens and weights |
| `test_explain_sign_consistency` | tokens pushing toward spam have positive weight when label is spam |
| `test_explain_tokens_in_input` | every returned token appears in the cleaned input |
| `test_demo_not_persisted` | demo request creates no DB record |
| `test_demo_rate_limit` | 11th request/min → 429 |

## Gate 10 — boundary
| Check | Pass condition |
|---|---|
| Explainability tests | pass |
| Portfolio UI review | `reviews/ui-review.md` style compliance passes |
| Gates 00–09 | pass |
