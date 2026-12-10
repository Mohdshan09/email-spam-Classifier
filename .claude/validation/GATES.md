# Validation Gates

A **gate** is an automated, pass/fail check that closes a step. A **validation boundary** is the
set of all gates from 00 up to the current step. Every change must stay inside that boundary.

## How a gate runs
`make gate STEP=NN` runs, in order:
1. `ruff check` + `ruff format --check` (from Step 01 on)
2. `mypy src` (from Step 01 on)
3. `pytest -m "stepNN"` — the tests owned by that step
4. `python -m spamclf.gates.check NN` — compares produced metrics/artifacts against `thresholds.yaml`
5. Writes `artifacts/gates/NN.json` → `{ "step": NN, "passed": bool, "checks": [...], "commit": sha }`

`make gate-all UP_TO=NN` runs gates 00..NN. **All must pass.**

## Gate result states
| State | Meaning | Action |
|---|---|---|
| ✅ PASS | All checks met | Commit, move on |
| ❌ FAIL | A hard check failed | Stop. Follow FIX-PROTOCOL.md |
| ⚠️ WARN | Soft check (e.g. coverage dip < 2%) | Allowed, but log in DECISIONS.md |

## Regression boundary (applies from Step 04 onward)
Measured on the **frozen test split**, compared with the current champion model:
- Spam recall must not drop more than `regression.max_recall_drop`
- Ham false-positive rate must not rise above `metrics.max_fpr`
- F1 must not drop more than `regression.max_f1_drop`
- p95 latency must not rise above `latency.p95_ms`

Why FPR matters most: blocking a real recruiter's message is far worse than letting one spam through.

## Test markers
Each test is tagged with the step that introduced it: `@pytest.mark.step02`, etc.
Tests are never deleted to make a gate pass. A test can only be changed if the spec changed,
and the change is logged in DECISIONS.md.
