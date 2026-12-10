# Spam Classifier — Revival Project

My first ML project, being rebuilt step by step into a production service that filters spam
on my portfolio's contact form. Every step ends at a **validation gate**. Nothing moves forward,
and no fix merges, unless the gate passes.

## Stack
Python 3.11 · scikit-learn · pandas · pytest (+ pytest-cov, hypothesis) · ruff · mypy ·
FastAPI + pydantic · Docker · GitHub Actions. Optional: transformers (DistilBERT), Gemini API, ONNX.

## Layout (target)
```
spam-classifier/
  data/raw/  data/processed/        (raw is read-only; processed is regenerated)
  src/spamclf/
    data/      load.py, clean.py, split.py
    features/  vectorize.py
    models/    train.py, registry.py
    eval/      metrics.py, report.py
    api/       app.py, schemas.py
  tests/
    unit/ data/ model/ api/ integration/ regression/
  artifacts/   baseline.json, models/<version>/, reports/
  thresholds.yaml                   (single source of truth for gate numbers)
  Makefile
```

## Steps (strict order)
| # | Step | File |
|---|---|---|
| 00 | Baseline audit & freeze | steps/00-baseline-audit.md |
| 01 | Repo cleanup & tooling | steps/01-repo-cleanup.md |
| 02 | Data pipeline & leakage checks | steps/02-data-pipeline.md |
| 03 | Evaluation harness | steps/03-evaluation-harness.md |
| 04 | Classical model improvement | steps/04-classical-models.md |
| 05 | Transformer / LLM comparison | steps/05-model-comparison.md |
| 06 | Model packaging & parity | steps/06-packaging.md |
| 07 | Inference API | steps/07-api-service.md |
| 08 | Portfolio integration | steps/08-portfolio-integration.md |
| 09 | Feedback loop & retraining | steps/09-feedback-retraining.md |
| 10 | Demo & explainability | steps/10-demo-explainability.md |
| 11 | CI/CD & monitoring | steps/11-ci-monitoring.md |

## Non-negotiable rules for Claude
1. Read `validation/GATES.md` and `validation/FIX-PROTOCOL.md` before any change.
2. Work only on the current step. Record it in `artifacts/PROGRESS.md`.
3. **Every change — feature or fix — must pass the current step's gate AND all earlier gates**
   (`make gate-all UP_TO=<step>`). A red gate means stop and fix, never skip or loosen.
4. Gate numbers live in `thresholds.yaml`. Changing a threshold needs my explicit approval
   and a written reason in `artifacts/DECISIONS.md`.
5. Never touch `data/raw/` or the frozen test split after Step 02.
6. Random seeds fixed (`SEED=42`) everywhere; results must be reproducible.

## Commands
```
make setup | lint | typecheck | test | train | eval
make gate STEP=04          # one gate
make gate-all UP_TO=04     # gates 00..04 (regression boundary)
```
Slash commands: `/step`, `/gate`, `/fix`, `/compare`.
