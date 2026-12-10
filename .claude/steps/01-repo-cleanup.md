# Step 01 — Repo Cleanup & Tooling

## Goal
Turn the notebook/script into a clean package **without changing behaviour**.
This is a pure refactor: output must match the baseline.

## Tasks
- [ ] Create `src/spamclf/` package layout (see CLAUDE.md); `pyproject.toml` with pinned deps.
- [ ] Move logic into functions: `load → clean → vectorize → train → evaluate`.
- [ ] Config via `thresholds.yaml` + CLI flags; no hardcoded paths.
- [ ] Add ruff, mypy (strict on `src/`), pytest, pytest-cov, pre-commit.
- [ ] Makefile targets: `setup lint typecheck test train eval gate gate-all`.
- [ ] Implement `spamclf.gates.check` runner that writes `artifacts/gates/NN.json`.
- [ ] Keep the original (leaky) logic for now — fixing it is Step 02.

## Tests (marker `step01`)
| Test | Asserts |
|---|---|
| `test_refactor_matches_baseline` | each metric within `baseline.tolerance` of baseline.json |
| `test_clean_text_unit` | lowercase, strip URLs→`<url>`, numbers→`<num>`, whitespace collapse |
| `test_clean_text_idempotent` (hypothesis) | `clean(clean(x)) == clean(x)` for any string |
| `test_clean_text_never_crashes` (hypothesis) | any unicode input returns a str |
| `test_cli_train_eval_runs` | `make train && make eval` exit 0 |

## Gate 01 — boundary
| Check | Pass condition |
|---|---|
| Lint / format | ruff clean |
| Types | mypy clean |
| Behaviour preserved | metrics within ±0.5% of baseline |
| Coverage | ≥ 70% (raises to 80% at Step 03) |
| Gate 00 | still passes |
