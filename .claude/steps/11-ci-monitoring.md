# Step 11 — CI/CD & Monitoring

## Goal
Gates run automatically on every change, and production drift is noticed.

## Tasks
- [ ] GitHub Actions `ci.yml` on every PR: setup → `make gate-all UP_TO=<latest>` → upload `artifacts/gates/*.json`.
- [ ] Branch protection: PR can't merge unless CI is green.
- [ ] Nightly job: re-run Gate 04 regression boundary against the deployed champion.
- [ ] Monitoring (weekly script or cron): spam-rate of incoming messages, % of admin corrections,
      mean spam score. Alert (email) if spam rate or correction rate doubles vs 4-week average.
- [ ] Deploy service (Render/Railway/HF Spaces) only from `main` after CI passes.
- [ ] README badges: CI status, current model version, F1, FPR.

## Tests (marker `step11`)
| Test | Asserts |
|---|---|
| `test_ci_runs_all_gates` | workflow file invokes gate-all |
| `test_drift_alert_triggers` | synthetic doubled spam-rate → alert fired |
| `test_drift_alert_quiet` | normal data → no alert |

## Gate 11 — boundary (final)
| Check | Pass condition |
|---|---|
| CI | green on main with all gates |
| Monitoring | alert tests pass; job scheduled |
| Gates 00–10 | pass |

🎉 Project is "maintained by design": every future change is forced through the full boundary.
