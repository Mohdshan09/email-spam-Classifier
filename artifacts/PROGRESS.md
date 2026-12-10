# Progress

**Current step:** 00 — Baseline audit & freeze (in progress)

**Route (DECISIONS D1):** 00 → 01 → 02 → 03 → 04 → 06 → 07 → 08 → 09 → 10 → 11; 05 deferred.
Goal: live spam filter on the portfolio contact form (`D:\Portfolio`), service hosted on HF Spaces.

**Waiting on user:** `make` + Docker Desktop + `uv` installed ·
contact-form examples (needed by Step 02) · HF account (needed by Step 07).

## Step 00
- [ ] Recover original code + notebook into `legacy/` (dataset received 2026-09-23 → `data/raw/spam.csv`, SHA-256 440e6ea9…dfc2)
- [ ] `data/raw/SOURCE.md` with SHA-256
- [~] Pin the legacy environment — `requirements.txt` + `requirements-legacy.txt` pinned (2026-09-23).
      Top-level pins resolve for Python 3.12 / win_amd64 (pip dry-run). Transitive deps not locked yet;
      freeze them after the first real install in a 3.12 env.
- [ ] Run original pipeline end to end with SEED=42
- [ ] Compute metrics; write `artifacts/baseline.json`
- [ ] Write `artifacts/reports/00-audit.md`

Gate 00: not yet runnable (no Makefile / tests yet).
