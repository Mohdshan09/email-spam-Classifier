# Fix Protocol

Applies to every bug fix, refactor, or tweak — at any step.

## The loop
1. **Reproduce** — write a failing test that captures the bug. Tag it with the current step marker
   (and `@pytest.mark.regression`). Run it and confirm it fails for the right reason.
2. **Fix** — smallest change that makes that test pass.
3. **Validate the boundary** — `make gate-all UP_TO=<current step>`.
4. **If anything else went red** — the fix broke something. Revert or rework; don't patch the other test.
5. **Record** — one line in `artifacts/CHANGELOG.md`: `fix(<area>): <what> — gate NN pass`.
6. **Commit** — only with all gates green. Commit message includes `[gates:00-NN ✓]`.

## Forbidden
- Lowering a threshold to make a gate pass
- Changing the random seed to get a luckier split
- Retraining on the test set, or tuning hyperparameters against it (use CV on train)
- Adding `skip`/`xfail` to silence a failing test
- Editing `data/raw/` or the frozen split files

## When a fix *should* change a number
If a metric legitimately needs a new boundary (e.g. dataset changed in Step 09), stop and ask me.
Write the proposal in `artifacts/DECISIONS.md`: old value, new value, evidence, reason.
