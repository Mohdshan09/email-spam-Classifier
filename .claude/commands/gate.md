---
description: Run the validation boundary and report
argument-hint: [step number — defaults to latest in PROGRESS.md]
---
Run `make gate-all UP_TO=${ARGUMENTS:-<latest step>}`.

Report a table: Gate | Status | Failing checks | Measured vs threshold.
For any failure, explain the likely cause in one or two lines. Do not modify code.
