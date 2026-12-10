---
description: Work on a step from .claude/steps
argument-hint: <step number, e.g. 02>
---
Work on Step $ARGUMENTS.

1. Read CLAUDE.md, validation/GATES.md, validation/FIX-PROTOCOL.md, and `steps/$ARGUMENTS-*.md`.
2. Confirm Gate for the previous step passes (`make gate-all UP_TO=<prev>`). If not, stop and report.
3. List the tasks and tests you'll write; wait for my OK.
4. Write the tests first (tagged `step$ARGUMENTS`), then implement.
5. Run `make gate-all UP_TO=$ARGUMENTS`. Iterate until green — never loosen thresholds or skip tests.
6. Update artifacts/PROGRESS.md and CHANGELOG.md. Summarize the gate result table.
