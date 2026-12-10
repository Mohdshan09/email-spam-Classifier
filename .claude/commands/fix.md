---
description: Fix a bug under the fix protocol
argument-hint: <bug description>
---
Fix: $ARGUMENTS

Follow validation/FIX-PROTOCOL.md exactly:
1. Write a failing regression test that reproduces the bug; show it failing.
2. Make the smallest fix.
3. Run `make gate-all UP_TO=<current step>`. All gates must pass.
4. If another gate breaks, rework the fix — don't edit the other test or any threshold.
5. Log it in CHANGELOG.md with the gate result.
