---
description: Champion vs challenger comparison
argument-hint: <challenger model path or name>
---
Compare challenger `$ARGUMENTS` against the current champion using the Step 03 harness on:
the frozen test split, and (if it exists) the feedback_test split.

Output a table: metric | champion | challenger | Δ | within boundary?
State clearly whether promotion rules in steps/09-feedback-retraining.md are met. Don't promote without my OK.
