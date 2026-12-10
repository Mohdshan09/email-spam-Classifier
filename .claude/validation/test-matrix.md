# Test Matrix

| Step | Test folder | Marker | Key assertions |
|---|---|---|---|
| 00 | tests/regression | step00 | Original script runs; baseline.json written |
| 01 | tests/regression, tests/unit | step01 | Refactored pipeline reproduces baseline ±0.5% |
| 02 | tests/data | step02 | Schema, no nulls, no dup leakage, stratification, split hash frozen |
| 03 | tests/unit | step03 | Metrics match hand-computed fixtures; report generated |
| 04 | tests/model | step04 | Thresholds met; CV stable; beats baseline |
| 05 | tests/model | step05 | Comparison table complete; chosen model meets latency |
| 06 | tests/model | step06 | Save→load parity; version metadata; model card exists |
| 07 | tests/api | step07 | Contract, validation, limits, latency, error shape |
| 08 | tests/integration | step08 | Portfolio flow; fail-open when service is down |
| 09 | tests/model, tests/data | step09 | Champion/challenger promotion rules |
| 10 | tests/api, tests/unit | step10 | Explanations deterministic and sane |
| 11 | CI workflow | step11 | Full boundary runs on every PR |

Test types used throughout: unit, property-based (hypothesis), golden fixtures, regression, contract, integration.
