# Step 05 — Transformer / LLM Comparison

## Goal
Answer honestly: is a heavier model worth it? Produce a comparison table and pick the production model
on accuracy **and** latency **and** cost.

## Candidates
1. Champion from Step 04 (TF-IDF + linear)
2. DistilBERT fine-tuned (Hugging Face, 2–3 epochs, CPU inference timed)
3. LLM zero-shot / few-shot (e.g. Gemini API) with a fixed prompt, temperature 0

## Tasks
- [ ] Same frozen test split and same harness for all three.
- [ ] For LLM: cache responses (hash of text → label) so evaluation is reproducible and cheap.
- [ ] Measure p95 latency (CPU for local models; network round-trip for API) and cost per 1k messages.
- [ ] `artifacts/reports/05-comparison.md`: metrics table + latency + cost + model size + recommendation.
- [ ] Decision logged in DECISIONS.md. Challenger replaces champion **only** if it passes the regression boundary
      and the latency limit.

## Tests (marker `step05`)
| Test | Asserts |
|---|---|
| `test_all_candidates_scored` | report has a row per candidate with every metric |
| `test_same_test_split` | each evaluation used the SPLIT.lock hash |
| `test_llm_cache_deterministic` | re-running LLM eval hits cache, identical results |
| `test_production_choice_latency` | chosen model p95 ≤ `latency.p95_ms` |
| `test_production_choice_thresholds` | chosen model meets all `metrics.*` |

## Gate 05 — boundary
| Check | Pass condition |
|---|---|
| Comparison complete | 3 candidates, all metrics, latency, cost |
| Production choice | meets thresholds + latency |
| Decision logged | DECISIONS.md entry |
| Gates 00–04 | pass |

Expected (and fine) outcome: the linear model wins on latency/cost with near-equal F1. That finding *is* the blog post.
