# Step 07 — Inference API (FastAPI)

## Goal
A small, safe HTTP service the portfolio's Express backend can call.

## Endpoints
| Method | Route | Body / Response |
|---|---|---|
| GET | /health | `{ status: "ok" }` |
| GET | /version | model version + metrics summary |
| POST | /predict | `{ text }` → `{ label, spam_probability, threshold, model_version }` |
| POST | /predict/batch | `{ texts: [...] }` (max 50) → list |

## Tasks
- [ ] Pydantic schemas; reject empty text and > `api.max_text_chars`.
- [ ] Load model once at startup; fail to start if the model or checksum is invalid.
- [ ] Shared-secret header (`X-API-Key`) between Express and this service; not public.
- [ ] Request body limit, simple rate limit, structured JSON logs **without** the message text.
- [ ] Dockerfile (slim, non-root user), healthcheck.

## Tests (`tests/api/`, marker `step07`)
| Test | Asserts |
|---|---|
| `test_health_and_version` | 200 + expected shape |
| `test_predict_contract` | response matches schema; label ∈ {ham, spam}; prob ∈ [0,1] |
| `test_predict_matches_model` | API result == direct model call for 100 test rows |
| `test_rejects_empty_and_oversize` | 422 |
| `test_rejects_missing_api_key` | 401 |
| `test_batch_limit` | 51 items → 422 |
| `test_unicode_and_emoji` (hypothesis) | never 500 |
| `test_api_latency` | p95 ≤ `latency.api_p95_ms` over 200 requests |
| `test_logs_exclude_text` | captured logs don't contain the input text |

## Gate 07 — boundary
| Check | Pass condition |
|---|---|
| Contract + security tests | pass |
| Latency | within limit |
| Docker | image builds; container healthcheck green |
| Gates 00–06 | pass |
