# Decisions

Every roadmap, threshold, or test-spec change is logged here: what changed, why, and who approved it.

## D1 — Defer Step 05 (transformer / LLM comparison) — 2026-09-23
- **Change:** Fast-track order 00→04, then 06→08; Step 05 deferred (not dropped), revisited around Step 11.
  `thresholds.yaml` gains `gates.deferred: ["05"]`. The gate runner reports a deferred step as `DEFERRED`
  (never PASS), and `gate-all` skips only steps listed there.
- **Why:** Step 05 doesn't block a usable contact-form filter; the linear champion is expected to win on
  latency/cost anyway. Getting to a working integration (Step 08) first delivers value sooner.
- **Approved by:** user (plan approval, 2026-09-23).

## D2 — Add contact-form-style data — 2026-09-23 (numbers pending)
- **Change:** Step 02 adds a public email/web spam corpus and a user-supplied `data/raw/contact_form.csv`
  alongside the SMS data, plus a second frozen split `contact_test`.
- **Why:** The SMS training data ("FREE entry, txt WIN…") doesn't look like contact-form spam (SEO, backlinks,
  crypto, web-design pitches). Overall test metrics alone would hide poor performance on real traffic.
- **Pending:** a `contact_form:` thresholds block (e.g. `max_fpr`, `min_recall_spam`) is **not** set yet.
  It will be proposed with evidence from `artifacts/reports/02-data.md` and needs explicit approval.
- **Approved by:** user (direction approved 2026-09-23; numbers to be approved at Step 02).

## D3 — Update Step 07/08 specs for the real stack — 2026-09-23
- **Change:** Step 07 hosting = Hugging Face Spaces (Docker Space, port 7860, `API_KEY` as Space secret).
  Step 08 portfolio side = Express + TypeScript + Prisma + PostgreSQL (Neon), vitest + supertest
  (replaces the Express + MongoDB wording).
- **Why:** Matches the actual portfolio repo (`D:\Portfolio`) and the chosen host.
- **Approved by:** user (plan approval, 2026-09-23). Spec files are edited when those steps start.

## D4 — Git actions are done by the user — 2026-09-23
- **Change:** Wherever FIX-PROTOCOL / step specs say "commit", Claude stops at green gates and hands over a
  suggested commit message (`[gates:00-NN ✓]`). Claude never commits or pushes (GitHub or HF Space repo).
- **Approved by:** user instruction, 2026-09-23.
