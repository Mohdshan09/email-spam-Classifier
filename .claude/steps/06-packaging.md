# Step 06 — Model Packaging & Parity

## Goal
Ship the chosen model as a versioned, reloadable, documented artifact.

## Tasks
- [ ] Save with `skops` (safer than raw pickle) or ONNX; path `artifacts/models/<semver>/`.
- [ ] `metadata.json`: version, training date, git sha, data hash, SPLIT.lock hash, threshold, metrics, library versions.
- [ ] `MODEL_CARD.md`: intended use (contact-form spam), data, metrics, known limitations
      (English-only, SMS-style training data vs web-form messages), ethical notes.
- [ ] `registry.py`: `load(version="champion")`, verifies checksum before loading.
- [ ] Only load artifacts from the local registry — never from user-supplied paths.

## Tests (marker `step06`)
| Test | Asserts |
|---|---|
| `test_save_load_label_parity` | reloaded model labels == original on full test set (100%) |
| `test_save_load_prob_parity` | probabilities equal within `prob_tolerance` |
| `test_metadata_complete` | all metadata keys present and valid |
| `test_checksum_verified` | tampered file → load raises |
| `test_model_card_sections` | required headings present |
| `test_cold_load_time` | load < 2s |

## Gate 06 — boundary
| Check | Pass condition |
|---|---|
| Parity | 100% labels, probs within tolerance |
| Integrity | checksum enforced |
| Docs | model card + metadata complete |
| Gates 00–05 | pass |
