# 11 — Acceptance & Testing

## Test layers
| Layer | What | Tools |
|---|---|---|
| Unit | normalizers (date/amount/currency), JSON repair, bbox math, storage backends | pytest, vitest |
| Model regression | run each adapter on a fixed set of ~30 invoices; score in DocILE format on `(fieldtype, line_item_id)` after normalization (see 06); field-level precision/recall/F1 + bbox IoU (reuse notebook Step 7 code) | pytest + eval script |
| Integration | upload → queue → worker → DB → result API (mock GPU adapter in CI) | pytest + docker-compose |
| E2E | login → upload PDF → see overlay → edit → export | Playwright |
| Security | RLS cross-user access, signed URL expiry, malformed PDFs | pytest, manual |
| Load | 50 concurrent uploads, queue behavior | k6/Locust |

## Acceptance criteria (MVP)
- [ ] Upload a PDF; result page appears with key fields + values + bbox overlay.
- [ ] Output matches the format of `demo_notebook` results (field name, value, bbox).
- [ ] Result persisted in Supabase; reload shows same data; original PDF retrievable via signed URL.
- [ ] Each of the 4 models selectable and returns valid unified JSON.
- [ ] Failed jobs show a readable error and can be retried.
- [ ] User A cannot read User B's documents (RLS verified).
- [ ] Field F1 not lower than the notebook baseline by > 2 points.
- [ ] p95 latency within targets in 03.
- [ ] CSV/JSON export works.
- [ ] Inconsistent amounts (e.g. base + tax ≠ total, line items ≠ base) show a visible warning; editing the value re-runs validation (FR-4.5).

## Definition of done
Code reviewed, tests green in CI, docs updated, deployed to staging, manually verified with 10 unseen invoices.
