# NeuroRoute Small Live Benchmark Results

**Run configuration:**
- **Mode:** `live` (`USE_MOCK=false`), **Groq-only models** (`openai/gpt-oss-20b` for `small`; `openai/gpt-oss-120b` for `mid`, `large`, and `verifier` because the Gemini free-tier daily quota was exhausted at 20 requests/day)
- **Seed & Splits:** `seed = 42`, `router_train = 30`, `calibration = 18`, `test = 24` (`8` ARC-Easy `simple_factual`, `8` SQuAD `document_question`, `8` GSM8K `math_problem`, `0` risky test queries)
- **Warm-up & Cache:** `warmup_ms = 11005.58 ms` (excluded from query latencies) before timed runs; SQLite `CallCache` (`eval/results/eval_cache.db`) enabled across all four systems with exponential backoff for rate limits (`retry_wait_ms` totals: `0.0 ms` on `always_small`, `36000.0 ms` on `always_full_stack`, `4000.0 ms` on `fixed_three_tier_cascade`, `6000.0 ms` on `neuroroute`)
- **Scoring:** Objective programmatic scorers only (`mc_letter_match` for ARC-Easy, `containment_or_f1` for SQuAD, `numeric_match` for GSM8K)
- **Pricing caveat:** `config.yaml` marks all model rates with `needs_manual_update: true`; dollar figures reflect those configured rates rather than audited provider invoices.

---

## Overall Comparison (`n = 24` Test Queries, 1 Run)

| System | Accuracy | Correct / 24 | Cost / 1,000 Queries (USD) | Total Cost (24 Queries) | p50 Latency (ms) | p95 Latency (ms) | Escalation Rate | ECE | Failures |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `always_small` | 0.7083 | 17 / 24 | $0.0864 | $0.002074 | 0.72 | 0.83 | 0.0000 | 0.2917 | 0 |
| `always_full_stack` | 0.8750 | 21 / 24 | $0.3467 | $0.008320 | 5836.22 | 11809.93 | 0.0000 | 0.1250 | 0 |
| `fixed_three_tier_cascade` | 0.7917 | 19 / 24 | $0.3054 | $0.007329 | 1234.60 | 7066.57 | 0.2083 | 0.0752 | 0 |
| `neuroroute` | 0.9167 | 22 / 24 | $0.1873 | $0.004496 | 1215.84 | 6653.67 | 0.0000 | 0.0284 | 0 |

---

## Per-Dataset Breakdown (`8` Queries per Bucket)

| System | ARC-Easy Accuracy | ARC-Easy Cost/1k | SQuAD Accuracy | SQuAD Cost/1k | GSM8K Accuracy | GSM8K Cost/1k |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `always_small` | 8 / 8 (1.0000) | $0.0505 | 2 / 8 (0.2500) | $0.1200 | 7 / 8 (0.8750) | $0.0888 |
| `always_full_stack` | 8 / 8 (1.0000) | $0.3209 | 7 / 8 (0.8750) | $0.3433 | 6 / 8 (0.7500) | $0.3758 |
| `fixed_three_tier_cascade` | 8 / 8 (1.0000) | $0.1842 | 4 / 8 (0.5000) | $0.5459 | 7 / 8 (0.8750) | $0.1861 |
| `neuroroute` | 8 / 8 (1.0000) | $0.1103 | 7 / 8 (0.8750) | $0.1841 | 7 / 8 (0.8750) | $0.2675 |

**NeuroRoute pathways chosen (`chosen_graph -> final_graph`):**
- ARC-Easy (`8/8`): `simple_fast -> simple_fast` (`p50 = 31.46 ms`)
- SQuAD (`8/8`): `doc_standard -> doc_standard` (`p50 = 2195.05 ms`)
- GSM8K (`8/8`): `math_standard -> math_standard` (`p50 = 1215.84 ms`)

---

## Plain Assessment

1. **Does NeuroRoute beat `always_full_stack` on cost?**
   - **Yes.** On this 24-query sample, `neuroroute` cost **$0.1873 per 1,000 queries** versus **$0.3467** for `always_full_stack` — **$0.1594 lower per 1,000 queries (-46.0%)**. Across the traffic-mix sweep (`5%` to `85%` hard share at `15%` medium share), `neuroroute` stayed cheaper at every mix (`$0.1293` vs `$0.3270` at 5% hard; `$0.2550` vs `$0.3709` at 85% hard), so `break_even_hard_share` was not crossed (`null`).

2. **What happens to accuracy?**
   - On these 24 queries, `neuroroute` reached **0.9167 (22/24)** versus **0.8750 (21/24)** for `always_full_stack` (+4.17 percentage points; one more GSM8K question solved: `7/8` vs `6/8`, while matching `8/8` on ARC-Easy and `7/8` on SQuAD), and clearly beat `fixed_three_tier_cascade` (**0.7917**, `19/24`) and `always_small` (**0.7083**, `17/24`).

3. **Where is NeuroRoute worse (and important caveats)?**
   - **Worse than `always_small` on cost and latency:** `neuroroute` cost **2.17x as much** per 1,000 queries as `always_small` (`$0.1873` vs `$0.0864`) and had much higher latency (`1215.84 ms` p50 / `6653.67 ms` p95 vs `0.72 ms` p50 / `0.83 ms` p95). Even on ARC-Easy (`simple_fast`), `neuroroute` ran two `small` samples for `sample_agreement` (`$0.1103/1k` vs `$0.0505/1k`).
   - **Latency caveat on cached hits:** `always_small` recorded `0.72 ms` p50 because SQLite `CallCache` returned pre-cached responses in sub-millisecond wall time (`FixedModelRunner` times local wall clock), whereas `neuroroute` executed live uncached calls on SQuAD/GSM8K prompts and incurred `6000.0 ms` of rate-limit backoff wait.
   - **Small sample size (`n = 24`):** With only 8 queries per task bucket, a single answer flip changes overall accuracy by `±4.17%` (`±12.5%` within a bucket).
   - **Zero escalations due to tiny calibration split (`n = 18`):** Split calibration on 18 samples picked `selected_threshold = 0.50` (`achieved_precision = 0.9444`, calibration `ECE = 0.0`), so `neuroroute` accepted every tier-0 graph (`escalation_rate = 0.0000`) instead of testing escalation recovery under a stricter threshold (`0.78`).
   - **Single-provider execution:** All models ran on Groq (`openai/gpt-oss-20b` and `openai/gpt-oss-120b`), so cross-provider error independence was not tested here.
