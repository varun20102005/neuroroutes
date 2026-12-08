# NeuroRoute

Adaptive AI inference orchestration engine that routes each query through a task-specific execution graph of models, retrieval, tools, and evidence verifiers under explicit cost/latency budgets, escalating automatically when calibrated confidence falls below threshold.

- **Live Demo:** [TODO: add live Streamlit demo URL](https://example.com/neuroroute-demo)
- **Demo Video:** [TODO: add walkthrough video URL](https://example.com/neuroroute-video)

---

## Architecture

```mermaid
flowchart LR
    Q["User Query + Cost/Latency Budget"] --> SIG["Signal Extractor & Risk Gate"]
    SIG --> SC{"Semantic Cache (Bypass if Risky)"}
    SC -- "Hit" --> OUT["Answer + Full Trace"]
    SC -- "Miss" --> RTR["Two-Stage Router (Stage-1 Logistic + Stage-2 LLM Fallback)"]
    RTR --> PLN["Budget-Aware Graph Planner"]
    PLN --> EXE["Concurrent DAG Executor"]
    EXE --> VER["Evidence Checks (AST Math / Grounding / Verifier)"]
    VER --> CONF["Calibrated Confidence Check"]
    CONF -- "Confidence < Threshold (Up to Max Escalations)" --> PLN
    CONF -- "Accepted / Limit Reached" --> TRK["SQLite Tracker & CallCache"]
    TRK --> OUT
```

---

## Benchmark Results (`eval/results/RESULTS.md`)

Evaluated live (`USE_MOCK=false`, `seed = 42`) on **`24` test queries** (`8` ARC-Easy `simple_factual`, `8` SQuAD `document_question`, `8` GSM8K `math_problem`) after `router_train = 30`, `calibration = 18`, and pre-run embedder warm-up (`warmup_ms = 11005.58 ms`), using SQLite `CallCache` and exponential backoff retries on **Groq-only models** (`openai/gpt-oss-20b` + `openai/gpt-oss-120b` fallback).

| System | Accuracy | Correct / 24 | Cost / 1,000 Queries (USD) | p50 Latency (ms) | p95 Latency (ms) | Escalation Rate |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `always_small` | 0.7083 | 17 / 24 | $0.0864 | 0.72 | 0.83 | 0.0000 |
| `always_full_stack` | 0.8750 | 21 / 24 | $0.3467 | 5836.22 | 11809.93 | 0.0000 |
| `fixed_three_tier_cascade` | 0.7917 | 19 / 24 | $0.3054 | 1234.60 | 7066.57 | 0.2083 |
| `neuroroute` | 0.9167 | 22 / 24 | $0.1873 | 1215.84 | 6653.67 | 0.0000 |

### Plain Reading

- **Versus `always_full_stack`:** NeuroRoute cut cost by **`$0.1594` per 1,000 queries (`-46.0%`, `$0.1873` vs `$0.3467`)**, ran **4.8x faster at median latency (`1215.84 ms` vs `5836.22 ms` p50)**, and achieved **`0.9167` (`22/24`) accuracy vs `0.8750` (`21/24`)** (`8/8` ARC-Easy via `simple_fast`, `7/8` SQuAD via `doc_standard`, `7/8` GSM8K via `math_standard`).
- **Versus `always_small`:** NeuroRoute was **more accurate (`0.9167` vs `0.7083`, notably `7/8` vs `2/8` on SQuAD)**, but **worse on cost (`$0.1873` vs `$0.0864` per 1k, `2.17x` higher) and latency (`1215.84 ms` vs `0.72 ms` p50)**. Note that `always_small`'s `0.72 ms` p50 reflects sub-millisecond SQLite `CallCache` hits measured on local wall clock, whereas `neuroroute` executed live uncached calls on SQuAD/GSM8K prompts with `6000.0 ms` total backoff wait (`always_full_stack` had `36000.0 ms` backoff wait).
- **Escalation & Calibration Note:** On the small `18`-sample calibration split, split calibration selected `0.50` (`achieved_precision = 0.9444`), so NeuroRoute accepted every tier-0 graph (`escalation_rate = 0.0000`) rather than exercising escalation on these 24 queries. Full breakdown and caveats are in [RESULTS.md](eval/results/RESULTS.md).

---

## Mapping Expected Outputs to Implementation & Tests

| Expected Output | Implementation Files | Proving Tests |
| --- | --- | --- |
| **At least 3 components / models** | [neuroroute/graph.py](neuroroute/graph.py) (10-node library: small/mid/large LLMs, retriever, AST calculator, grounding & recompute checks, independent verifier, risk gate, confidence check), [neuroroute/tools.py](neuroroute/tools.py), [neuroroute/retrieval.py](neuroroute/retrieval.py) | [tests/test_graph.py](tests/test_graph.py) (`test_node_library_and_template_catalog_completeness`), [tests/test_tools.py](tests/test_tools.py) (`test_safe_calculate_arithmetic_and_security`, `test_grounding_check_detects_supported_and_unsupported_claims`), [tests/test_structure.py](tests/test_structure.py) (`test_trd_modules_import_cleanly`) |
| **Dynamic routing** | [neuroroute/signals.py](neuroroute/signals.py), [neuroroute/router.py](neuroroute/router.py), [neuroroute/graph.py](neuroroute/graph.py) (`GraphPlanner`) | [tests/test_router.py](tests/test_router.py) (`test_cold_start_label_covers_all_five_query_types`, `test_router_train_from_labelled_logs_predicts_stage1_and_persists`), [tests/test_graph.py](tests/test_graph.py) (`test_different_query_types_produce_different_graphs`, `test_tiny_vs_large_budget_selects_different_graphs_and_explains_rejections`), [tests/test_pipeline.py](tests/test_pipeline.py) (`test_france_simple_fast_pens_309_and_risky_paracetamol_safety`) |
| **Confidence estimation** | [neuroroute/confidence.py](neuroroute/confidence.py), [neuroroute/calibration.py](neuroroute/calibration.py), [neuroroute/executor.py](neuroroute/executor.py) | [tests/test_confidence.py](tests/test_confidence.py) (`test_sample_agreement_short_exact_vs_long_cosine`, `test_default_weights_and_trace_note_when_no_evidence_check`, `test_confidence_calibration_threshold_selection_ece_and_persistence`), [tests/test_calibration.py](tests/test_calibration.py) (`test_split_calibration_fits_selects_precision_threshold_computes_ece_and_saves`), [tests/test_executor.py](tests/test_executor.py) (`test_executor_skips_second_sample_when_strong_evidence_passes_and_compares_flag`) |
| **Cost and latency tracking** | [neuroroute/tracker.py](neuroroute/tracker.py), [neuroroute/config.py](neuroroute/config.py), [neuroroute/clients/base.py](neuroroute/clients/base.py), [neuroroute/pipeline.py](neuroroute/pipeline.py) | [tests/test_tracker.py](tests/test_tracker.py) (`test_tracker_records_calls_traces_and_stats`, `test_tracker_computes_cost_from_price_table_and_logs_trd_trace`, `test_tracker_stats_exclude_mock_warmup_and_cached_zero`), [tests/test_clients.py](tests/test_clients.py) (`test_groq_client_retries_429_and_separates_retry_wait`), [tests/test_pipeline.py](tests/test_pipeline.py) (`test_pipeline_no_cache_bypasses_call_cache_and_tracks_timings`) |
| **Automatic escalation** | [neuroroute/pipeline.py](neuroroute/pipeline.py), [neuroroute/executor.py](neuroroute/executor.py) | [tests/test_pipeline.py](tests/test_pipeline.py) (`test_pipeline_escalates_on_low_confidence_and_recovers`, `test_pipeline_stops_after_max_two_escalations_with_low_confidence_flag`), [tests/test_executor.py](tests/test_executor.py) (`test_executor_conditional_large_node_skips_when_confident_and_runs_when_low`) |
| **Measurable improvement over a fixed pipeline** | [eval/harness.py](eval/harness.py), [eval/baselines.py](eval/baselines.py), [eval/report.py](eval/report.py), [eval/results/RESULTS.md](eval/results/RESULTS.md) | [tests/test_eval.py](tests/test_eval.py) (`test_eval_harness_writes_csv_json_markdown_plots_and_uses_disk_cache`, `test_eval_records_api_failures_honestly_and_computes_breakeven`), [tests/test_scripts.py](tests/test_scripts.py) (`test_run_full_benchmark_end_to_end_with_mock_and_fake_datasets`) |

---

## Run in 5 Commands (Offline Mock & Live)

```powershell
pip install -r requirements.txt
$env:USE_MOCK="true"; python scripts/run_query.py "What is the capital of France?" --use-mock
python scripts/demo_queries.py --use-mock
python -m pytest -v
streamlit run app/dashboard.py
```

*(For live inference, copy `.env.example` to `.env`, set `GROQ_API_KEY`—and optionally `GEMINI_API_KEY`—set `USE_MOCK=false`, and omit `--use-mock`. Confirm `.env` is ignored in `.gitignore` and never commit API keys.)*

---

## Honest Limitations

- **Groq-only models in live benchmark:** Although `ClientRegistry` supports Gemini `large`/`verifier`, Gemini free-tier daily quota was exhausted (`20` requests/day HTTP `429`), so the live benchmark ran Groq-only (`openai/gpt-oss-20b` + `openai/gpt-oss-120b` fallback). Dual-provider verification independence was therefore not evaluated in live results.
- **Small 24-query test sample:** Results cover `24` test queries (`8` ARC-Easy, `8` SQuAD, `8` GSM8K) across `1` run with `0` risky test queries; small sample variance applies.
- **Confidence not yet calibrated on a large set:** Calibration fit used only `18` samples (`selected_threshold = 0.50` vs config default `0.78`), producing `0.0000` test escalations. Split calibration provides empirical precision targeting on the calibration distribution, not formal conformal distribution-free coverage guarantees.
- **Placeholder pricing & cache latency effect:** `config.yaml` marks `pricing_per_million` entries with `needs_manual_update: true`; `always_small` latency (`0.72 ms` p50) reflects local SQLite `CallCache` hits timed via wall clock rather than uncached API round-trips.
- **What was not built:** Speculative full-pathway escalation with cancellation (only parallel second-sample generation is built), code execution with unit tests, structured JSON-schema validation verifiers, open-ended graph synthesis outside the template library, vision/audio support, and a FastAPI multi-user serving endpoint (UI is single-node Streamlit).
