# NeuroRoute: Technical Requirements Document (TRD)

Hackathon project, prepared November 30, 2026. Save this file as docs/TRD.md in the repository so the build agent can read it.

## 1. Architecture

A query goes to the signal extractor, then the semantic cache check, then the router and planner, then execution of the chosen pathway, then the confidence module. The confidence module either escalates to the next tier or terminates with the answer. The tracker records every step. An offline loop uses the logs to retrain the router and recompute calibration.

Flow: Query, Signals and risk gate, Cache check, Query-type router, Budget-aware graph planner (composes an execution graph from the node library), Execute graph, Evidence checks and confidence, then Escalate (planner picks the next-stronger graph) or Return answer, with the Tracker logging every step.

## 2. Tech stack

- Language: Python 3.11.
- Core: a plain Python package named neuroroute, so the dashboard and the benchmark harness call the same code.
- API (optional): FastAPI exposing a route endpoint.
- Dashboard: Streamlit, for speed and easy free hosting.
- Embeddings: sentence-transformers with a small local model, running on CPU.
- Vector store: FAISS (faiss-cpu) or a plain numpy cosine search.
- Router classifier: scikit-learn logistic regression on embeddings plus hand-built features.
- Models, set through environment variables so they can be swapped:
  - Small and mid: Groq-hosted open models (one small, one 70B-class). Check Groq's current model list and rate limits before choosing.
  - Large and verifier: a second provider, for example the Gemini API free tier, so the verifier is independent of the answering model. If no second key is available, use two different Groq models and state that limitation.
- Storage: SQLite for the call cache and the query log.
- Charts: matplotlib or plotly.
- Deployment: Streamlit Community Cloud or Hugging Face Spaces for a public link.

## 3. Repository structure

- neuroroute/config.py: models, prices and thresholds, loaded from environment and a YAML file.
- neuroroute/clients/: one wrapper per provider returning text, token counts and latency.
- neuroroute/tracker.py: metering and SQLite logging.
- neuroroute/signals.py: feature extraction and risk gate.
- neuroroute/router.py: classifier, ambiguity fallback and pathway planner.
- neuroroute/retrieval.py: chunking, embedding and search.
- neuroroute/graph.py (node library, pathway templates, budget-aware planner), neuroroute/tools.py (safe arithmetic tool and check helpers), and neuroroute/executor.py (runs the graph and handles parallel nodes).
- neuroroute/confidence.py: signal computation, calibration and threshold selection.
- neuroroute/pipeline.py: the full loop with escalation.
- neuroroute/cache.py: call cache and optional semantic cache.
- eval/: dataset loaders, baselines, harness and report generation.
- app/dashboard.py: Streamlit app.
- tests/: unit tests and a smoke test with mocked clients.
- docs/: PRD.md and TRD.md.

## 4. Component specifications

### 4.0 Execution graph and node library

The system composes a pathway from components instead of choosing a model size. A pathway is a small directed graph of nodes, and independent nodes run in parallel. This replaces the fixed small, mid, large ladder.

Node library:

- llm_small, llm_mid, llm_large: model calls with known price and latency.
- retriever: vector search returning passages and similarity scores.
- calculator_tool: evaluates arithmetic expressions safely.
- grounding_check: checks each claim in an answer against the retrieved passages.
- math_recompute_check: recomputes a math answer independently and compares it.
- independent_verifier: a model from a different provider that judges the answer.
- risk_gate: flags high-risk queries and forces mandatory verification.
- confidence_check: combines evidence signals into a calibrated probability.

Pathway templates (6 to 8 in total, parameterised by model choice):

| Query type | Graph |
| --- | --- |
| Simple factual | llm_small, then confidence_check |
| Document question | retriever, then llm_mid, then grounding_check |
| Math problem | llm_small, then calculator_tool, then math_recompute_check |
| Complex reasoning | llm_mid, then independent_verifier, then llm_large only if confidence is low |
| Risky question | risk_gate, then llm_mid, then mandatory independent_verifier |

Planner algorithm:

1. Take the query type from the router.
2. List the candidate templates for that type, plus a stronger variant of each.
3. Estimate cost, latency and expected accuracy for each, using tracker averages and benchmark statistics per query type.
4. Remove candidates that exceed the user's cost or latency budget.
5. Pick the candidate with the highest expected accuracy, breaking ties by lower cost.
6. Return the graph plus the rejected candidates with reasons, so the trace can show them.

Scope note: the planner chooses among templates built from the node library. It does not search arbitrary graphs. This keeps the system reliable and benchmarkable, and it still shows that different queries produce different graphs.

Safety note: the calculator tool must never call eval or exec on model output. Parse the expression with Python's ast module and allow only numbers and basic arithmetic operators. Anything else is rejected and the node reports failure.

### 4.1 Signals and risk gate

- Features: token length, presence of numbers and operators, reasoning keywords (calculate, prove, compare, why), references to documents or provided context, and the query embedding.
- Retrieval signal: top similarity score against the document store. A high score suggests the query needs retrieval.
- Risk gate: keyword and regex rules, plus a small classifier, for medical, legal, financial and irreversible-action queries. A positive result forces the verifier on.

### 4.2 Router

- Stage 1: logistic regression predicts the query type (easy factual, document question, math, complex reasoning, risky) with a probability. If the top probability is at least 0.6, accept it. This costs almost no time.
- Stage 2: if the top probability is below 0.6, call the small Groq model once with a strict JSON prompt asking for the query type and whether retrieval is needed. Record this call as router overhead.
- Cold start: before enough logs exist, use rule-based labels. After benchmark runs, train on the real label, which is the cheapest pathway template that answered correctly.
- The router never verifies itself per query. Wrong routes are caught by the confidence check and escalation.

### 4.3 Planner and executor

- A pathway is a small directed graph of nodes from the node library in section 4.0, not a fixed model tier.
- Retrieval and any independent step run concurrently, using asyncio or threads.
- Budget mode: the planner filters out pathways whose estimated cost or latency exceeds the user's budget, picks the highest expected-accuracy pathway left, and records what it rejected and why. Expected accuracy per query type and template comes from benchmark statistics on the router-training split, with stated prior defaults until data exists.

### 4.4 Confidence

- Signal A, sample agreement: generate two answers (one at temperature 0, one slightly higher), normalise them and compare. Use normalised exact match for short answers and embedding cosine similarity for longer text.
- Signal B, grounding: for the retrieval path, the similarity between the answer and the retrieved passages.
- Signal C, verifier score: the verifier model returns a JSON verdict (supported, unsupported or unsure) and a score. Used on the hard and risky paths.
- Combine the signals with a logistic regression fitted on a held-out calibration split, using objective correctness as the label. The output is a probability of being correct.
- Choose the acceptance threshold on the calibration split so that accepted answers meet a target precision (for example 0.90). Report expected calibration error.
- Describe this honestly as split calibration with a risk-control threshold. Do not call it formal conformal prediction unless you implement and test it as such.
- The easy path must use a cheap check (sample agreement) so it does not add a large-model call.

Task-specific evidence checks (added after technical review). Sample agreement and a verifier verdict can both be wrong, so confidence also uses checks that produce evidence:

- Math: a model writes an arithmetic expression for the problem, the calculator tool computes it, and the result is compared with the answer. A mismatch lowers confidence sharply.
- Document question answering: split the answer into claims and check each against the retrieved passages. Unsupported claims lower confidence and are listed in the trace.
- Factual and reasoning questions without a checkable form: fall back to sample agreement plus the independent verifier, and say in the trace that no evidence check was available.
- Calibration still uses real correctness labels. Each check's output is one input to the calibrated combiner, not a verdict by itself.
- Not in scope for the first version: code execution against tests and structured-extraction schema validation.

### 4.5 Escalation

- Escalation moves to the next-stronger template for the same query type, chosen by the planner. For example, a math graph escalates by adding an independent verifier, then a stronger model. There is no fixed tier ladder.
- If confidence is below the threshold, run the next-stronger graph. The earlier answer is passed only to the verifier for comparison.
- Maximum two escalations. At the top tier, if confidence is still low, return the answer with a low-confidence flag.
- Speculative mode (P2): start the next tier in parallel and cancel it if the current tier passes.

### 4.6 Tracker

- Per call: provider, model, input tokens, output tokens, latency and computed cost from a price table in the config.
- Per query: route, signals, confidence, escalations, total cost, total latency, router time and outcome.
- Prices in the config are placeholders. Fill them from each provider's current pricing page before reporting any cost number.

### 4.7 Cache and learning loop

- Call cache keyed by a hash of provider, model, prompt and temperature, stored in SQLite, so benchmark reruns are free and repeatable.
- Semantic cache (P2): store validated answers with confidence and expiry. Never reuse them for risky queries.
- Learning loop: after a benchmark run, build router training labels from the logs, retrain the classifier, and rerun on a held-out split to show before and after.

## 5. Trace schema (example)

```json
{
  "query_id": "q_0042",
  "signals": {"difficulty": 0.81, "needs_retrieval": false, "risk": 0.05},
  "router": {"tier": "hard", "prob": 0.74, "llm_fallback_used": false, "router_ms": 6},
  "steps": [
    {"name": "generate", "model": "small", "tokens_in": 120, "tokens_out": 210, "ms": 310, "cost": 0.00002},
    {"name": "confidence", "value": 0.41, "threshold": 0.78, "decision": "escalate"},
    {"name": "generate", "model": "large", "ms": 1400, "cost": 0.0009},
    {"name": "verify", "model": "verifier", "verdict": "supported", "ms": 700}
  ],
  "final": {"confidence": 0.92, "total_cost": 0.00112, "total_ms": 2480, "escalations": 1}
}
```

The numbers above are illustrative only, not results. When you implement the graph planner, extend the trace with the chosen graph, the query type, and the rejected candidate graphs with reasons.

## 6. Evaluation design

- Datasets with objective answers: ARC-Easy or simple factual QA for easy queries, SQuAD-style passages for document questions, and GSM8K for hard reasoning. Add a small hand-written set of risky queries to test the risk gate.
- Size: about 200 queries for the main run, split into router-training, calibration and test sets with no overlap and a fixed random seed.
- Mix: report one realistic mix (for example 60 percent easy, 25 percent medium, 15 percent hard) and a sensitivity sweep across mixes to find the break-even point.
- Systems compared: always-small, always-large, always-full-stack (the main baseline), a static rule router, a fixed three-tier cascade, and NeuroRoute with the dynamic graph planner.
- Metrics: accuracy, cost per 1,000 queries, p50 and p95 latency, escalation rate, router overhead share, calibration error, and risk-gate catch rate.
- Ablations: replace the graph planner with the fixed cascade, remove the task-specific evidence checks, remove calibration, remove escalation, remove the risk gate, and remove the learned router, to show what each contributes.
- Settings: temperature 0 for the main answer, identical queries for every system, and three runs to show variance.

## 7. Failure handling

- Wrap every API call with retry, exponential backoff and a timeout.
- On provider failure, fall back to the next available model and log it.
- Cache every successful call so a crash does not lose progress.
- Keep rate-limit retry time out of reported latency, or report it separately.

## 8. Deployment and security

- API keys only in environment variables or the host's secret store, never in the repository.
- Public demo link with a per-session query limit to protect free-tier quotas.
- A recorded demo video as a backup in case a live service fails during judging.

## 9. Testing

- Unit tests for signals, router thresholds, planner budget filtering and cost computation.
- A mocked-client integration test covering a full escalation path.
- One smoke test against the real APIs with three queries.

## 10. Build order if time is short

1. Clients, tracker and cache first. Nothing else can be measured without them.
2. Signals, router, executor, confidence and escalation, to get the full route working end to end.
3. A small evaluation run early, so you see real numbers before polishing.
4. Calibration and the dashboard once the numbers look sensible.
5. Learning loop, semantic cache and speculative mode only with spare time.
