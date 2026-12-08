# NeuroRoute Benchmark Report

- **Mode:** `live`
- **Single-provider fallback:** `False`
- **Seed / Runs:** `42` / `1`
- **Split sizes:** `{'router_train': 30, 'calibration': 18, 'test': 24}`
- **Pricing notice:** `config.yaml` uses placeholder prices (`needs_manual_update: true`); update from provider pricing pages before reporting live cost claims.

## Main System Comparison

| System | Accuracy | Cost / 1k ($) | p50 (ms) | p95 (ms) | Escalation Rate | Router Overhead | ECE | Risk Catch | Failures |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| always_small | 0.708 | 0.0864 | 0.7 | 0.8 | 0.000 | 0.000 | 0.292 | N/A | 0 |
| always_full_stack | 0.875 | 0.3467 | 5836.2 | 11809.9 | 0.000 | 0.000 | 0.125 | N/A | 0 |
| fixed_three_tier_cascade | 0.792 | 0.3054 | 1234.6 | 7066.6 | 0.208 | 0.000 | 0.075 | N/A | 0 |
| neuroroute | 0.917 | 0.1873 | 1215.8 | 6653.7 | 0.000 | 0.000 | 0.028 | N/A | 0 |

## Traffic-Mix Break-Even Analysis

- Break-even point was not crossed across the evaluated 5%–85% hard-traffic sweep.
