# ORIGIN Architect Completion Scorecard

## Purpose

This scorecard replaces informal percentage carry-forward with an evidence-based measure. A passing test count is evidence for verification coverage; it is not, by itself, evidence that product capability or model quality increased.

## Scoring rules

- Score each capability milestone as **0.0 (not implemented / no evidence)**, **0.5 (partially implemented or only bounded evidence)**, or **1.0 (implemented and acceptance-tested)**.
- Each milestone has a fixed weight within its phase. The phase score is the weighted sum divided by the sum of its milestone weights.
- The overall score is the weighted sum of phase scores divided by the total phase weights.
- A test-only change may improve the verification subcriterion for the capability it exercises, but must not increase the implementation subcriterion unless it demonstrates a newly supported behavior.
- Benchmark consistency, unit-test count, synthetic corpus size, and documentation volume are reported separately. None is a proxy for model intelligence, language quality, or production readiness.
- A score can decrease when an audit discovers a missing capability, an invalid assumption, or a previously overstated milestone.
- Scope changes require an explicit versioned update to this file. Do not silently change the denominator to make the percentage rise.

## Evidence gates

A milestone can be marked 1.0 only when all applicable evidence exists:
1. implementation is present on the experimental branch;
2. positive tests exercise the supported behavior;
3. negative/adversarial tests reject invalid behavior;
4. the relevant CI workflow succeeds on the exact commit;
5. known limitations are documented.

For model-facing capabilities, additionally require a reproducible evaluation against a reviewed, held-out dataset. Fixed-reference answer consistency is not a model-quality benchmark.

## Phase inventory and weights

The following top-level weights are the initial project accounting model. They can be refined only through a documented scope revision.

| Phase | Weight | Completion evidence required |
|---|---:|---|
| Proof engine and deterministic reasoning | 25 | Rule coverage, scope correctness, semantic checks, adversarial trace validation |
| Architect model and training pipeline | 25 | Reproducible data pipeline, reviewed corpora, stable training, held-out evaluation |
| Inference/runtime and API | 15 | Connected inference runtime, request lifecycle, error handling, resource controls |
| Conversation and tool orchestration | 15 | Context handling, tool routing, safety boundaries, multi-turn evaluation |
| Memory, persistence, and user state | 8 | Durable state model, retrieval/update behavior, privacy and isolation tests |
| Evaluation, observability, and operations | 7 | Reproducible benchmarks, telemetry, regression gates, operational runbooks |
| Integration and release readiness | 5 | End-to-end integration, security review, deployment and rollback validation |
| **Total** | **100** | |

## Current status

- Previous conversational estimates (**overall 24%, proof engine 80%**) are retained only as historical reference points. They were not computed from a documented weighted inventory and must not be treated as audited scores.
- The audited milestone baseline is published in `docs/ARCHITECT_COMPLETION_BASELINE_2026-12-14.md`; the current evidence-based estimate is 45.10% overall and 85% for the proof-engine phase.
- Current known constraints: the proof-trace evaluator is bounded, Taskbench's 19/19 result is fixed-reference consistency only, synthetic corpus review is incomplete, and the production inference runtime is not connected.
- No PR merge, deployment, or production integration is authorized by this scorecard.

## Change log

- 2026-12-14: Introduced weighted, evidence-gated scoring rules after identifying that repeated percentage carry-forward concealed actual progress and overstated precision. Added a cross-rule existential-witness / implication-discharge regression pipeline; CI result pending at the time of this entry.

## Latest verification snapshot

- 2026-12-14: Added a nested existential-witness audit combining two ordered witness scopes, universal elimination/introduction, equality replacement, and post-discharge visibility checks. Workflow #474, run `49237174033`, commit `7024279a5427406a68649c73d21e85c6aa008ca4`: 419 unit tests passed; fixed-reference Taskbench 19 scored / 19 passed / 0 failed / 2 skipped. This expands verified cross-rule composition coverage but does not change the implementation milestone or phase score by itself.

- Workflow #443, run 49230137791, test commit `2995b713e647c242accfb75a451efebe518e0b01`: 367 unit tests passed; fixed-reference Taskbench 19 scored / 19 passed / 0 failed / 2 skipped.
- Workflow #444, run 49230662177, test commit `d7f902bae3f8d8c93f5f0aa29a915df2f1e83288`: 375 unit tests passed; fixed-reference Taskbench 19 scored / 19 passed / 0 failed / 2 skipped. Eight tests expanded verified finite-relation rule coverage; the proof-engine score moved from 80% to 85% because the audited adversarial-coverage milestone advanced from 0.5 to 0.75, not because the test count alone increased.
- This verifies the existential-scope / universal-introduction interaction regressions. The tests do not by themselves increase implementation capability scores.
- The first weighted milestone inventory is published in `docs/ARCHITECT_COMPLETION_BASELINE_2026-12-14.md`.
