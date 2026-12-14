# ORIGIN Architect audited completion baseline — 2026-12-14

## Result

**Overall: 45.10% (display as 45%)**  
**Proof engine and deterministic reasoning: 85%**

This is the first baseline calculated from the weighted phase inventory in `ARCHITECT_COMPLETION_SCORECARD.md`. It is a scope-completion estimate, not a model-quality score. The previous 24% overall estimate was not calculated from a documented inventory and is not directly comparable.

## Calculation method

Each phase has five equally weighted capability milestones. Each milestone is scored:
- 0.0 — absent or no evidence;
- 0.25 — only a narrow scaffold or limited evidence;
- 0.5 — partially implemented / bounded prototype;
- 0.75 — broad implementation with material gaps;
- 1.0 — implemented and acceptance-verified for its stated scope.

Phase score = average of its five milestone scores.  
Overall = sum(phase weight × phase score) / 100.

A passing unit-test count does not directly increase a capability score. Model-facing milestones require reviewed held-out data before they can be considered complete. Production integration is scored separately from local code existing in the repository.

## Audited milestone inventory

### 1. Proof engine and deterministic reasoning — weight 25; phase score 85%; contribution 21.25 points

| Milestone | Score | Evidence and limitation |
|---|---:|---|
| Finite-domain formula representation and semantic evaluation | 1.0 | Predicate formula evaluator and finite-model semantic checks exist; bounded finite domains only. |
| Inference-rule implementation | 0.5 | Multiple propositional, equality, relation, and quantifier rules exist; this is not a general-purpose theorem prover. |
| Assumption and existential-witness scope lifecycle | 1.0 | Nested scope composition, ordered discharge, visibility, and witness-leak rejection have regression coverage. |
| Quantifier freshness and capture-avoiding equality substitution | 1.0 | Alpha-renaming and eigenvariable constraints have targeted tests, including nested binders. |
| Broad adversarial and semantic coverage | 0.75 | Exhaustive finite-model checks, nested scope and equality-capture mutations, plus positive/negative audits for reflexivity, symmetry, transitivity, inverse, composition, and inclusion rules. Broader cross-rule matrix and larger proof traces remain incomplete. |

### 2. Architect model and training pipeline — weight 25; phase score 30%; contribution 7.50 points

| Milestone | Score | Evidence and limitation |
|---|---:|---|
| Dataset ingestion, deterministic splits, provenance gates | 1.0 | Preparation, leakage checks, provenance metadata, and reviewed-status gates are implemented. |
| Independently reviewed training corpus | 0.0 | Initial original task source remains draft/unreviewed; synthetic corpus review is incomplete. |
| Reproducible Architect training orchestration | 0.5 | End-to-end training, reporting, resume, and validation gates exist; run quality is not yet reliable. |
| Stable, capable Architect checkpoint | 0.0 | The latest noted candidate was poor (18.36% benchmark accuracy with Japanese generation issues); no checkpoint is accepted as capable. |
| Independently reviewed held-out capability evaluation | 0.0 | Benchmark infrastructure exists, but a sufficiently large reviewed benchmark is not ready. |

### 3. Inference/runtime and API — weight 15; phase score 30%; contribution 4.50 points

| Milestone | Score | Evidence and limitation |
|---|---:|---|
| Local API and authentication foundation | 0.5 | API service and key-based access paths are documented/implemented; this is not proof of live production inference. |
| Local checkpoint loading and inference adapters | 0.5 | Native and PyTorch backend paths are documented in the repository; usable, trained production checkpoint is not established. |
| Production inference runtime connected | 0.0 | The deployed service still reports inference runtime not connected; auth/usage handling is not model inference. |
| Runtime reliability and resource safeguards | 0.25 | Some local locking, timeouts, and bounded execution exist; production load/recovery evidence is missing. |
| Secret handling and user isolation | 0.25 | API-key separation and documented secret boundaries exist; full deployed end-to-end isolation audit is not complete. |

### 4. Conversation and tool orchestration — weight 15; phase score 35%; contribution 5.25 points

| Milestone | Score | Evidence and limitation |
|---|---:|---|
| Reasoning planner and Architect role decomposition | 0.5 | Planner/reviewer-oriented reasoning flow exists; quality remains model-dependent. |
| Candidate generation and project analysis | 0.5 | Model-backed candidate generation and source/project analysis are implemented; generation quality is not established. |
| Trusted execution, repair loop, and verification feedback | 0.5 | Host-supplied task metadata and evaluator feedback support bounded repair; evaluator scope is limited. |
| Multi-turn conversation runtime integration | 0.25 | Persistent reasoning runtime and conversation components exist in code; production connection is not demonstrated. |
| Live ORIGIN Chat integration | 0.0 | The inference runtime is not connected to the deployed ORIGIN Chat path. |

### 5. Memory, persistence, and user state — weight 8; phase score 40%; contribution 3.20 points

| Milestone | Score | Evidence and limitation |
|---|---:|---|
| Durable conversation history | 0.5 | Persistent conversation runtime/store exists; production use is not verified. |
| Explicit memory storage | 0.5 | Memory store implementation exists; end-to-end user experience is not complete. |
| Verified Architect lesson persistence | 0.5 | Lesson store and verified lesson concepts exist; coverage and lifecycle remain bounded. |
| Retrieval/update behavior | 0.5 | Runtime wires memory and lesson retrieval into reasoning; broad retrieval quality evaluation is missing. |
| Production tenant isolation and privacy audit | 0.0 | No complete production end-to-end isolation/privacy audit has been recorded. |

### 6. Evaluation, observability, and operations — weight 7; phase score 45%; contribution 3.15 points

| Milestone | Score | Evidence and limitation |
|---|---:|---|
| Automated regression CI | 1.0 | Experimental branch CI runs the unit suite and Taskbench audit. |
| Reproducible task/benchmark infrastructure | 0.5 | Task manifests, hashes, split-aware evaluation, and comparison tooling exist; benchmark quality is constrained by dataset review. |
| Experiment and training audit records | 0.5 | Training reports and experiment registry/audit paths exist; full experiment governance remains incomplete. |
| Production telemetry and alerting | 0.25 | Some run reports and diagnostic outputs exist; continuous production telemetry/alerting is not evidenced. |
| Operational runbooks and incident/recovery evidence | 0.0 | Complete production operations and recovery runbooks are not established. |

### 7. Integration and release readiness — weight 5; phase score 5%; contribution 0.25 points

| Milestone | Score | Evidence and limitation |
|---|---:|---|
| ORIGIN Chat end-to-end integration | 0.0 | Not connected. |
| Deployed inference service integration | 0.0 | Not connected. |
| iOS/native client integration | 0.0 | Not completed for this Architect runtime. |
| Security review and release validation | 0.25 | Some design constraints and CI gates exist; no complete release/security review. |
| Deployment, rollback, and production acceptance | 0.0 | Not performed; merge/deploy remains unauthorized. |

## Weighted calculation

| Phase | Weight | Phase score | Weighted contribution |
|---|---:|---:|---:|
| Proof engine | 25 | 85% | 21.25 |
| Model and training | 25 | 30% | 7.50 |
| Inference/runtime | 15 | 30% | 4.50 |
| Conversation/tool orchestration | 15 | 35% | 5.25 |
| Memory/persistence | 8 | 40% | 3.20 |
| Evaluation/operations | 7 | 45% | 3.15 |
| Integration/release | 5 | 5% | 0.25 |
| **Total** | **100** | | **45.10%** |

## Confidence and change control

- Confidence: medium. The inventory is based on current repository code, project documentation, known training/evaluation results, and deployment status. Some operational and production milestones remain unverified and are therefore scored conservatively.
- This is a scope-completion score, not a claim that ORIGIN is 44% as intelligent as a commercial model.
- The score can fall when new audits reveal missing behavior. It can rise only when milestone evidence changes.
- The latest CI result at this baseline: Workflow #443, commit `2995b713e647c242accfb75a451efebe518e0b01`, 367 unit tests passed; Taskbench 19 scored / 19 passed / 0 failed / 2 skipped. This validates the bounded regression suite only; it does not independently increase model-quality milestones.
- No merge, production deployment, ORIGIN Chat integration, or retraining is authorized by this baseline.
