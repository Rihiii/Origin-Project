# ORIGIN Model Family

ORIGIN is developed as a family of independently evaluated specialist models
built on a shared, from-scratch model and training stack. The profiles in
`src/origin/model_family.py` describe specialization targets. A profile is
metadata, not a trained model or a downloadable checkpoint.

## Shared foundation

- ORIGIN tokenizer and vocabulary
- ORIGIN Transformer architecture and inference runtime
- training, checkpointing, experiment tracking, and evaluation utilities
- shared API authentication, usage accounting, and operational controls

## Specialist profiles

| Model ID | Display name | Focus | Current catalog status |
|---|---|---|---|
| `origin-architect` | Origin Architect | Programming and software engineering | First specialist |
| `origin-oracle` | Origin Oracle | Conversation, long-form generation, and deep analysis | Second specialist |
| `origin-scholar` | Origin Scholar | Education and knowledge explanation | Proposed |
| `origin-reasoner` | Origin Reasoner | Logic, mathematics, and reasoning | Proposed |
| `origin-creator` | Origin Creator | Creative writing and ideation | Proposed |
| `origin-companion` | Origin Companion | Natural conversation | Proposed |
| `origin-general` | Origin General | Broad general-purpose intelligence | Long-term |

Origin Architect is the first specialist, and Origin Oracle is the second specialist in the planned development order. The remaining names are proposals and can be renamed before their training work begins.

## Second release gate: Origin Oracle

Origin Oracle is intended to excel at:

- natural, nuanced multi-turn conversation
- coherent long-form writing with useful structure
- deep analysis of difficult questions and competing viewpoints
- synthesis and summarization across long context
- careful explanations that distinguish evidence, inference, and uncertainty

Oracle's evaluation must go beyond answer fluency. It should measure long-context
retention, factual consistency across long outputs, reasoning depth, source
faithfulness, and conversational continuity. It should not be treated as a
replacement for Origin Reasoner: Oracle emphasizes broad analytical discussion
and communication, while Reasoner will focus more narrowly on formal logic,
mathematics, and verifiable multi-step problem solving.

## How a specialist becomes available

1. Prepare a domain-specific dataset with documented provenance and quality checks.
2. Keep training, validation, and held-out test splits separate.
3. Train from ORIGIN's own initialization/checkpoint lineage; do not silently
   substitute a third-party pretrained language model.
4. Evaluate against specialist-specific held-out tasks and human review.
5. Save a versioned checkpoint and its tokenizer/configuration metadata.
6. Register the checkpoint with the API only after it passes release gates.

A specialist can initially be a separately fine-tuned checkpoint sharing the
same architecture and tokenizer. Later, parameter-efficient adapters or
independent model sizes may be considered, but only when supported by the
training implementation and measured results.

## API and iOS

The intended API contract uses model IDs such as `origin-architect` in the
chat-completions request. The API must return only models whose checkpoints
are configured, loadable, and marked available. Catalog profiles must never
be advertised as usable merely because their metadata exists.

The Swift app remains a client of the ORIGIN API. It selects a model ID and
sends it to the server; model weights and privileged API credentials stay on
the server.

## First release gate: Origin Architect

- executable Python programming benchmark
- later Swift and JavaScript benchmark suites
- debugging and repair tasks with regression tests
- multi-file project tasks evaluated in isolated workspaces
- Japanese requirement interpretation and multi-turn context tests
- held-out results and human review before release

The existing code-task runner is an early evaluation component, not yet a
secure sandbox. Untrusted candidate code must run in a separately isolated
environment before public use.
