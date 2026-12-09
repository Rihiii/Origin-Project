# ORIGIN self-improvement and Architect task proposals

## Current self-improvement loop

The current language-model self-improvement controller is bounded and validation-gated:

1. Diagnose token-level weaknesses on the training split.
2. Oversample existing training examples associated with weak target tokens.
3. Train a candidate model.
4. Compare candidate validation loss with the pre-update baseline.
5. Keep and optionally checkpoint an accepted candidate; otherwise restore the prior model state.
6. A campaign may repeat this process up to a configured limit and stops on the first rejected candidate.

Example:

```bash
python -m examples.self_improvement_demo
```

This is targeted optimization over existing examples. It does not autonomously discover new facts, understand semantic weaknesses, or guarantee broader intelligence gains. Validation loss is only a model-selection signal. Keep a separate final test set untouched.

## Architect task proposal generation

ORIGIN now includes a deterministic, project-authored proposal bank for programming tasks. The generator validates task metadata and executes only its bundled, trusted reference implementations against their bundled unit tests. It writes a proposal file only when every reference solution passes.

```bash
python -m examples.generate_architect_task_proposals \
  --output data/architect_tasks/generated_proposals.jsonl
```

The initial proposal bank covers fundamentals, algorithms, data structures, debugging, and refactoring. It includes implementation, debugging, and behavior-preservation cases.

### Important review gate

Generated proposals are always marked `review_status: draft`. A passing test suite verifies only the supplied examples; it cannot prove that a task is well specified, that its tests are complete, or that the reference solution is the only correct behavior.

Before production training:
- Review the prompt, expected behavior, edge cases, and reference implementation.
- Add independent tests, including boundary and adversarial cases.
- Check provenance and licensing.
- Only then explicitly update the review status to `reviewed`.
- Re-run dataset preparation and audit. SFT export remains blocked until every split is approved.

The proposal generator does not call an external model or API and does not claim that ORIGIN has independently invented the tasks. It is a controlled expansion of project-authored templates.

## Safety boundary

The current Python candidate evaluator uses a temporary subprocess and timeout. This is not a security sandbox: it does not prevent filesystem, process, or network access. Use only trusted project-authored code in CI. Before evaluating model-generated or user-submitted code, add a hardened isolated runner with OS-level restrictions and resource limits.

## Roadmap

1. Add an isolated execution service before running untrusted generated code.
2. Add a task-quality audit for ambiguity, coverage, duplicate solutions, and test strength.
3. Add human review records with reviewer identity and rationale.
4. Generate additional task families from approved specifications, then independently verify them.
5. Train a dedicated Architect checkpoint only after reviewed data is large and diverse enough.
6. Compare against untouched held-out tasks and retain rollback checkpoints.
7. Reuse the evaluation and quality gates for Origin Oracle, while maintaining separate specialist datasets and checkpoints.
