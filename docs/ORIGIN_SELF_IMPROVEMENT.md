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


## Proposal quality audit and human review

Run a static structure audit before human review:

```bash
python -m examples.audit_architect_proposals \
  --input data/architect_tasks/generated_proposals.jsonl
```

The report checks prompt length, Python syntax, number of test methods/assertions, duplicate prompts, duplicate reference implementations, and draft state. These checks are heuristic signals only and never approve a task automatically.

Record an explicit decision for one task:

```bash
python -m examples.review_architect_proposal \
  --input data/architect_tasks/generated_proposals.jsonl \
  --task-id count-vowels-normalized \
  --decision approve \
  --reviewer "reviewer-id" \
  --rationale "Reviewed prompt, edge cases, reference code, and test coverage."
```

An approval changes that task's provenance status to `reviewed` and records the reviewer, rationale, and timestamp both in the proposal and in an append-only review log. Rejected tasks are marked `rejected`. Only a task still in `draft` can receive a first decision; a new decision requires a deliberate manual reset.

## Isolated execution for generated code

The ordinary evaluator remains for trusted project-owned examples. For candidate or user-submitted Python code, use the separate Docker-backed evaluator:

```bash
python -m examples.evaluate_origin_code_sandboxed \
  --tasks data/code_tasks/your_tasks.jsonl \
  --solutions solutions.json \
  --timeout 5
```

It runs code and tests inside a container with:
- network disabled and no host bind mounts;
- read-only root filesystem and non-root UID;
- all Linux capabilities dropped and no-new-privileges;
- memory, CPU, process-count, file-size, and open-file limits;
- a container-side timeout supervisor and bounded source/output sizes.

Docker must be installed and its daemon running. The first run may need to pull the Python image. This is defense in depth, not a formally secure boundary: the host kernel, Docker daemon, and image remain trusted. For hostile multi-tenant execution, move this service to disposable VMs or microVMs with separate infrastructure and monitoring.

## Evaluation discipline

Do not treat the proposal audit or bundled tests as an intelligence score. Architect progress should be measured on independently authored, unseen tasks with hidden tests, repeated runs, and category/difficulty breakdowns. Never tune against the final held-out test set. Keep the model checkpoint and training data version attached to every evaluation report.
