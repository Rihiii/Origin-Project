# Origin Architect: programming specialization

Origin Architect is the first ORIGIN specialist. It must be trained from ORIGIN's
own initialization/checkpoint lineage; this benchmark and its metadata do not
represent a trained coding model.

## Capability taxonomy

Executable Python tasks are labeled along three independent dimensions:

- Category: fundamentals, algorithms, data structures, debugging, testing,
  refactoring, software design, and multi-file work.
- Difficulty: easy, medium, and hard.
- Task type: implementation, debugging, testing, and refactoring.

The evaluator reports overall pass rate and separate breakdowns by each label.
This helps identify gaps hidden by a single aggregate score. Existing task files
remain compatible: missing labels default to fundamentals/easy/implementation.

## Dataset and evaluation rules

1. Keep training examples separate from validation and held-out evaluation tasks.
2. Never train on the held-out tests or candidate solutions used for final scoring.
3. Include edge cases, boundary conditions, invalid inputs, and regression tests.
4. Record source, license/permission, authoring method, and review status for each
   future dataset release.
5. Review prompt clarity and test adequacy; passing supplied tests is not proof
   of general correctness.
6. The current subprocess runner has a timeout but is not a security sandbox.
   Do not execute untrusted model output on a machine with sensitive data.

## Current implementation status

- Python unittest execution with timeouts: implemented.
- JSONL task validation: implemented.
- Category/difficulty/task-type labels: implemented.
- Score breakdown by all three dimensions: implemented.
- Large, independently reviewed benchmark: not yet prepared.
- Multi-file isolated-workspace benchmark: not yet implemented.
- Swift and JavaScript execution evaluators: not yet implemented.
- Secure sandbox for generated code: not yet implemented.

## Next milestones

1. Expand a reviewed Python benchmark across all categories and difficulties.
2. Add static quality checks and stronger edge-case/regression evaluation.
3. Build debugging tasks with a deliberately faulty starting implementation.
4. Add repository-level multi-file tasks in disposable isolated workspaces.
5. Prepare Architect-specific supervised examples and train/validation/test splits.
6. Train a checkpoint and measure held-out performance before exposing it as an
   available API model.
