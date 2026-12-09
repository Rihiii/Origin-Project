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
- Deterministic train/validation/test task splitting: implemented.
- Exact duplicate and cross-split leakage audit: implemented (does not detect paraphrases).
- Per-task provenance and review-status tracking: implemented.
- Initial eight-task original-draft benchmark source: added; requires human review before training.
- Large, independently reviewed benchmark: not yet prepared.
- Multi-file isolated-workspace benchmark: not yet implemented.
- Swift and JavaScript execution evaluators: not yet implemented.
- Secure sandbox for generated code: not yet implemented.

## Dataset preparation commands

The initial task source is `data/architect_tasks/source.jsonl`. It contains
eight original draft tasks across fundamentals, algorithms, data structures,
debugging, and refactoring. Their provenance status is deliberately `draft`,
not `reviewed`; do not use them for production training until a human has
checked the prompts, reference solutions, tests, and licensing metadata.

Prepare task-level splits from a source JSONL file:

```bash
python -m examples.prepare_origin_code_tasks prepare \
  --input data/architect_tasks/source.jsonl \
  --output-dir data/architect_tasks/splits \
  --seed 42
```

Audit an existing split directory:

```bash
python -m examples.prepare_origin_code_tasks audit \
  --split-dir data/architect_tasks/splits
```

Each task must include a syntactically valid Python `reference_solution` and a
`provenance` object with `source`, `license`, `authoring_method`, and
`review_status`. Missing fields are explicitly marked as unspecified or
unreviewed. The audit blocks the ready-for-training signal when provenance is
incomplete or tasks are not marked reviewed. It also detects exact duplicates
independent of task IDs and answer metadata, but cannot detect paraphrase or
semantic leakage.

After a human has reviewed every task and its provenance, export the three
splits to the existing ORIGIN assistant-only dialogue SFT format:

```bash
python -m examples.prepare_origin_code_tasks export-sft \
  --split-dir data/architect_tasks/splits \
  --output-dir data/architect_tasks/sft
```

This command refuses to export if the audit has warnings or errors. The resulting
directory can be passed to `python -m examples.train_origin_sft --split-dir
data/architect_tasks/sft`. Only the train split is used for gradient updates;
validation and test remain separated by the existing dialogue SFT pipeline.

## Next milestones

1. Human-review the eight initial tasks and correct any issues before changing their review status.
2. Expand a reviewed Python benchmark across all categories and difficulties.
3. Add static quality checks and stronger edge-case/regression evaluation.
4. Add repository-level multi-file tasks in disposable isolated workspaces.
5. Prepare Architect-specific supervised examples and train/validation/test splits.
6. Train a checkpoint and measure held-out performance before exposing it as an
   available API model.
