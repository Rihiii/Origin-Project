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
6. The original subprocess runner has a timeout but is not a security sandbox. The Docker runner adds network isolation, a read-only root filesystem, resource limits, and dropped capabilities, but Docker and the host kernel remain trusted. Do not run hostile multi-tenant code on a shared host.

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
- Multi-file Python workspace benchmark: implemented with path validation, ephemeral workspace materialization, cross-module imports, and Docker-backed execution; candidate code and tests still share one runtime.
- Swift and JavaScript execution evaluators: not yet implemented.
- Docker resource-limited runner for generated Python: implemented as defense in depth; it is not a formal VM or tamper-proof hidden-test boundary.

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


## Reproducible held-out benchmark runs

The sandboxed benchmark runner records the exact task manifest hash, solution
hashes, optional checkpoint SHA-256, split label, task-level results, and
category/difficulty/task-type breakdowns. It refuses to compare reports made
from different task manifests or different split labels.

First create a JSON object that maps each task ID to the candidate's Python
source. The source may come from an ORIGIN checkpoint or another explicitly
identified candidate; this CLI does not itself claim to generate code from a
checkpoint.

Run against validation tasks during development:

```bash
python -m examples.benchmark_origin_architect \
  --tasks data/architect_tasks/splits/validation.jsonl \
  --solutions candidate_solutions.json \
  --split validation \
  --checkpoint checkpoints/origin-architect.pt \
  --output reports/architect-validation.json
```

The benchmark can also generate candidate code directly from an ORIGIN PyTorch
checkpoint. This is the preferred end-to-end path once an Architect checkpoint
has actually been trained:

```bash
python -m examples.benchmark_origin_architect \
  --tasks data/architect_tasks/splits/validation.jsonl \
  --split validation \
  --checkpoint checkpoints/origin-architect.pt \
  --device cpu \
  --max-new-tokens 256 \
  --generated-solutions-output reports/architect-generated.json \
  --output reports/architect-validation.json
```

This direct mode uses deterministic greedy generation and stores the generated
source mapping separately. It currently supports the ORIGIN PyTorch checkpoint
format. If the checkpoint is untrained or undertrained, the generated code may
be unusable; a benchmark report is still a measurement, not proof of capability.

After the candidate is frozen, evaluate the held-out test tasks once:

```bash
python -m examples.benchmark_origin_architect \
  --tasks data/architect_tasks/splits/test.jsonl \
  --solutions frozen_candidate_solutions.json \
  --split test \
  --checkpoint checkpoints/origin-architect.pt \
  --output reports/architect-test.json
```

Compare two runs only when they use the exact same task manifest and split:

```bash
python -m examples.compare_origin_architect_benchmarks \
  --baseline reports/architect-before.json \
  --candidate reports/architect-after.json \
  --output reports/architect-comparison.json
```

A comparison reports task-level improvements and regressions, not just the
aggregate pass-rate delta. An improved aggregate score can still hide
regressions on individual tasks. A zero net change may also conceal one
improvement and one regression.

The runner uses Docker isolation and returns an incomplete result if Docker is
unavailable or any solution is missing. The optional checkpoint hash is an
identity marker only: the CLI does not prove that the solution JSON was
generated by that checkpoint. A large, independently authored and reviewed
benchmark still needs to be prepared before treating any score as meaningful.


## Validation-gated checkpoint promotion

After comparing baseline and candidate runs on the same validation manifest,
the promotion command can copy the candidate checkpoint into the selected
production path only if:
- the candidate's validation pass rate is strictly higher;
- no previously passing task regresses;
- both report checkpoint hashes match the actual checkpoint files;
- both reports use the same validation task manifest.

The final test split is rejected by this command and cannot be used for
checkpoint selection.

```bash
python -m examples.promote_origin_architect_checkpoint \
  --baseline-checkpoint checkpoints/architect-baseline.pt \
  --candidate-checkpoint checkpoints/architect-candidate.pt \
  --baseline-report reports/architect-before.json \
  --candidate-report reports/architect-after.json \
  --destination checkpoints/architect-approved.pt \
  --report reports/architect-promotion.json
```

This is a conservative validation-set gate, not a guarantee of general
correctness. The promoted checkpoint still requires a final, one-time held-out
test evaluation.


## End-to-end Origin Architect training

A complete orchestration command now connects the reviewed task dataset to
PyTorch SFT and a generated-code validation benchmark. It refuses to train
unless every source task has explicit source/license/authoring metadata and
`review_status: "reviewed"`. It does not silently approve draft proposals.

Review source tasks with the proposal review workflow first. Then run:

```powershell
python -m examples.train_origin_architect \
  --tasks data/architect_tasks/source.jsonl \
  --work-dir data/architect_training \
  --checkpoint checkpoints/origin-architect.pt \
  --report reports/architect-training-pipeline.json \
  --device auto \
  --epochs 3 \
  --batch-size 16 \
  --context-size 256
```

The pipeline:
1. Creates deterministic task-level train/validation/test splits.
2. Blocks on incomplete provenance or unreviewed tasks.
3. Exports the approved tasks to assistant-only SFT dialogues.
4. Audits the dialogue splits and fits Byte-BPE on train only.
5. Trains the from-scratch ORIGIN PyTorch Transformer with a validation-loss gate.
6. Runs generated code from the resulting checkpoint against validation tasks
   inside the Docker evaluator.
7. Saves source/split/checkpoint hashes, training metrics, benchmark metrics,
   and limitations in one JSON report.

The trainer computes teacher-forced test loss once after training, but the
programming benchmark used for iterative model selection is validation-only.
The test task split must remain reserved for the final frozen-model evaluation.

The initial eight tasks in `data/architect_tasks/source.jsonl` are still draft.
The command will intentionally refuse to train until those tasks are reviewed
and their provenance is confirmed. The initial dataset is also far too small
to establish general programming ability; expand it substantially before
interpreting benchmark results as meaningful.


To continue a previous run, provide `--resume-from` with a compatible
ORIGIN PyTorch SFT checkpoint. The pipeline deterministically recreates the
train-only tokenizer and refuses to resume if the vocabulary, model dimensions,
or architecture differ:

```powershell
python -m examples.train_origin_architect \
  --tasks data/architect_tasks/source.jsonl \
  --work-dir data/architect_training \
  --checkpoint checkpoints/origin-architect-next.pt \
  --resume-from checkpoints/origin-architect.pt \
  --device auto \
  --epochs 2
```

Keep the source task file, split seed, tokenizer vocabulary size, context size,
model dimensions, and architecture unchanged when resuming. The full
configuration and source/checkpoint fingerprints are written to the pipeline
report.


## Multi-file Python workspace evaluation

Origin Architect now has a separate evaluator for small repository-style Python projects. A task carries its prompt and unittest source, while the candidate solution is a mapping from relative Python paths to source text. The workspace validator rejects absolute paths, traversal, reserved test paths, non-Python files, excessive file counts, and workspaces larger than 48 KB.

Example solution JSON:

```json
{
  "build-report": {
    "reporting/__init__.py": "",
    "reporting/formatters.py": "def title(name):\\n    return name.title()\\n",
    "reporting/service.py": "from reporting.formatters import title\\ndef build(name):\\n    return {'title': title(name)}\\n"
  }
}
```

Run the multi-file evaluator:

```bash
python -m examples.evaluate_origin_multi_file \
  --tasks data/architect_tasks/multi_file_tasks.jsonl \
  --solutions candidate_workspaces.json \
  --output reports/architect-multi-file.json
```

The evaluator creates an ephemeral workspace inside the existing Docker resource-limited runner and makes its root importable, so tests can import across package files. The current design is intended for controlled benchmark candidates: candidate code and tests share the same runtime and the tests are not tamper-proof hidden tests. Do not interpret this as a hostile-code VM or proof of general software-engineering ability. The original single-file benchmark remains unchanged and backwards compatible.

## Multilingual Architect projects

Architect task records may declare `language` as `python`, `java`, `csharp`, or `cpp`.
The task prompt and SFT export include the requested language, category, difficulty,
starter code, and task requirements.

The isolated project evaluator is available through:

```python
from src.origin.polyglot_runner import evaluate_polyglot_project_sandboxed

result = evaluate_polyglot_project_sandboxed(
    "java",
    {
        "Calculator.java": "public class Calculator { public static int add(int a, int b) { return a + b; } }",
        "__origin_tests__/OriginTests.java": (
            "public class OriginTests { public static void main(String[] args) { "
            "if (Calculator.add(2, 3) != 5) throw new AssertionError(); } }"
        ),
    },
)
```

Test harness conventions:
- Python: `__origin_tests__/test_project.py` using `unittest`.
- Java: `__origin_tests__/OriginTests.java` with `public class OriginTests` and `main`.
- C#: `__origin_tests__/OriginTests.cs` with `OriginTests.Main`.
- C++: `__origin_tests__/origin_tests.cpp` with a test `main`.

The evaluator uses language-specific Docker compiler images, no network, a read-only
container root, bounded CPU/memory/processes, and a time limit. Docker images must be
available or pullable by the Docker daemon. CI unit tests mock Docker and do not prove
that all images successfully build/run on every host. Candidate and test code share the
container, so this is defense in depth, not a formal hidden-test or hostile multi-tenant
security boundary.

The training corpus may contain reviewed Java/C#/C++ reference solutions; their
compiler-backed correctness should be verified with the matching language evaluator
before approval. The existing legacy single-file evaluator remains Python-specific.

Multi-file generation contract: when a task category is `multi_file`, Architect is
instructed to return a JSON object mapping relative source paths to source contents.
The evaluator adds the protected test harness automatically. Single-file answers are
wrapped into the same project layout. The model-generated project paths are validated
before Docker execution.

To evaluate a JSONL task set and a JSON file mapping task IDs to project files:

```powershell
python -m examples.evaluate_origin_polyglot `
  --tasks data/architect_tasks/polyglot-validation.jsonl `
  --solutions reports/architect-project-solutions.json `
  --output reports/architect-polyglot-benchmark.json
```

Canonical language IDs are `python`, `java`, `csharp`, and `cpp`; `C#` and `C++`
labels are normalized to `csharp` and `cpp`.
### Initial multilingual task set

`data/architect_tasks/polyglot_source.jsonl` contains 12 original starter tasks:
three each for Python, Java, C#, and C++, including one multi-file project per language.
All 12 records are intentionally marked `draft`. They can be split and audited, but
the SFT export and Architect training pipeline refuse to proceed until a human reviewer
checks the task contract, reference implementation, tests, provenance, and language
compiler result, then explicitly approves the record. Do not bulk-change draft statuses.

Prepare and audit the initial set:

```powershell
python -m examples.prepare_origin_code_tasks prepare `
  --input data/architect_tasks/polyglot_source.jsonl `
  --output-dir data/architect_training/polyglot-splits

python -m examples.prepare_origin_code_tasks audit `
  --split-dir data/architect_training/polyglot-splits
```

Training remains blocked until all source tasks have passed the required human review.
### Bounded compiler-feedback repair

`src/origin/architect_repair.py` provides `repair_architect_project()` for interactive
multi-language coding workflows. It evaluates a project, sends safe compiler diagnostics
and current source files back to a generator, then validates and re-runs the repaired
project. Retries are bounded (maximum three), and sandbox-unavailable/resource-limit
states stop immediately.

The model is never given the evaluator-owned test harness or test source. This repair
loop is intended for interactive development, not held-out benchmark optimization;
keep final test data separate and do not repeatedly tune against it.
### Real compiler smoke workflow

`.github/workflows/polyglot-docker.yml` runs one real project through each Docker
language image (Python, Java, C#, and C++) on relevant pushes and can also be started
manually with `workflow_dispatch`. Unlike unit tests that mock Docker, this workflow
pulls/runs the language images, compiles the project, executes its test harness, and
fails unless the compiler-backed result passes. It is a smoke test, not a full language
conformance suite or proof of production-grade coding ability.
Local Docker setup before running the compiler-backed evaluator:

```powershell
python -m examples.build_origin_polyglot_images --languages python java csharp cpp
```

The builder creates local tags used by `LANGUAGE_IMAGES`. Each image includes the
Python JSON/file runner plus the requested compiler; the official Java/.NET/GCC images
alone do not include that Python runner. The evaluator does not silently fall back to
unverified host execution when an image is missing.

### Project dependency and change-impact analysis

`src/origin/architect_project_analysis.py` adds a deterministic, bounded source-text
analysis for Python, Java, C#, and C++ projects. It reports file-level dependencies,
reverse dependents, unresolved external references, simple dependency cycles, and
regression-test targets after files are added, modified, or removed. The interactive
Architect reviewer receives this graph as supporting context; final accepted responses
also return a `project_analysis` object. The repair loop includes the same project
architecture context when asking for a correction.

This is deliberately a heuristic rather than a compiler replacement: dynamic imports,
reflection, generated code, macros, aliases, and some language-specific resolution rules
may be missed. External references are not automatically treated as missing packages.
Always use the actual language compiler and trusted tests to verify a project. A change
impact list is a suggested regression-test scope, not proof that every affected behavior
has been covered.

### Function- and class-level impact analysis

Architect now exposes `analyze_architect_symbols` and
`analyze_architect_symbol_impact`. Python source is parsed with the standard-library
AST to inventory functions, async functions, classes and methods, fingerprint their
source bodies, and connect explicit imported-symbol references across project files.
When a definition changes, the impact report identifies import-linked source symbols
and files that should receive regression attention. The reviewer and repair prompt
receive the symbol map, and the final reasoning response includes `symbol_analysis`.

This semantic symbol pass is currently Python-only. Java, C#, and C++ return
`not_supported` instead of pretending a lexical guess is a reliable call graph.
Python wildcard imports and unresolved imports are reported as limitations. This is
still static analysis: dynamic imports, reflection, monkey-patching, runtime dispatch,
and indirect calls may be missed. It does not select or execute individual tests;
the trusted host test harness remains the verification authority.

### Conservative regression-test prioritization

`select_architect_regression_tests` currently parses Python test source with AST and
prioritizes likely relevant `test_*` functions by matching changed or affected symbol
names and changed file stems. The change-impact API can include this ranking when a
trusted test source is explicitly supplied. Java, C#, and C++ return
`not_supported` for test prioritization at this stage.

This is only an ordering aid, not a safe test-pruning mechanism. Dynamic imports,
reflection, generated tests, test discovery hooks, dependency injection, indirect calls,
and runtime behavior can hide dependencies. Every result sets
`must_run_full_suite=true`; the complete trusted test suite must still run before
accepting a change. A parse error or no reliable match also falls back to the full suite.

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
6. The original subprocess runner has a timeout but is not a security sandbox. The Docker runner adds network isolation, a read-only root filesystem, resource limits, and dropped capabilities, but Docker and the host kernel remain trusted. Do not run hostile multi-tenant code on a shared host.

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
- Multi-file Python workspace benchmark: implemented with path validation, ephemeral workspace materialization, cross-module imports, and Docker-backed execution; candidate code and tests still share one runtime.
- Swift and JavaScript execution evaluators: not yet implemented.
- Docker resource-limited runner for generated Python: implemented as defense in depth; it is not a formal VM or tamper-proof hidden-test boundary.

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


## Reproducible held-out benchmark runs

The sandboxed benchmark runner records the exact task manifest hash, solution
hashes, optional checkpoint SHA-256, split label, task-level results, and
category/difficulty/task-type breakdowns. It refuses to compare reports made
from different task manifests or different split labels.

First create a JSON object that maps each task ID to the candidate's Python
source. The source may come from an ORIGIN checkpoint or another explicitly
identified candidate; this CLI does not itself claim to generate code from a
checkpoint.

Run against validation tasks during development:

```bash
python -m examples.benchmark_origin_architect \
  --tasks data/architect_tasks/splits/validation.jsonl \
  --solutions candidate_solutions.json \
  --split validation \
  --checkpoint checkpoints/origin-architect.pt \
  --output reports/architect-validation.json
```

The benchmark can also generate candidate code directly from an ORIGIN PyTorch
checkpoint. This is the preferred end-to-end path once an Architect checkpoint
has actually been trained:

```bash
python -m examples.benchmark_origin_architect \
  --tasks data/architect_tasks/splits/validation.jsonl \
  --split validation \
  --checkpoint checkpoints/origin-architect.pt \
  --device cpu \
  --max-new-tokens 256 \
  --generated-solutions-output reports/architect-generated.json \
  --output reports/architect-validation.json
```

This direct mode uses deterministic greedy generation and stores the generated
source mapping separately. It currently supports the ORIGIN PyTorch checkpoint
format. If the checkpoint is untrained or undertrained, the generated code may
be unusable; a benchmark report is still a measurement, not proof of capability.

After the candidate is frozen, evaluate the held-out test tasks once:

```bash
python -m examples.benchmark_origin_architect \
  --tasks data/architect_tasks/splits/test.jsonl \
  --solutions frozen_candidate_solutions.json \
  --split test \
  --checkpoint checkpoints/origin-architect.pt \
  --output reports/architect-test.json
```

Compare two runs only when they use the exact same task manifest and split:

```bash
python -m examples.compare_origin_architect_benchmarks \
  --baseline reports/architect-before.json \
  --candidate reports/architect-after.json \
  --output reports/architect-comparison.json
```

A comparison reports task-level improvements and regressions, not just the
aggregate pass-rate delta. An improved aggregate score can still hide
regressions on individual tasks. A zero net change may also conceal one
improvement and one regression.

The runner uses Docker isolation and returns an incomplete result if Docker is
unavailable or any solution is missing. The optional checkpoint hash is an
identity marker only: the CLI does not prove that the solution JSON was
generated by that checkpoint. A large, independently authored and reviewed
benchmark still needs to be prepared before treating any score as meaningful.


## Validation-gated checkpoint promotion

After comparing baseline and candidate runs on the same validation manifest,
the promotion command can copy the candidate checkpoint into the selected
production path only if:
- the candidate's validation pass rate is strictly higher;
- no previously passing task regresses;
- both report checkpoint hashes match the actual checkpoint files;
- both reports use the same validation task manifest.

The final test split is rejected by this command and cannot be used for
checkpoint selection.

```bash
python -m examples.promote_origin_architect_checkpoint \
  --baseline-checkpoint checkpoints/architect-baseline.pt \
  --candidate-checkpoint checkpoints/architect-candidate.pt \
  --baseline-report reports/architect-before.json \
  --candidate-report reports/architect-after.json \
  --destination checkpoints/architect-approved.pt \
  --report reports/architect-promotion.json
```

This is a conservative validation-set gate, not a guarantee of general
correctness. The promoted checkpoint still requires a final, one-time held-out
test evaluation.


## End-to-end Origin Architect training

A complete orchestration command now connects the reviewed task dataset to
PyTorch SFT and a generated-code validation benchmark. It refuses to train
unless every source task has explicit source/license/authoring metadata and
`review_status: "reviewed"`. It does not silently approve draft proposals.

Review source tasks with the proposal review workflow first. Then run:

```powershell
python -m examples.train_origin_architect \
  --tasks data/architect_tasks/source.jsonl \
  --work-dir data/architect_training \
  --checkpoint checkpoints/origin-architect.pt \
  --report reports/architect-training-pipeline.json \
  --device auto \
  --epochs 3 \
  --batch-size 16 \
  --context-size 256
```

The pipeline:
1. Creates deterministic task-level train/validation/test splits.
2. Blocks on incomplete provenance or unreviewed tasks.
3. Exports the approved tasks to assistant-only SFT dialogues.
4. Audits the dialogue splits and fits Byte-BPE on train only.
5. Trains the from-scratch ORIGIN PyTorch Transformer with a validation-loss gate.
6. Runs generated code from the resulting checkpoint against validation tasks
   inside the Docker evaluator.
7. Saves source/split/checkpoint hashes, training metrics, benchmark metrics,
   and limitations in one JSON report.

The trainer computes teacher-forced test loss once after training, but the
programming benchmark used for iterative model selection is validation-only.
The test task split must remain reserved for the final frozen-model evaluation.

The initial eight tasks in `data/architect_tasks/source.jsonl` are still draft.
The command will intentionally refuse to train until those tasks are reviewed
and their provenance is confirmed. The initial dataset is also far too small
to establish general programming ability; expand it substantially before
interpreting benchmark results as meaningful.


To continue a previous run, provide `--resume-from` with a compatible
ORIGIN PyTorch SFT checkpoint. The pipeline deterministically recreates the
train-only tokenizer and refuses to resume if the vocabulary, model dimensions,
or architecture differ:

```powershell
python -m examples.train_origin_architect \
  --tasks data/architect_tasks/source.jsonl \
  --work-dir data/architect_training \
  --checkpoint checkpoints/origin-architect-next.pt \
  --resume-from checkpoints/origin-architect.pt \
  --device auto \
  --epochs 2
```

Keep the source task file, split seed, tokenizer vocabulary size, context size,
model dimensions, and architecture unchanged when resuming. The full
configuration and source/checkpoint fingerprints are written to the pipeline
report.


## Multi-file Python workspace evaluation

Origin Architect now has a separate evaluator for small repository-style Python projects. A task carries its prompt and unittest source, while the candidate solution is a mapping from relative Python paths to source text. The workspace validator rejects absolute paths, traversal, reserved test paths, non-Python files, excessive file counts, and workspaces larger than 48 KB.

Example solution JSON:

```json
{
  "build-report": {
    "reporting/__init__.py": "",
    "reporting/formatters.py": "def title(name):\\n    return name.title()\\n",
    "reporting/service.py": "from reporting.formatters import title\\ndef build(name):\\n    return {'title': title(name)}\\n"
  }
}
```

Run the multi-file evaluator:

```bash
python -m examples.evaluate_origin_multi_file \
  --tasks data/architect_tasks/multi_file_tasks.jsonl \
  --solutions candidate_workspaces.json \
  --output reports/architect-multi-file.json
```

The evaluator creates an ephemeral workspace inside the existing Docker resource-limited runner and makes its root importable, so tests can import across package files. The current design is intended for controlled benchmark candidates: candidate code and tests share the same runtime and the tests are not tamper-proof hidden tests. Do not interpret this as a hostile-code VM or proof of general software-engineering ability. The original single-file benchmark remains unchanged and backwards compatible.

## Multilingual Architect projects

Architect task records may declare `language` as `python`, `java`, `csharp`, or `cpp`.
The task prompt and SFT export include the requested language, category, difficulty,
starter code, and task requirements.

The isolated project evaluator is available through:

```python
from src.origin.polyglot_runner import evaluate_polyglot_project_sandboxed

result = evaluate_polyglot_project_sandboxed(
    "java",
    {
        "Calculator.java": "public class Calculator { public static int add(int a, int b) { return a + b; } }",
        "__origin_tests__/OriginTests.java": (
            "public class OriginTests { public static void main(String[] args) { "
            "if (Calculator.add(2, 3) != 5) throw new AssertionError(); } }"
        ),
    },
)
```

Test harness conventions:
- Python: `__origin_tests__/test_project.py` using `unittest`.
- Java: `__origin_tests__/OriginTests.java` with `public class OriginTests` and `main`.
- C#: `__origin_tests__/OriginTests.cs` with `OriginTests.Main`.
- C++: `__origin_tests__/origin_tests.cpp` with a test `main`.

The evaluator uses language-specific Docker compiler images, no network, a read-only
container root, bounded CPU/memory/processes, and a time limit. Docker images must be
available or pullable by the Docker daemon. CI unit tests mock Docker and do not prove
that all images successfully build/run on every host. Candidate and test code share the
container, so this is defense in depth, not a formal hidden-test or hostile multi-tenant
security boundary.

The training corpus may contain reviewed Java/C#/C++ reference solutions; their
compiler-backed correctness should be verified with the matching language evaluator
before approval. The existing legacy single-file evaluator remains Python-specific.

Multi-file generation contract: when a task category is `multi_file`, Architect is
instructed to return a JSON object mapping relative source paths to source contents.
The evaluator adds the protected test harness automatically. Single-file answers are
wrapped into the same project layout. The model-generated project paths are validated
before Docker execution.

To evaluate a JSONL task set and a JSON file mapping task IDs to project files:

```powershell
python -m examples.evaluate_origin_polyglot `
  --tasks data/architect_tasks/polyglot-validation.jsonl `
  --solutions reports/architect-project-solutions.json `
  --output reports/architect-polyglot-benchmark.json
```

Canonical language IDs are `python`, `java`, `csharp`, and `cpp`; `C#` and `C++`
labels are normalized to `csharp` and `cpp`.
### Initial multilingual task set

`data/architect_tasks/polyglot_source.jsonl` contains 12 original starter tasks:
three each for Python, Java, C#, and C++, including one multi-file project per language.
All 12 records are intentionally marked `draft`. They can be split and audited, but
the SFT export and Architect training pipeline refuse to proceed until a human reviewer
checks the task contract, reference implementation, tests, provenance, and language
compiler result, then explicitly approves the record. Do not bulk-change draft statuses.

Prepare and audit the initial set:

```powershell
python -m examples.prepare_origin_code_tasks prepare `
  --input data/architect_tasks/polyglot_source.jsonl `
  --output-dir data/architect_training/polyglot-splits

python -m examples.prepare_origin_code_tasks audit `
  --split-dir data/architect_training/polyglot-splits
```

Training remains blocked until all source tasks have passed the required human review.
### Bounded compiler-feedback repair

`src/origin/architect_repair.py` provides `repair_architect_project()` for interactive
multi-language coding workflows. It evaluates a project, sends safe compiler diagnostics
and current source files back to a generator, then validates and re-runs the repaired
project. Retries are bounded (maximum three), and sandbox-unavailable/resource-limit
states stop immediately.

The model is never given the evaluator-owned test harness or test source. This repair
loop is intended for interactive development, not held-out benchmark optimization;
keep final test data separate and do not repeatedly tune against it.
### Real compiler smoke workflow

`.github/workflows/polyglot-docker.yml` runs one real project through each Docker
language image (Python, Java, C#, and C++) on relevant pushes and can also be started
manually with `workflow_dispatch`. Unlike unit tests that mock Docker, this workflow
pulls/runs the language images, compiles the project, executes its test harness, and
fails unless the compiler-backed result passes. It is a smoke test, not a full language
conformance suite or proof of production-grade coding ability.
Local Docker setup before running the compiler-backed evaluator:

```powershell
python -m examples.build_origin_polyglot_images --languages python java csharp cpp
```

The builder creates local tags used by `LANGUAGE_IMAGES`. Each image includes the
Python JSON/file runner plus the requested compiler; the official Java/.NET/GCC images
alone do not include that Python runner. The evaluator does not silently fall back to
unverified host execution when an image is missing.

### Project dependency and change-impact analysis

`src/origin/architect_project_analysis.py` adds a deterministic, bounded source-text
analysis for Python, Java, C#, and C++ projects. It reports file-level dependencies,
reverse dependents, unresolved external references, simple dependency cycles, and
regression-test targets after files are added, modified, or removed. The interactive
Architect reviewer receives this graph as supporting context; final accepted responses
also return a `project_analysis` object. The repair loop includes the same project
architecture context when asking for a correction.

This is deliberately a heuristic rather than a compiler replacement: dynamic imports,
reflection, generated code, macros, aliases, and some language-specific resolution rules
may be missed. External references are not automatically treated as missing packages.
Always use the actual language compiler and trusted tests to verify a project. A change
impact list is a suggested regression-test scope, not proof that every affected behavior
has been covered.

### Function- and class-level impact analysis

Architect now exposes `analyze_architect_symbols` and
`analyze_architect_symbol_impact`. Python source is parsed with the standard-library
AST to inventory functions, async functions, classes and methods, fingerprint their
source bodies, and connect explicit imported-symbol references across project files.
When a definition changes, the impact report identifies import-linked source symbols
and files that should receive regression attention. The reviewer and repair prompt
receive the symbol map, and the final reasoning response includes `symbol_analysis`.

This semantic symbol pass is currently Python-only. Java, C#, and C++ return
`not_supported` instead of pretending a lexical guess is a reliable call graph.
Python wildcard imports and unresolved imports are reported as limitations. This is
still static analysis: dynamic imports, reflection, monkey-patching, runtime dispatch,
and indirect calls may be missed. It does not select or execute individual tests;
the trusted host test harness remains the verification authority.

### Conservative regression-test selection

`select_architect_regression_tests` accepts a project snapshot, candidate test
sources, and the change-impact report. It traces static file dependencies from each
test to changed or affected project files and returns selected candidates, unmatched
tests requiring manual review, and the reasons for each selection. It supports the
same four project languages as the file-level dependency analyzer.

This is a prioritization aid, not a safe test-pruning mechanism. Dynamic imports,
reflection, generated tests, test discovery hooks, dependency injection and runtime
behavior can hide dependencies. The result always sets `full_suite_required=true`
and `safe_to_skip_unselected_tests=false`; the complete trusted test suite must still
run before accepting a change.

## ORIGIN 推論レベル3

依存関係付きマルチステップ推論の実行層を src/origin/reasoning_workflow.py に追加しました。工程計画をDAGとして検査し、安定したトポロジカル順序で実行します。直接依存する工程の結果は、信頼されたverifierに合格した場合だけ後続工程へ渡します。独立枝の続行、失敗依存枝のブロック、上限付き出力、機械可読な実行証跡を備えています。詳細は docs/ORIGIN_REASONING_LEVEL_3.md を参照してください。

この機能は既存のReasoningEngineを補完する制御レイヤーです。実際の推論品質は注入するモデル・executor・独立verifierに依存します。
