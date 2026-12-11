# Architect programming task corpus

The `polyglot_source.jsonl` file is the shared cross-language seed corpus for the Architect specialist.

## Current coverage

- 32 executable tasks: 8 each for Python, Java, C#, and C++.
- Each language has the same five newly added semantic tasks:
  - clamp with invalid-bound handling
  - ASCII case-insensitive palindrome recognition
  - sorted unique merge
  - first unique character
  - balanced brackets
- Each language also retains the existing addition, average-debugging, and multi-file project tasks.
- Each task includes a language-specific test harness and a reference solution used only for CI corpus validation.

## Quality gates

All newly authored records are marked `draft_requires_human_review`. The reference implementations are not proof of model capability and must not be treated as approved SFT targets until reviewed.

The unit suite checks task IDs, language balance, project paths, reserved harness handling, and required task coverage. The dedicated Docker workflow builds the pinned compiler image for each language, then compiles and executes all eight reference projects in that language. This verifies the task fixtures and harnesses, not Architect's generated code.

## Intended use

Use these tasks to evaluate Architect checkpoints on identical requirements across languages. Keep training, validation, and final test data separated. Do not tune on the final test split. A passing reference solution validates the benchmark fixture only; model ability must be measured by generating solutions from the checkpoint and running the same trusted harness.
