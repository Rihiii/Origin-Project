# Origin Oracle: conversation and reasoning specialist

Origin Oracle is the second planned ORIGIN specialist, after Origin Architect.
Its target strengths are natural multi-turn conversation, long-form writing,
deep analysis, synthesis, context retention, and calibrated uncertainty.

A profile in the model-family registry is a roadmap definition, not a trained
model. The current API must not advertise Oracle as an available checkpoint
until an independently trained checkpoint passes its own evaluation.

## Human evaluation rubric

Oracle responses are scored from 1 (poor) to 5 (excellent) across five
dimensions:

- **Coherence:** logical flow, consistency, clarity, and organization.
- **Analysis depth:** depth of reasoning, relevant distinctions, and completeness.
- **Faithfulness:** follows the prompt and supplied sources without inventing support.
- **Context retention:** preserves relevant details and constraints across turns.
- **Calibration:** communicates uncertainty appropriately and avoids unsupported certainty.

Evaluation categories are conversation, long-form writing, deep analysis,
source synthesis, multi-turn context, and uncertainty handling.

Each review must identify a case, candidate, reviewer, category, response,
all five integer scores, and meaningful reviewer notes. A reviewer can score
the same case for multiple candidates, which enables paired comparison on the
same prompt. Duplicate reviews by the same reviewer for the same case/candidate
are rejected.

## Build a report

Create a UTF-8 JSONL file containing one human review object per line:

```json
{
  "case_id": "oracle-analysis-001",
  "candidate_id": "origin-oracle-experiment-a",
  "category": "deep_analysis",
  "reviewer": "reviewer-1",
  "response": "Candidate response text...",
  "scores": {
    "coherence": 4,
    "analysis_depth": 5,
    "faithfulness": 4,
    "context_retention": 4,
    "calibration": 3
  },
  "notes": "Strong reasoning, but uncertainty around one claim needs clearer wording."
}
```

Generate an aggregate report:

```bash
python -m examples.evaluate_origin_oracle \
  --reviews data/oracle/reviews.jsonl \
  --output reports/oracle-evaluation.json
```

The report includes per-dimension means, candidate means, category breakdowns,
reviewer counts, and the number of cases scored for more than one candidate.
It does not automatically select a winner. Review the case-level source records
and investigate regressions rather than relying only on the aggregate average.

## Evaluation safeguards

This is a human-scored evaluation instrument, not an automated truth detector
or AI-as-judge. Reviewers should use the same rubric and calibration examples.
Use independently authored prompts and held-out cases; do not train on final
evaluation responses. Do not include private conversations, personal data, or
unlicensed source material without an appropriate basis and permission.

No Origin Oracle checkpoint is claimed to exist or be trained by adding this
rubric. Model training, API routing, and the Swift client integration remain
separate future milestones.


## Oracle training-data preparation

The repository includes `data/oracle/source.jsonl` as a small starter set.
Every included example is explicitly marked `draft`; it is not approved for
training. Review each conversation, its source/license and Japanese quality
before changing its review status through a deliberate human review process.

Prepare deterministic conversation-level splits:

```bash
python -m examples.prepare_origin_oracle prepare \
  --input data/oracle/source.jsonl \
  --output-dir data/oracle/splits \
  --seed 42
```

Audit the resulting train/validation/test partitions:

```bash
python -m examples.prepare_origin_oracle audit --split-dir data/oracle/splits
```

Export assistant-only SFT dialogues only after **every** record has complete
provenance and `review_status: "reviewed"`:

```bash
python -m examples.prepare_origin_oracle export-sft \
  --split-dir data/oracle/splits \
  --output-dir data/oracle/sft
```

The splitter groups exact duplicate conversations and uses a deterministic
content hash. The audit checks missing files, empty partitions, duplicate
content, cross-split leakage, provenance fields, and review status. It cannot
detect paraphrases or independently verify a reviewer's rights/quality
assertions. Do not mark records reviewed merely to bypass the gate.
