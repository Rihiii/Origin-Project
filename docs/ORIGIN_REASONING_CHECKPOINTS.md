# ORIGIN Reasoning Checkpoint Registry

This registry records reasoning checkpoints, their SHA-256 hashes, evaluation
metadata, human approval, and rollback history. It does **not** train a model,
copy or rewrite checkpoint weights, or automatically change the checkpoint
loaded by the API or desktop application.

## Windows setup

Run these commands from the repository root in PowerShell:

```powershell
python -m src.origin.reasoning_model_registry init `
  --registry data/reasoning_model_registry.json `
  --checkpoint checkpoints/origin-baseline.pt `
  --checkpoint-id baseline

python -m src.origin.reasoning_model_registry show `
  --registry data/reasoning_model_registry.json

python -m src.origin.reasoning_model_registry verify `
  --registry data/reasoning_model_registry.json
```

The baseline file must already exist. Initialization records its absolute path
and SHA-256 digest. It does not modify the baseline file.

## Register an eligible training candidate

Only pass a report produced by
`run_reviewed_reasoning_training_cycle` with status
`eligible_pending_human_review` and `weights_activated: false`:

```powershell
python -m src.origin.reasoning_model_registry register-candidate `
  --registry data/reasoning_model_registry.json `
  --checkpoint-id reasoning-cycle-001 `
  --checkpoint checkpoints/candidates/candidate-001.pt `
  --report reports/reasoning-cycle-001.json
```

Registration verifies that the checkpoint hash matches the report. The active
checkpoint remains unchanged.

## Human approval and rollback

After independently reviewing the candidate and its evaluation evidence:

```powershell
python -m src.origin.reasoning_model_registry activate `
  --registry data/reasoning_model_registry.json `
  --checkpoint-id reasoning-cycle-001 `
  --reviewed-by "reviewer-id" `
  --evidence "Reviewed validation and held-out test results; no blocking regressions."
```

To restore the previous checkpoint:

```powershell
python -m src.origin.reasoning_model_registry rollback `
  --registry data/reasoning_model_registry.json `
  --reviewed-by "reviewer-id" `
  --reason "Observed a reproducible regression after candidate evaluation."
```

Both operations verify checkpoint hashes before changing registry pointers.
The registry is an approval and provenance record only: runtime model loading
must be explicitly integrated with the registry before activation affects
inference. Never delete or overwrite a checkpoint that is active or retained
for rollback.

## Audit

Run `verify` after copying checkpoint files, restoring backups, or changing
registry metadata. A valid audit confirms file hashes and active/rollback
pointers; it does not prove that a checkpoint is accurate, safe, or better.
