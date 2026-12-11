"""Human-controlled registry for ORIGIN reasoning checkpoints.

Candidates are never activated by registration. Activation requires an explicit
reviewer identity and evidence; rollback is explicit and hash-verified.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping


_FORMAT = "origin-reasoning-model-registry"
_VERSION = 1


def _sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read(path: str | Path) -> dict[str, Any]:
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(f"model registry not found: {source}")
    try:
        data = json.loads(source.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise ValueError("model registry contains invalid JSON") from error
    if (not isinstance(data, dict) or data.get("format") != _FORMAT
            or data.get("version") != _VERSION
            or not isinstance(data.get("checkpoints"), dict)
            or not isinstance(data.get("events"), list)):
        raise ValueError("invalid ORIGIN reasoning model registry")
    active = data.get("active_checkpoint_id")
    if active is not None and active not in data["checkpoints"]:
        raise ValueError("registry active checkpoint does not exist")
    return data


def _write(path: str | Path, data: dict[str, Any]) -> Path:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    temporary.write_text(
        json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(destination)
    return destination


def _record_event(data: dict[str, Any], action: str, checkpoint_id: str,
                  **details: Any) -> None:
    data["events"].append({
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "action": action,
        "checkpoint_id": checkpoint_id,
        **details,
    })


def initialize_reasoning_model_registry(
    registry_path: str | Path,
    baseline_checkpoint: str | Path,
    *,
    checkpoint_id: str = "baseline",
) -> dict[str, Any]:
    """Create a registry with one hash-verified active baseline checkpoint."""
    destination = Path(registry_path)
    if destination.exists():
        raise FileExistsError(f"refusing to overwrite model registry: {destination}")
    model_path = Path(baseline_checkpoint)
    if not model_path.is_file():
        raise FileNotFoundError(f"baseline checkpoint not found: {model_path}")
    if not isinstance(checkpoint_id, str) or not checkpoint_id.strip():
        raise ValueError("checkpoint_id must be non-empty text")
    digest = _sha256(model_path)
    data = {
        "format": _FORMAT,
        "version": _VERSION,
        "active_checkpoint_id": checkpoint_id,
        "previous_checkpoint_id": None,
        "checkpoints": {
            checkpoint_id: {
                "checkpoint_id": checkpoint_id,
                "path": str(model_path.resolve()),
                "sha256": digest,
                "status": "active",
                "registered_at_utc": datetime.now(timezone.utc).isoformat(),
                "source": "baseline",
                "review": None,
                "metrics": None,
            }
        },
        "events": [],
    }
    _record_event(data, "baseline_initialized", checkpoint_id, sha256=digest)
    _write(destination, data)
    return data


def register_eligible_reasoning_candidate(
    registry_path: str | Path,
    checkpoint_id: str,
    checkpoint_path: str | Path,
    training_report: Mapping[str, Any],
) -> dict[str, Any]:
    """Register a candidate only when the training cycle marks it eligible.

    This operation does not change the active checkpoint.
    """
    if not isinstance(checkpoint_id, str) or not checkpoint_id.strip():
        raise ValueError("checkpoint_id must be non-empty text")
    if not isinstance(training_report, Mapping):
        raise TypeError("training_report must be a mapping")
    if (training_report.get("format") != "origin-reviewed-reasoning-training-cycle"
            or training_report.get("status") != "eligible_pending_human_review"
            or training_report.get("weights_activated") is not False):
        raise ValueError("candidate report is not eligible for human review")
    model_path = Path(checkpoint_path)
    if not model_path.is_file():
        raise FileNotFoundError(f"candidate checkpoint not found: {model_path}")
    digest = _sha256(model_path)
    if training_report.get("candidate_checkpoint_sha256") != digest:
        raise ValueError("candidate checkpoint hash does not match training report")

    data = _read(registry_path)
    if checkpoint_id in data["checkpoints"]:
        raise FileExistsError(f"checkpoint_id already registered: {checkpoint_id}")
    active_id = data.get("active_checkpoint_id")
    if active_id is None:
        raise ValueError("registry must have an active baseline before candidate registration")
    if digest == data["checkpoints"][active_id]["sha256"]:
        raise ValueError("candidate checkpoint is identical to the active checkpoint")

    data["checkpoints"][checkpoint_id] = {
        "checkpoint_id": checkpoint_id,
        "path": str(model_path.resolve()),
        "sha256": digest,
        "status": "eligible_pending_human_review",
        "registered_at_utc": datetime.now(timezone.utc).isoformat(),
        "source": "reviewed_reasoning_training_cycle",
        "review": None,
        "metrics": {
            "validation_comparison": training_report.get("validation_comparison"),
            "promotion_gate": training_report.get("promotion_gate"),
            "test_evaluation": training_report.get("test_evaluation"),
        },
    }
    _record_event(data, "candidate_registered", checkpoint_id, sha256=digest,
                  active_checkpoint_unchanged=True)
    _write(registry_path, data)
    return data


def activate_reasoning_checkpoint(
    registry_path: str | Path,
    checkpoint_id: str,
    *,
    reviewed_by: str,
    review_evidence: str,
) -> dict[str, Any]:
    """Activate a candidate after an explicit human review decision."""
    if not isinstance(reviewed_by, str) or not reviewed_by.strip():
        raise ValueError("reviewed_by must be non-empty text")
    if not isinstance(review_evidence, str) or len(review_evidence.strip()) < 20:
        raise ValueError("review_evidence must contain at least 20 characters")
    data = _read(registry_path)
    if checkpoint_id not in data["checkpoints"]:
        raise KeyError(f"unknown checkpoint_id: {checkpoint_id}")
    candidate = data["checkpoints"][checkpoint_id]
    if candidate["status"] != "eligible_pending_human_review":
        raise ValueError("only eligible pending candidates can be activated")
    model_path = Path(candidate["path"])
    if not model_path.is_file() or _sha256(model_path) != candidate["sha256"]:
        raise ValueError("candidate checkpoint is missing or its hash has changed")

    previous_id = data.get("active_checkpoint_id")
    if previous_id is not None:
        previous = data["checkpoints"][previous_id]
        if not Path(previous["path"]).is_file() or _sha256(previous["path"]) != previous["sha256"]:
            raise ValueError("current active checkpoint is missing or has changed")
        previous["status"] = "rollback_available"
    candidate["status"] = "active"
    candidate["review"] = {
        "reviewed_by": reviewed_by.strip(),
        "review_evidence": review_evidence.strip(),
        "reviewed_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    data["previous_checkpoint_id"] = previous_id
    data["active_checkpoint_id"] = checkpoint_id
    _record_event(data, "human_approved_activation", checkpoint_id,
                  previous_checkpoint_id=previous_id, reviewed_by=reviewed_by.strip())
    _write(registry_path, data)
    return data


def rollback_reasoning_checkpoint(
    registry_path: str | Path,
    *,
    reviewed_by: str,
    reason: str,
) -> dict[str, Any]:
    """Restore the last known-good checkpoint after verifying its file hash."""
    if not isinstance(reviewed_by, str) or not reviewed_by.strip():
        raise ValueError("reviewed_by must be non-empty text")
    if not isinstance(reason, str) or len(reason.strip()) < 10:
        raise ValueError("rollback reason must contain at least 10 characters")
    data = _read(registry_path)
    current_id = data.get("active_checkpoint_id")
    previous_id = data.get("previous_checkpoint_id")
    if current_id is None or previous_id is None:
        raise ValueError("no previous checkpoint is available for rollback")
    target = data["checkpoints"][previous_id]
    target_path = Path(target["path"])
    if not target_path.is_file() or _sha256(target_path) != target["sha256"]:
        raise ValueError("rollback checkpoint is missing or its hash has changed")
    data["checkpoints"][current_id]["status"] = "rollback_available"
    target["status"] = "active"
    data["active_checkpoint_id"] = previous_id
    data["previous_checkpoint_id"] = current_id
    _record_event(data, "human_requested_rollback", previous_id,
                  from_checkpoint_id=current_id, reviewed_by=reviewed_by.strip(),
                  reason=reason.strip())
    _write(registry_path, data)
    return data


def load_reasoning_model_registry(registry_path: str | Path) -> dict[str, Any]:
    """Load registry metadata without loading model weights."""
    return _read(registry_path)


def verify_reasoning_model_registry(registry_path: str | Path) -> dict[str, Any]:
    """Audit registry pointers and every checkpoint file without loading weights."""
    data = _read(registry_path)
    issues: list[dict[str, str]] = []
    active_id = data.get("active_checkpoint_id")
    active_entries = [
        key for key, item in data["checkpoints"].items()
        if item.get("status") == "active"
    ]
    if active_entries != ([active_id] if active_id is not None else []):
        issues.append({
            "checkpoint_id": str(active_id or ""),
            "issue": "active_pointer_status_mismatch",
        })
    allowed_statuses = {
        "active", "rollback_available", "eligible_pending_human_review",
    }
    for checkpoint_id, item in data["checkpoints"].items():
        if not isinstance(item, dict):
            issues.append({"checkpoint_id": checkpoint_id, "issue": "invalid_record"})
            continue
        if item.get("status") not in allowed_statuses:
            issues.append({"checkpoint_id": checkpoint_id, "issue": "invalid_status"})
            continue
        checkpoint_path = Path(str(item.get("path", "")))
        if not checkpoint_path.is_file():
            issues.append({"checkpoint_id": checkpoint_id, "issue": "file_missing"})
            continue
        try:
            actual_hash = _sha256(checkpoint_path)
        except OSError:
            issues.append({"checkpoint_id": checkpoint_id, "issue": "file_unreadable"})
            continue
        if actual_hash != item.get("sha256"):
            issues.append({"checkpoint_id": checkpoint_id, "issue": "sha256_mismatch"})
    previous_id = data.get("previous_checkpoint_id")
    if previous_id is not None:
        if previous_id not in data["checkpoints"]:
            issues.append({"checkpoint_id": str(previous_id), "issue": "previous_pointer_missing"})
        elif data["checkpoints"][previous_id].get("status") != "rollback_available":
            issues.append({"checkpoint_id": str(previous_id), "issue": "previous_pointer_status_mismatch"})
    return {
        "format": "origin-reasoning-model-registry-audit",
        "version": 1,
        "valid": not issues,
        "active_checkpoint_id": active_id,
        "previous_checkpoint_id": previous_id,
        "checkpoint_count": len(data["checkpoints"]),
        "issue_count": len(issues),
        "issues": issues,
    }


def _build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m src.origin.reasoning_model_registry",
        description="Safely inspect and manage ORIGIN reasoning checkpoints.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    initialize = subparsers.add_parser("init", help="register a baseline checkpoint")
    initialize.add_argument("--registry", required=True)
    initialize.add_argument("--checkpoint", required=True)
    initialize.add_argument("--checkpoint-id", default="baseline")

    show = subparsers.add_parser("show", help="show checkpoint registry metadata")
    show.add_argument("--registry", required=True)

    verify = subparsers.add_parser("verify", help="verify checkpoint hashes and registry pointers")
    verify.add_argument("--registry", required=True)

    register = subparsers.add_parser("register-candidate", help="register an eligible training report")
    register.add_argument("--registry", required=True)
    register.add_argument("--checkpoint-id", required=True)
    register.add_argument("--checkpoint", required=True)
    register.add_argument("--report", required=True)

    activate = subparsers.add_parser("activate", help="activate a human-reviewed candidate")
    activate.add_argument("--registry", required=True)
    activate.add_argument("--checkpoint-id", required=True)
    activate.add_argument("--reviewed-by", required=True)
    activate.add_argument("--evidence", required=True)

    rollback = subparsers.add_parser("rollback", help="restore the previous checkpoint")
    rollback.add_argument("--registry", required=True)
    rollback.add_argument("--reviewed-by", required=True)
    rollback.add_argument("--reason", required=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    """Command-line entry point for Windows and other local development hosts."""
    parser = _build_argument_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "init":
            data = initialize_reasoning_model_registry(
                args.registry, args.checkpoint, checkpoint_id=args.checkpoint_id
            )
            result = {
                "status": "initialized",
                "active_checkpoint_id": data["active_checkpoint_id"],
                "registry": str(Path(args.registry)),
            }
        elif args.command == "show":
            data = load_reasoning_model_registry(args.registry)
            result = {
                "active_checkpoint_id": data["active_checkpoint_id"],
                "previous_checkpoint_id": data["previous_checkpoint_id"],
                "checkpoints": data["checkpoints"],
                "event_count": len(data["events"]),
            }
        elif args.command == "verify":
            result = verify_reasoning_model_registry(args.registry)
        elif args.command == "register-candidate":
            report_path = Path(args.report)
            report = json.loads(report_path.read_text(encoding="utf-8"))
            data = register_eligible_reasoning_candidate(
                args.registry, args.checkpoint_id, args.checkpoint, report
            )
            result = {
                "status": "eligible_pending_human_review",
                "active_checkpoint_id": data["active_checkpoint_id"],
                "registered_checkpoint_id": args.checkpoint_id,
            }
        elif args.command == "activate":
            data = activate_reasoning_checkpoint(
                args.registry, args.checkpoint_id,
                reviewed_by=args.reviewed_by, review_evidence=args.evidence,
            )
            result = {
                "status": "active",
                "active_checkpoint_id": data["active_checkpoint_id"],
                "previous_checkpoint_id": data["previous_checkpoint_id"],
            }
        else:
            data = rollback_reasoning_checkpoint(
                args.registry, reviewed_by=args.reviewed_by, reason=args.reason
            )
            result = {
                "status": "rolled_back",
                "active_checkpoint_id": data["active_checkpoint_id"],
                "previous_checkpoint_id": data["previous_checkpoint_id"],
            }
        print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
        return 0
    except (OSError, ValueError, TypeError, KeyError, json.JSONDecodeError) as error:
        print(f"ORIGIN model registry error: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
