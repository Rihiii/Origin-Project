"""Resumable proof orchestration, strategy selection, and failure diagnosis."""
from __future__ import annotations

import json
import os
import tempfile
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from .truth_verification import TruthVerificationEngine, _canonical_digest, _seal

_FORMAT = "origin-proof-workflow-checkpoint"


def _diagnose(result: Mapping[str, Any]) -> dict[str, str]:
    status = result.get("status", "unknown")
    reason = str(result.get("reason", "unspecified"))[:160]
    if status in {"proved", "verified_in_model", "vacuously_proved"}:
        category = "success"
    elif status in {"disproved", "disproved_in_model"}:
        category = "counterexample_found"
    elif "limit" in reason or "bounded" in reason:
        category = "resource_limit"
    elif "parse" in reason or "invalid" in reason or "must_" in reason:
        category = "input_or_syntax"
    elif "no_" in reason or "saturated" in reason:
        category = "no_derivation_found"
    else:
        category = "incomplete_or_unsupported"
    return {"category": category, "reason": reason}


def verify_proof_workflow_checkpoint(checkpoint: Mapping[str, Any]) -> bool:
    try:
        if not isinstance(checkpoint, Mapping):
            return False
        payload = {key: value for key, value in checkpoint.items()
                   if key != "checkpoint_sha256"}
        if checkpoint.get("format") != _FORMAT or checkpoint.get("version") != 1:
            return False
        if checkpoint.get("checkpoint_sha256") != _canonical_digest(payload):
            return False
        claims = payload["claims"]
        results = payload["results"]
        cursor = payload["cursor"]
        if (not isinstance(claims, list) or len(claims) > 256
                or not isinstance(results, list) or not isinstance(cursor, int)
                or isinstance(cursor, bool) or cursor != len(results)
                or not 0 <= cursor <= len(claims)):
            return False
        if any(not isinstance(item, Mapping) for item in claims + results):
            return False
        for result in results:
            if not isinstance(result.get("diagnosis"), Mapping):
                return False
        return True
    except (KeyError, TypeError, ValueError):
        return False


class ProofWorkflow:
    """Run proof obligations in resumable batches with bounded strategy fallback."""

    def __init__(self, *, verifier: TruthVerificationEngine | None = None) -> None:
        self.verifier = verifier or TruthVerificationEngine()
        if not isinstance(self.verifier, TruthVerificationEngine):
            raise TypeError("verifier_must_be_TruthVerificationEngine")

    def _solve_one(self, claim: Mapping[str, Any]) -> dict[str, Any]:
        kind = claim.get("kind")
        strategies: list[str] = []
        if kind == "propositional_entailment":
            from .resolution_prover import ResolutionProver, verify_resolution_certificate
            strategies.append("propositional_resolution")
            result = ResolutionProver().prove(claim.get("premises"), claim.get("conclusion"))
            if result.get("status") == "proved" and not verify_resolution_certificate(result):
                result = {"status": "unknown", "reason": "resolution_certificate_replay_failed"}
            if result.get("status") == "unknown":
                strategies.append("truth_table_fallback")
                result = self.verifier.verify_propositional_entailment(
                    claim.get("premises"), claim.get("conclusion"))
        elif kind == "first_order_horn":
            from .first_order_horn import FirstOrderHornProver, verify_first_order_horn_certificate
            strategies.append("first_order_sld_resolution")
            result = FirstOrderHornProver().prove(claim.get("clauses"), claim.get("query"))
            if result.get("status") == "proved" and not verify_first_order_horn_certificate(result):
                result = {"status": "unknown", "reason": "first_order_certificate_replay_failed"}
        else:
            strategies.append("registered_claim_verifier")
            result = self.verifier.verify_claim(claim)
        return {
            "kind": str(kind or "unknown"),
            "status": result.get("status", "unknown"),
            "strategy": strategies,
            "result": result,
            "diagnosis": _diagnose(result),
        }

    def run(self, claims: list[Mapping[str, Any]], *,
            checkpoint: Mapping[str, Any] | None = None,
            max_claims: int | None = None) -> dict[str, Any]:
        if not isinstance(claims, list) or len(claims) > 256:
            raise ValueError("claims_must_be_a_list_of_at_most_256_items")
        if any(not isinstance(claim, Mapping) for claim in claims):
            raise TypeError("every_claim_must_be_a_mapping")
        if max_claims is not None and (
            not isinstance(max_claims, int) or isinstance(max_claims, bool) or max_claims < 1
        ):
            raise ValueError("max_claims_must_be_a_positive_integer")
        if checkpoint is None:
            results: list[dict[str, Any]] = []
            cursor = 0
        else:
            if not verify_proof_workflow_checkpoint(checkpoint):
                return {"status": "blocked", "reason": "invalid_checkpoint",
                        "results": [], "checkpoint": None}
            if checkpoint["claims"] != claims:
                return {"status": "blocked", "reason": "checkpoint_claims_mismatch",
                        "results": [], "checkpoint": None}
            results = list(checkpoint["results"])
            cursor = checkpoint["cursor"]
        stop = len(claims) if max_claims is None else min(len(claims), cursor + max_claims)
        while cursor < stop:
            try:
                item = self._solve_one(claims[cursor])
            except (TypeError, ValueError, RecursionError) as error:
                safe_result = {"status": "unknown", "reason": "workflow_input_or_runtime_error",
                               "error_type": type(error).__name__}
                item = {"kind": str(claims[cursor].get("kind", "unknown")),
                        "status": "unknown", "strategy": ["workflow_guard"],
                        "result": safe_result, "diagnosis": _diagnose(safe_result)}
            results.append(item)
            cursor += 1
        paused = cursor < len(claims)
        statuses = [item["status"] for item in results]
        if paused:
            proof_status = "in_progress"
        elif statuses and all(status == "proved" for status in statuses):
            proof_status = "proved"
        elif "disproved" in statuses:
            proof_status = "disproved"
        elif "unknown" in statuses:
            proof_status = "unknown"
        else:
            proof_status = "completed_with_scoped_results"
        state = _seal({
            "format": _FORMAT, "version": 1,
            "claims": [dict(claim) for claim in claims],
            "cursor": cursor, "results": results,
        })
        return {
            "status": "paused" if paused else "completed",
            "proof_status": proof_status,
            "completed_claims": cursor,
            "total_claims": len(claims),
            "results": results,
            "checkpoint": state,
        }

    def resume(self, claims: list[Mapping[str, Any]],
               checkpoint: Mapping[str, Any], *,
               max_claims: int | None = None) -> dict[str, Any]:
        return self.run(claims, checkpoint=checkpoint, max_claims=max_claims)

    @staticmethod
    def save_checkpoint(checkpoint: Mapping[str, Any], path: str | os.PathLike[str]) -> None:
        if not verify_proof_workflow_checkpoint(checkpoint):
            raise ValueError("checkpoint_failed_integrity_validation")
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary_name = None
        try:
            with tempfile.NamedTemporaryFile(
                "w", encoding="utf-8", dir=str(target.parent),
                prefix=target.name + ".", suffix=".tmp", delete=False,
            ) as handle:
                temporary_name = handle.name
                json.dump(dict(checkpoint), handle, ensure_ascii=False,
                          sort_keys=True, separators=(",", ":"))
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary_name, target)
        finally:
            if temporary_name and os.path.exists(temporary_name):
                os.unlink(temporary_name)

    @staticmethod
    def load_checkpoint(path: str | os.PathLike[str]) -> dict[str, Any]:
        with open(path, "r", encoding="utf-8") as handle:
            checkpoint = json.load(handle)
        if not verify_proof_workflow_checkpoint(checkpoint):
            raise ValueError("checkpoint_failed_integrity_validation")
        return checkpoint
