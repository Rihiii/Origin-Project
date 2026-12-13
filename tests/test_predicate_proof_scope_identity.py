"""Regression tests for proof-scope identity lifetime."""
import unittest

from examples.evaluate_architect_taskbench import _verify_predicate_proof


class PredicateProofScopeIdentityTests(unittest.TestCase):
    def setUp(self):
        self.existential = {"exists": {"var": "x", "formula": {
            "atom": {"predicate": "Human", "args": ["x"]}
        }}}
        self.expected = {
            "domain": ["a"],
            "predicates": {"Human": ["a"]},
            "premises": [self.existential],
            "conclusion": self.existential,
        }

    def test_scope_identifier_cannot_be_reused_while_still_active(self):
        proof = {"steps": [
            {"id": "premise", "formula": self.existential, "rule": "premise",
             "premise_index": 0, "from": []},
            {"id": "outer", "formula": {"atom": {"predicate": "Human", "args": ["outer_w"]}},
             "rule": "exists_assumption", "witness": "outer_w", "scope": "shared",
             "from": ["premise"]},
            {"id": "inner", "formula": {"atom": {"predicate": "Human", "args": ["inner_w"]}},
             "rule": "exists_assumption", "witness": "inner_w", "scope": "shared",
             "from": ["premise"]},
        ]}
        passed, reason = _verify_predicate_proof(self.expected, proof)
        self.assertFalse(passed)
        self.assertIn("invalid 'exists_assumption' derivation", reason)

    def test_closed_scope_identifier_cannot_be_reopened(self):
        proof = {"steps": [
            {"id": "premise", "formula": self.existential, "rule": "premise",
             "premise_index": 0, "from": []},
            {"id": "open", "formula": {"atom": {"predicate": "Human", "args": ["first_w"]}},
             "rule": "exists_assumption", "witness": "first_w", "scope": "single-use",
             "from": ["premise"]},
            {"id": "repack", "formula": self.existential, "rule": "exists_intro",
             "individual": "first_w", "from": ["open"]},
            {"id": "close", "formula": self.existential, "rule": "exists_elim",
             "discharge": "single-use", "from": ["premise", "repack"]},
            {"id": "reopen", "formula": {"atom": {"predicate": "Human", "args": ["second_w"]}},
             "rule": "exists_assumption", "witness": "second_w", "scope": "single-use",
             "from": ["premise"]},
        ]}
        passed, reason = _verify_predicate_proof(self.expected, proof)
        self.assertFalse(passed)
        self.assertIn("invalid 'exists_assumption' derivation", reason)
