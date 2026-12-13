"""Adversarial scope-composition regressions for the bounded predicate proof checker."""

import unittest

from examples.evaluate_architect_taskbench import _verify_predicate_proof


class ExistentialScopeCompositionTests(unittest.TestCase):
    def test_two_witnesses_compose_implication_and_reductio_before_inner_to_outer_discharge(self):
        atom = lambda name, *terms: {
            "atom": {"predicate": name, "args": list(terms)}
        }
        exists_p = {"exists": {"var": "x", "formula": atom("P", "x")}}
        exists_q = {"exists": {"var": "y", "formula": atom("Q", "y")}}
        joint = {"forall": {"var": "x", "formula": {
            "forall": {"var": "y", "formula": {
                "implies": [
                    {"and": [atom("P", "x"), atom("Q", "y")]},
                    atom("T", "a"),
                ]
            }}
        }}}
        conjunction = {"and": [atom("P", "w1"), atom("Q", "w2")]}
        t_a = atom("T", "a")
        not_t_a = {"not": t_a}
        false = {"false": True}
        expected = {
            "domain": ["a", "b"],
            "predicates": {"P": ["a"], "Q": ["b"], "T": ["a"]},
            "premises": [exists_p, exists_q, joint],
            "conclusion": t_a,
        }
        steps = [
            {"id": "prem-p", "formula": exists_p, "rule": "premise",
             "premise_index": 0, "from": []},
            {"id": "prem-q", "formula": exists_q, "rule": "premise",
             "premise_index": 1, "from": []},
            {"id": "prem-joint", "formula": joint, "rule": "premise",
             "premise_index": 2, "from": []},
            {"id": "open-w1", "formula": atom("P", "w1"),
             "rule": "exists_assumption", "witness": "w1",
             "scope": "outer-w1", "from": ["prem-p"]},
            {"id": "open-w2", "formula": atom("Q", "w2"),
             "rule": "exists_assumption", "witness": "w2",
             "scope": "inner-w2", "from": ["prem-q"]},
            {"id": "combine", "formula": conjunction,
             "rule": "and_intro", "from": ["open-w1", "open-w2"]},
            {"id": "joint-at-w1", "formula": {"forall": {"var": "y", "formula": {
                "implies": [
                    {"and": [atom("P", "w1"), atom("Q", "y")]}, t_a
                ]
            }}}, "rule": "forall_elim", "individual": "w1",
             "from": ["prem-joint"]},
            {"id": "joint-at-both", "formula": {
                "implies": [conjunction, t_a]
            }, "rule": "forall_elim", "individual": "w2",
             "from": ["joint-at-w1"]},
            {"id": "assume-conjunction", "formula": conjunction,
             "rule": "assumption", "scope": "implication-scope", "from": []},
            {"id": "derive-under-assumption", "formula": t_a,
             "rule": "modus_ponens",
             "from": ["joint-at-both", "assume-conjunction"]},
            {"id": "introduce-implication",
             "formula": {"implies": [conjunction, t_a]},
             "rule": "implication_intro", "discharge": "implication-scope",
             "from": ["assume-conjunction", "derive-under-assumption"]},
            {"id": "derive-t", "formula": t_a, "rule": "modus_ponens",
             "from": ["introduce-implication", "combine"]},
            {"id": "assume-not-t", "formula": not_t_a,
             "rule": "assumption", "scope": "reductio-scope", "from": []},
            {"id": "contradiction", "formula": false, "rule": "contradiction",
             "from": ["derive-t", "assume-not-t"]},
            {"id": "pbc", "formula": t_a, "rule": "proof_by_contradiction",
             "discharge": "reductio-scope", "from": ["contradiction"]},
            {"id": "close-w2", "formula": t_a, "rule": "exists_elim",
             "discharge": "inner-w2", "from": ["prem-q", "pbc"]},
            {"id": "close-w1", "formula": t_a, "rule": "exists_elim",
             "discharge": "outer-w1", "from": ["prem-p", "close-w2"]},
        ]
        passed, reason = _verify_predicate_proof(expected, {"steps": steps})
        self.assertTrue(passed, reason)

        # The outer existential scope must not be discharged before the inner one.
        wrong_order = [dict(step) for step in steps]
        wrong_order[15] = dict(
            wrong_order[15], discharge="outer-w1",
            **{"from": ["prem-p", "pbc"]}
        )
        passed, reason = _verify_predicate_proof(expected, {"steps": wrong_order})
        self.assertFalse(passed, "outer witness was discharged before inner witness")
        self.assertIn("invalid 'exists_elim' derivation", reason)

        # A witness-dependent line remains inaccessible after the inner scope closes,
        # even though its formula is not itself an existential witness conclusion.
        stale = [dict(step) for step in steps]
        stale.insert(16, {
            "id": "reuse-after-inner-close", "formula": t_a,
            "rule": "modus_ponens",
            "from": ["joint-at-both", "combine"],
        })
        passed, reason = _verify_predicate_proof(expected, {"steps": stale})
        self.assertFalse(passed, "a derivation depending on the closed inner witness was reused")
        self.assertIn("outside the active assumption scopes", reason)


    def test_three_witnesses_allow_partial_discharge_without_losing_outer_dependency(self):
        atom = lambda name, *terms: {
            "atom": {"predicate": name, "args": list(terms)}
        }
        exists_p = {"exists": {"var": "x", "formula": atom("P", "x")}}
        exists_q = {"exists": {"var": "y", "formula": atom("Q", "y")}}
        exists_r = {"exists": {"var": "z", "formula": atom("R", "z")}}
        result = {"or": [atom("P", "w1"), atom("Q", "w1")]}
        expected = {
            "domain": ["a", "b"],
            "predicates": {"P": ["a"], "Q": ["b"], "R": ["a"]},
            "premises": [exists_p, exists_q, exists_r],
            "conclusion": exists_p,
        }
        steps = [
            {"id": "prem-p", "formula": exists_p, "rule": "premise", "premise_index": 0, "from": []},
            {"id": "prem-q", "formula": exists_q, "rule": "premise", "premise_index": 1, "from": []},
            {"id": "prem-r", "formula": exists_r, "rule": "premise", "premise_index": 2, "from": []},
            {"id": "open-w1", "formula": atom("P", "w1"), "rule": "exists_assumption",
             "witness": "w1", "scope": "scope-w1", "from": ["prem-p"]},
            {"id": "open-w2", "formula": atom("Q", "w2"), "rule": "exists_assumption",
             "witness": "w2", "scope": "scope-w2", "from": ["prem-q"]},
            {"id": "open-w3", "formula": atom("R", "w3"), "rule": "exists_assumption",
             "witness": "w3", "scope": "scope-w3", "from": ["prem-r"]},
            {"id": "derive-with-three-open", "formula": result, "rule": "or_intro",
             "from": ["open-w1"]},
            {"id": "close-w3", "formula": result, "rule": "exists_elim",
             "discharge": "scope-w3", "from": ["prem-r", "derive-with-three-open"]},
            {"id": "derive-with-two-open", "formula": result, "rule": "or_intro",
             "from": ["open-w1"]},
            {"id": "close-w2", "formula": result, "rule": "exists_elim",
             "discharge": "scope-w2", "from": ["prem-q", "derive-with-two-open"]},
            {"id": "repackage-w1", "formula": exists_p, "rule": "exists_intro",
             "individual": "w1", "from": ["open-w1"]},
            {"id": "close-w1", "formula": exists_p, "rule": "exists_elim",
             "discharge": "scope-w1", "from": ["prem-p", "repackage-w1"]},
        ]
        passed, reason = _verify_predicate_proof(expected, {"steps": steps})
        self.assertTrue(passed, reason)

        # The line created under all three witnesses must not be reused after w3 closes.
        stale = [dict(step) for step in steps]
        stale.insert(8, {
            "id": "reuse-three-deep-line", "formula": result,
            "rule": "or_intro", "from": ["derive-with-three-open"],
        })
        passed, reason = _verify_predicate_proof(expected, {"steps": stale})
        self.assertFalse(passed, "a line from the discharged w3 scope was reused")
        self.assertIn("outside the active assumption scopes", reason)

        # The inner witness cannot escape by being placed in the discharge result.
        leaking = [dict(step) for step in steps]
        leaking[9] = dict(
            leaking[9],
            formula=atom("Q", "w2"),
            **{"rule": "exists_elim", "discharge": "scope-w2",
               "from": ["prem-q", "open-w2"]}
        )
        passed, reason = _verify_predicate_proof(expected, {"steps": leaking})
        self.assertFalse(passed, "the w2 witness leaked through exists_elim")
        self.assertIn("invalid 'exists_elim' derivation", reason)

    def test_ordinary_assumption_outlives_existential_witness_and_is_discharged_last(self):
        atom = lambda name, *terms: {
            "atom": {"predicate": name, "args": list(terms)}
        }
        exists_p = {"exists": {"var": "x", "formula": atom("P", "x")}}
        condition = atom("S", "a")
        expected = {
            "domain": ["a", "b"],
            "predicates": {"P": ["a"], "S": ["a"]},
            "premises": [exists_p],
            "conclusion": {"implies": [condition, exists_p]},
        }
        steps = [
            {"id": "prem-p", "formula": exists_p, "rule": "premise", "premise_index": 0, "from": []},
            {"id": "assume-condition", "formula": condition, "rule": "assumption",
             "scope": "condition-scope", "from": []},
            {"id": "open-w", "formula": atom("P", "w"), "rule": "exists_assumption",
             "witness": "w", "scope": "witness-scope", "from": ["prem-p"]},
            {"id": "repackage", "formula": exists_p, "rule": "exists_intro",
             "individual": "w", "from": ["open-w"]},
            {"id": "close-w", "formula": exists_p, "rule": "exists_elim",
             "discharge": "witness-scope", "from": ["prem-p", "repackage"]},
            {"id": "close-condition", "formula": {"implies": [condition, exists_p]},
             "rule": "implication_intro", "discharge": "condition-scope",
             "from": ["assume-condition", "close-w"]},
        ]
        passed, reason = _verify_predicate_proof(expected, {"steps": steps})
        self.assertTrue(passed, reason)

        # The ordinary assumption is outermost and cannot close while the witness is open.
        wrong_order = [dict(step) for step in steps]
        wrong_order[4] = dict(
            wrong_order[4],
            formula={"implies": [condition, exists_p]},
            rule="implication_intro",
            discharge="condition-scope",
            **{"from": ["assume-condition", "repackage"]}
        )
        passed, reason = _verify_predicate_proof(expected, {"steps": wrong_order})
        self.assertFalse(passed, "the outer condition scope closed before its witness child")
        self.assertIn("invalid 'implication_intro' derivation", reason)


if __name__ == "__main__":
    unittest.main()

class EqualityBiconditionalNestedWitnessReductioTests(unittest.TestCase):
    def _fixture(self):
        atom = lambda name, *terms: {
            "atom": {"predicate": name, "args": list(terms)}
        }
        exists_p = {"exists": {"var": "x", "formula": atom("P", "x")}}
        exists_r = {"exists": {"var": "y", "formula": atom("R", "y")}}
        equality = {"equals": ["a", "b"]}
        source = {"forall": {"var": "x", "formula": {
            "iff": [atom("P", "x"), atom("T", "a")]
        }}}
        rewritten = {"forall": {"var": "x", "formula": {
            "iff": [atom("P", "x"), atom("T", "b")]
        }}}
        p_w, r_v, t_b = atom("P", "w"), atom("R", "v"), atom("T", "b")
        iff_w = {"iff": [p_w, t_b]}
        not_t_b = {"not": t_b}
        false = {"false": True}
        expected = {
            "domain": ["a", "b"],
            "predicates": {"P": ["a"], "R": ["b"], "T": ["b"]},
            "premises": [exists_p, exists_r, equality, source],
            "conclusion": t_b,
        }
        return (atom, exists_p, exists_r, equality, source, rewritten,
                p_w, r_v, t_b, iff_w, not_t_b, false, expected)

    def _steps(self, f):
        (atom, exists_p, exists_r, equality, source, rewritten,
         p_w, r_v, t_b, iff_w, not_t_b, false, expected) = f
        return [
            {"id": "prem-p", "formula": exists_p, "rule": "premise", "premise_index": 0, "from": []},
            {"id": "prem-r", "formula": exists_r, "rule": "premise", "premise_index": 1, "from": []},
            {"id": "prem-eq", "formula": equality, "rule": "premise", "premise_index": 2, "from": []},
            {"id": "prem-source", "formula": source, "rule": "premise", "premise_index": 3, "from": []},
            {"id": "rewrite", "formula": rewritten, "rule": "equality_elim", "from": ["prem-eq", "prem-source"]},
            {"id": "open-w", "formula": p_w, "rule": "exists_assumption",
             "witness": "w", "scope": "outer-w", "from": ["prem-p"]},
            {"id": "open-v", "formula": r_v, "rule": "exists_assumption",
             "witness": "v", "scope": "inner-v", "from": ["prem-r"]},
            {"id": "instantiate-inner", "formula": iff_w, "rule": "forall_elim",
             "individual": "w", "from": ["rewrite"]},
            {"id": "derive-t-inner", "formula": t_b, "rule": "iff_elim",
             "from": ["instantiate-inner", "open-w"]},
            {"id": "assume-not-t", "formula": not_t_b, "rule": "assumption",
             "scope": "not-t-scope", "from": []},
            {"id": "contradiction", "formula": false, "rule": "contradiction",
             "from": ["derive-t-inner", "assume-not-t"]},
            {"id": "reductio", "formula": t_b, "rule": "proof_by_contradiction",
             "discharge": "not-t-scope", "from": ["contradiction"]},
            {"id": "close-v", "formula": t_b, "rule": "exists_elim",
             "discharge": "inner-v", "from": ["prem-r", "reductio"]},
            {"id": "instantiate-after-v", "formula": iff_w, "rule": "forall_elim",
             "individual": "w", "from": ["rewrite"]},
            {"id": "derive-t-after-v", "formula": t_b, "rule": "iff_elim",
             "from": ["instantiate-after-v", "open-w"]},
            {"id": "close-w", "formula": t_b, "rule": "exists_elim",
             "discharge": "outer-w", "from": ["prem-p", "derive-t-after-v"]},
        ]

    def test_equality_rewrite_iff_and_reductio_close_nested_witnesses_inner_first(self):
        f = self._fixture()
        passed, reason = _verify_predicate_proof(f[-1], {"steps": self._steps(f)})
        self.assertTrue(passed, reason)

    def test_nested_witness_reductio_rejects_reusing_inner_iff_result_after_close(self):
        f = self._fixture()
        steps = self._steps(f)
        steps[14] = dict(steps[14], **{"from": ["instantiate-inner", "open-w"]})
        steps[15] = dict(steps[15], **{"from": ["prem-p", "derive-t-inner"]})
        passed, reason = _verify_predicate_proof(f[-1], {"steps": steps})
        self.assertFalse(passed)
        self.assertIn("outside the active assumption scopes", reason)

    def test_nested_witness_rejects_outer_discharge_before_inner_reductio_scope(self):
        f = self._fixture()
        steps = self._steps(f)
        steps[12] = dict(
            steps[12], discharge="outer-w",
            **{"from": ["prem-p", "reductio"]}
        )
        passed, reason = _verify_predicate_proof(f[-1], {"steps": steps})
        self.assertFalse(passed)
        self.assertIn("invalid 'exists_elim' derivation", reason)
