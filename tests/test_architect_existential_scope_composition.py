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


if __name__ == "__main__":
    unittest.main()
