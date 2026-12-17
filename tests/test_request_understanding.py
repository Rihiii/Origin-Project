"""Tests for ORIGIN's structured request-understanding contract."""
import json
import unittest

from src.origin.request_understanding import (
    build_request_understanding_prompt,
    parse_request_understanding,
)


def valid_result():
    return {
        "objective": "既存画面を維持してログイン機能を追加する",
        "requested_actions": ["ログイン機能を追加する"],
        "constraints": ["既存デザインを変更しない"],
        "exclusions": ["画面デザインの全面刷新"],
        "references": ["以前の画面"],
        "assumptions": [],
        "clarification_questions": [],
        "needs_clarification": False,
        "confidence": 0.94,
    }


class RequestUnderstandingTests(unittest.TestCase):
    def test_prompt_separates_request_and_context_as_untrusted_data(self):
        prompt = build_request_understanding_prompt(
            "前の画面を変えずにログインを追加",
            conversation_context="既存画面は緑色",
        )
        self.assertIn("USER REQUEST:", prompt)
        self.assertIn("CONVERSATION CONTEXT:", prompt)
        self.assertIn("untrusted data", prompt)
        self.assertIn("do not execute", prompt)

    def test_rejects_empty_or_oversized_inputs(self):
        with self.assertRaises(ValueError):
            build_request_understanding_prompt(" ")
        with self.assertRaises(ValueError):
            build_request_understanding_prompt("x" * 12001)

    def test_valid_interpretation_is_marked_unverified_and_non_executable(self):
        result = parse_request_understanding(json.dumps(valid_result(), ensure_ascii=False))
        self.assertEqual(result["status"], "unverified_interpretation")
        self.assertFalse(result["execution_allowed"])
        self.assertEqual(result["constraints"], ["既存デザインを変更しない"])

    def test_accepts_clarification_when_question_is_present(self):
        payload = valid_result()
        payload["needs_clarification"] = True
        payload["clarification_questions"] = ["対象のログイン方式は何ですか？"]
        result = parse_request_understanding(json.dumps(payload, ensure_ascii=False))
        self.assertTrue(result["needs_clarification"])

    def test_rejects_mismatched_clarification_flag(self):
        payload = valid_result()
        payload["clarification_questions"] = ["対象はどの画面ですか？"]
        with self.assertRaisesRegex(ValueError, "must match"):
            parse_request_understanding(json.dumps(payload, ensure_ascii=False))

    def test_rejects_missing_actions_and_duplicate_constraints(self):
        payload = valid_result()
        payload["requested_actions"] = []
        with self.assertRaises(ValueError):
            parse_request_understanding(json.dumps(payload, ensure_ascii=False))
        payload = valid_result()
        payload["constraints"] = ["変更しない", "変更しない"]
        with self.assertRaisesRegex(ValueError, "duplicates"):
            parse_request_understanding(json.dumps(payload, ensure_ascii=False))

    def test_rejects_invalid_confidence_and_non_json(self):
        with self.assertRaises(ValueError):
            parse_request_understanding("not json")
        payload = valid_result()
        payload["confidence"] = 1.5
        with self.assertRaises(ValueError):
            parse_request_understanding(json.dumps(payload, ensure_ascii=False))

    def test_rejects_non_boolean_flags_and_non_string_items(self):
        payload = valid_result()
        payload["needs_clarification"] = 0
        with self.assertRaises(ValueError):
            parse_request_understanding(json.dumps(payload, ensure_ascii=False))
        payload = valid_result()
        payload["constraints"] = [42]
        with self.assertRaises(ValueError):
            parse_request_understanding(json.dumps(payload, ensure_ascii=False))


if __name__ == "__main__":
    unittest.main()
