"""Tests for deterministic ORIGIN request routing."""
import unittest

from src.origin.request_router import route_request


class RequestRouterTests(unittest.TestCase):
    def test_greeting_routes_to_conversation(self):
        result = route_request("こんにちは！今日は何をしよう？")
        self.assertEqual(result["target"], "conversation")
        self.assertEqual(result["intent"], "conversation")

    def test_general_language_question_stays_in_conversation(self):
        result = route_request("Pythonとは何ですか？")
        self.assertEqual(result["target"], "conversation")

    def test_python_implementation_routes_to_architect(self):
        result = route_request("Pythonで電卓プログラムを作って")
        self.assertEqual(result["target"], "architect")
        self.assertEqual(result["language"], "python")

    def test_java_code_review_routes_to_architect(self):
        result = route_request("このJavaコードをレビューして")
        self.assertEqual(result["target"], "architect")
        self.assertEqual(result["language"], "java")

    def test_csharp_bug_fix_routes_to_architect(self):
        result = route_request("C#のバグを直して")
        self.assertEqual(result["target"], "architect")
        self.assertEqual(result["language"], "csharp")

    def test_cpp_file_request_routes_to_architect(self):
        result = route_request("main.cppを修正して")
        self.assertEqual(result["target"], "architect")
        self.assertEqual(result["language"], "cpp")

    def test_ambiguous_language_mention_does_not_route_to_architect(self):
        result = route_request("JavaとC++の違いを教えて")
        self.assertEqual(result["target"], "conversation")

    def test_rejects_empty_and_non_string_messages(self):
        with self.assertRaises(ValueError):
            route_request("  ")
        with self.assertRaises(TypeError):
            route_request(None)


if __name__ == "__main__":
    unittest.main()
