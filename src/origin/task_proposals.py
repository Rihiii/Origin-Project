"""Deterministic, test-verified draft task proposals for Origin Architect.

This module does not use an external model/API to generate tasks. It expands
reviewable, project-authored task templates into a proposal dataset. Passing
unit tests verifies the supplied reference implementation against supplied
tests; it does not replace human review or independent hidden tests.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .code_tasks import evaluate_python_solution, validate_code_tasks


def _task(task_id: str, category: str, difficulty: str, task_type: str,
          prompt: str, starter: str, solution: str, tests: str) -> dict[str, Any]:
    return {
        "id": task_id,
        "language": "python",
        "category": category,
        "difficulty": difficulty,
        "task_type": task_type,
        "prompt": prompt,
        "starter_code": starter,
        "reference_solution": solution,
        "tests": tests,
        "provenance": {
            "source": "ORIGIN project-authored deterministic task template",
            "license": "project_internal",
            "authoring_method": "deterministic_template_expansion",
            "review_status": "draft",
        },
    }


_TASK_TEMPLATES = [
    _task(
        "count-vowels-normalized", "fundamentals", "easy", "implementation",
        "Implement count_vowels(text). Return the number of English vowels (a, e, i, o, u), ignoring case. Do not count y.",
        "def count_vowels(text):\n    raise NotImplementedError\n",
        "def count_vowels(text):\n    return sum(character.lower() in 'aeiou' for character in text)\n",
        "class CandidateTests(unittest.TestCase):\n"
        "    def test_mixed(self): self.assertEqual(candidate.count_vowels('Origin AI'), 5)\n"
        "    def test_case(self): self.assertEqual(candidate.count_vowels('AEIOUaeiou'), 10)\n"
        "    def test_empty(self): self.assertEqual(candidate.count_vowels(''), 0)\n"
        "    def test_y(self): self.assertEqual(candidate.count_vowels('rhythm'), 0)\n",
    ),
    _task(
        "rotate-list-right", "algorithms", "easy", "implementation",
        "Implement rotate_right(values, steps). Return a new list rotated right by steps positions. Empty lists remain empty; negative steps rotate left. Do not mutate the input.",
        "def rotate_right(values, steps):\n    raise NotImplementedError\n",
        "def rotate_right(values, steps):\n    if not values:\n        return []\n    shift = steps % len(values)\n    return list(values[-shift:]) + list(values[:-shift]) if shift else list(values)\n",
        "class CandidateTests(unittest.TestCase):\n"
        "    def test_positive(self): self.assertEqual(candidate.rotate_right([1, 2, 3, 4], 1), [4, 1, 2, 3])\n"
        "    def test_multiple(self): self.assertEqual(candidate.rotate_right([1, 2, 3], 4), [3, 1, 2])\n"
        "    def test_negative(self): self.assertEqual(candidate.rotate_right([1, 2, 3], -1), [2, 3, 1])\n"
        "    def test_empty(self): self.assertEqual(candidate.rotate_right([], 3), [])\n"
        "    def test_not_mutated(self):\n        values = [1, 2, 3]\n        candidate.rotate_right(values, 1)\n        self.assertEqual(values, [1, 2, 3])\n",
    ),
    _task(
        "balanced-brackets", "algorithms", "medium", "implementation",
        "Implement has_balanced_brackets(text). Check (), [], and {} nesting. Ignore all other characters and return False for mismatched or unclosed brackets.",
        "def has_balanced_brackets(text):\n    raise NotImplementedError\n",
        "def has_balanced_brackets(text):\n    pairs = {')': '(', ']': '[', '}': '{'}\n    opening = set(pairs.values())\n    stack = []\n    for character in text:\n        if character in opening:\n            stack.append(character)\n        elif character in pairs:\n            if not stack or stack.pop() != pairs[character]:\n                return False\n    return not stack\n",
        "class CandidateTests(unittest.TestCase):\n"
        "    def test_nested(self): self.assertTrue(candidate.has_balanced_brackets('a{b[(c)]}'))\n"
        "    def test_mismatch(self): self.assertFalse(candidate.has_balanced_brackets('([)]'))\n"
        "    def test_unclosed(self): self.assertFalse(candidate.has_balanced_brackets('((('))\n"
        "    def test_plain_text(self): self.assertTrue(candidate.has_balanced_brackets('hello world'))\n"
        "    def test_early_close(self): self.assertFalse(candidate.has_balanced_brackets(']'))\n",
    ),
    _task(
        "group-anagrams", "data_structures", "medium", "implementation",
        "Implement group_anagrams(words). Group words that contain the same letters, preserving the order of groups by first appearance and word order within each group. Matching is case-sensitive.",
        "def group_anagrams(words):\n    raise NotImplementedError\n",
        "def group_anagrams(words):\n    groups = {}\n    for word in words:\n        key = tuple(sorted(word))\n        groups.setdefault(key, []).append(word)\n    return list(groups.values())\n",
        "class CandidateTests(unittest.TestCase):\n"
        "    def test_groups(self): self.assertEqual(candidate.group_anagrams(['eat', 'tea', 'tan', 'ate', 'nat', 'bat']), [['eat', 'tea', 'ate'], ['tan', 'nat'], ['bat']])\n"
        "    def test_empty(self): self.assertEqual(candidate.group_anagrams([]), [])\n"
        "    def test_case_sensitive(self): self.assertEqual(candidate.group_anagrams(['a', 'A']), [['a'], ['A']])\n",
    ),
    _task(
        "merge-sorted-lists", "algorithms", "medium", "implementation",
        "Implement merge_sorted_lists(left, right). Merge two ascending integer lists into a new ascending list. Do not modify either input.",
        "def merge_sorted_lists(left, right):\n    raise NotImplementedError\n",
        "def merge_sorted_lists(left, right):\n    result = []\n    i = j = 0\n    while i < len(left) and j < len(right):\n        if left[i] <= right[j]:\n            result.append(left[i])\n            i += 1\n        else:\n            result.append(right[j])\n            j += 1\n    result.extend(left[i:])\n    result.extend(right[j:])\n    return result\n",
        "class CandidateTests(unittest.TestCase):\n"
        "    def test_interleaved(self): self.assertEqual(candidate.merge_sorted_lists([1, 3, 5], [2, 4, 6]), [1, 2, 3, 4, 5, 6])\n"
        "    def test_duplicates(self): self.assertEqual(candidate.merge_sorted_lists([1, 2], [1, 2]), [1, 1, 2, 2])\n"
        "    def test_empty_side(self): self.assertEqual(candidate.merge_sorted_lists([], [1]), [1])\n"
        "    def test_not_mutated(self):\n        left, right = [1, 3], [2]\n        candidate.merge_sorted_lists(left, right)\n        self.assertEqual((left, right), ([1, 3], [2]))\n",
    ),
    _task(
        "debug-off-by-one-pages", "debugging", "easy", "debugging",
        "Fix page_count(total_items, page_size). It should return the number of pages needed, rounding up. Raise ValueError when page_size is not positive and return 0 for zero items. The starter code has an off-by-one bug.",
        "def page_count(total_items, page_size):\n    return total_items // page_size\n",
        "def page_count(total_items, page_size):\n    if page_size <= 0:\n        raise ValueError('page_size must be positive')\n    if total_items < 0:\n        raise ValueError('total_items must not be negative')\n    return (total_items + page_size - 1) // page_size\n",
        "class CandidateTests(unittest.TestCase):\n"
        "    def test_exact(self): self.assertEqual(candidate.page_count(20, 5), 4)\n"
        "    def test_round_up(self): self.assertEqual(candidate.page_count(21, 5), 5)\n"
        "    def test_zero(self): self.assertEqual(candidate.page_count(0, 5), 0)\n"
        "    def test_invalid_size(self):\n        with self.assertRaises(ValueError): candidate.page_count(5, 0)\n"
        "    def test_negative_items(self):\n        with self.assertRaises(ValueError): candidate.page_count(-1, 5)\n",
    ),
    _task(
        "chunk-sequence", "fundamentals", "easy", "implementation",
        "Implement chunked(values, size). Return consecutive chunks as lists. The final chunk may be shorter. Raise ValueError if size is not positive.",
        "def chunked(values, size):\n    raise NotImplementedError\n",
        "def chunked(values, size):\n    if size <= 0:\n        raise ValueError('size must be positive')\n    return [list(values[index:index + size]) for index in range(0, len(values), size)]\n",
        "class CandidateTests(unittest.TestCase):\n"
        "    def test_chunks(self): self.assertEqual(candidate.chunked([1, 2, 3, 4, 5], 2), [[1, 2], [3, 4], [5]])\n"
        "    def test_empty(self): self.assertEqual(candidate.chunked([], 3), [])\n"
        "    def test_exact(self): self.assertEqual(candidate.chunked([1, 2], 2), [[1, 2]])\n"
        "    def test_invalid(self):\n        with self.assertRaises(ValueError): candidate.chunked([1], 0)\n",
    ),
    _task(
        "most-common-items", "data_structures", "medium", "implementation",
        "Implement most_common(values, limit). Return up to limit distinct values ordered by descending frequency; ties follow first appearance. Return an empty list when limit is zero or negative.",
        "def most_common(values, limit):\n    raise NotImplementedError\n",
        "def most_common(values, limit):\n    if limit <= 0:\n        return []\n    counts = {}\n    for value in values:\n        counts[value] = counts.get(value, 0) + 1\n    return sorted(counts, key=lambda value: -counts[value])[:limit]\n",
        "class CandidateTests(unittest.TestCase):\n"
        "    def test_frequency(self): self.assertEqual(candidate.most_common(['a', 'b', 'a', 'c', 'b', 'a'], 2), ['a', 'b'])\n"
        "    def test_tie_order(self): self.assertEqual(candidate.most_common(['b', 'a'], 2), ['b', 'a'])\n"
        "    def test_limit(self): self.assertEqual(candidate.most_common([1, 2], 0), [])\n"
        "    def test_empty(self): self.assertEqual(candidate.most_common([], 3), [])\n",
    ),
    _task(
        "normalize-whitespace-lines", "refactoring", "easy", "refactoring",
        "Implement normalize_lines(text). Strip leading/trailing whitespace from each line and remove blank lines, preserving the order of remaining lines. Return the lines joined with a single newline.",
        "def normalize_lines(text):\n    raise NotImplementedError\n",
        "def normalize_lines(text):\n    lines = [line.strip() for line in text.splitlines()]\n    return '\\n'.join(line for line in lines if line)\n",
        "class CandidateTests(unittest.TestCase):\n"
        "    def test_normalize(self): self.assertEqual(candidate.normalize_lines('  alpha  \\n\\n beta\\t\\n'), 'alpha\\nbeta')\n"
        "    def test_empty(self): self.assertEqual(candidate.normalize_lines(' \\n\\t'), '')\n"
        "    def test_order(self): self.assertEqual(candidate.normalize_lines('c\\na\\nb'), 'c\\na\\nb')\n",
    ),
    _task(
        "first-duplicate-index", "algorithms", "medium", "implementation",
        "Implement first_duplicate_index(values). Return the index of the first element whose value has appeared earlier, or -1 if all values are unique. The returned index is the second occurrence.",
        "def first_duplicate_index(values):\n    raise NotImplementedError\n",
        "def first_duplicate_index(values):\n    seen = set()\n    for index, value in enumerate(values):\n        if value in seen:\n            return index\n        seen.add(value)\n    return -1\n",
        "class CandidateTests(unittest.TestCase):\n"
        "    def test_duplicate(self): self.assertEqual(candidate.first_duplicate_index([4, 2, 4, 2]), 2)\n"
        "    def test_unique(self): self.assertEqual(candidate.first_duplicate_index([1, 2, 3]), -1)\n"
        "    def test_empty(self): self.assertEqual(candidate.first_duplicate_index([]), -1)\n"
        "    def test_second_occurrence(self): self.assertEqual(candidate.first_duplicate_index(['x', 'x']), 1)\n",
    ),
]


def build_architect_task_proposals() -> list[dict[str, Any]]:
    """Return validated, deterministic task proposals with draft provenance."""
    records = [dict(item) for item in _TASK_TEMPLATES]
    validate_code_tasks(records)
    return records


def verify_reference_solutions(
    tasks: list[dict[str, Any]], *, timeout_seconds: float = 2.0
) -> dict[str, Any]:
    """Run bundled, trusted reference solutions against their bundled tests."""
    results = []
    for task in tasks:
        result = evaluate_python_solution(
            task["reference_solution"], task["tests"],
            timeout_seconds=timeout_seconds,
        )
        results.append({"id": task["id"], **result})
    passed = sum(item["passed"] for item in results)
    return {
        "format": "origin-generated-task-verification",
        "version": 1,
        "tasks": len(results),
        "passed": passed,
        "failed": len(results) - passed,
        "all_passed": bool(results) and passed == len(results),
        "results": results,
        "warning": (
            "Only project-authored reference code is executed. Passing supplied tests "
            "does not establish test completeness or replace human review."
        ),
    }


def generate_architect_task_proposals(
    output_path: str | Path, *, timeout_seconds: float = 2.0
) -> dict[str, Any]:
    """Write proposals only when every bundled reference passes its tests."""
    tasks = build_architect_task_proposals()
    verification = verify_reference_solutions(tasks, timeout_seconds=timeout_seconds)
    if not verification["all_passed"]:
        raise RuntimeError("generated task verification failed; proposals were not written")
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    temporary.write_text(
        "".join(json.dumps(task, ensure_ascii=False, sort_keys=True) + "\\n" for task in tasks),
        encoding="utf-8",
    )
    temporary.replace(destination)
    return {
        "format": "origin-architect-task-proposals",
        "version": 1,
        "output_path": str(destination),
        "generated_tasks": len(tasks),
        "verification": verification,
        "review_status": "draft",
        "next_step": "Human review is required before changing provenance.review_status to reviewed.",
    }
