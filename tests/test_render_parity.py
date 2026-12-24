import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "ops"))
import render_parity as rp


class TestRenderParity(unittest.TestCase):
    def test_normalize_render(self):
        self.assertEqual(rp.normalize_render("\ufeff  a\r\nb\r\n"), "a\nb")
        self.assertEqual(rp.normalize_render("  x  "), "x")

    def test_first_diff_identical_and_prefix(self):
        self.assertIsNone(rp.first_diff("abc", "abc"))
        diff = rp.first_diff("abc", "abcd")
        self.assertEqual(diff["offset"], 3)
        self.assertIsNone(diff["a_char"])
        self.assertEqual(diff["b_char"], "d")
        diff = rp.first_diff("hello", "hallo")
        self.assertEqual(diff["offset"], 1)
        self.assertEqual(diff["a_char"], "e")
        self.assertEqual(diff["b_char"], "a")
        self.assertIn("hello", diff["a_context"])

    def test_compare_renders(self):
        ok = rp.compare_renders("same", "same")
        self.assertTrue(ok["raw_equal"])
        self.assertTrue(ok["normalized_equal"])
        self.assertIsNone(ok["first_diff"])
        bom = rp.compare_renders("\ufeffabc\n", "abc")
        self.assertFalse(bom["raw_equal"])
        self.assertTrue(bom["normalized_equal"])
        self.assertIsNotNone(bom["first_diff"])
        bad = rp.compare_renders("abc", "xyz")
        self.assertFalse(bad["raw_equal"])
        self.assertFalse(bad["normalized_equal"])
        self.assertEqual(bad["first_diff"]["offset"], 0)

    def test_extract_prompt_shapes(self):
        self.assertEqual(rp.extract_prompt({"prompt": "p"}), "p")
        self.assertEqual(rp.extract_prompt({"text": "t"}), "t")
        self.assertEqual(rp.extract_prompt({"data": {"prompt": "nested"}}), "nested")
        self.assertEqual(rp.extract_prompt({"result": {"prompt": "nested2"}}), "nested2")
        self.assertIsNone(rp.extract_prompt({"error": "nope"}))
        self.assertIsNone(rp.extract_prompt("not a dict"))

    def test_sample_rows_deterministic(self):
        rows = list(range(11))
        first = rp.sample_rows(rows, 5)
        second = rp.sample_rows(rows, 5)
        self.assertEqual(first, second)
        self.assertEqual([i for i, _ in first], [0, 2, 5, 8, 10])  # round() is bankers rounding: round(2.5)==2
        self.assertEqual(rp.sample_rows(rows, 20), list(enumerate(rows)))


if __name__ == "__main__":
    unittest.main()
