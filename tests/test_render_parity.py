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


class _FakeTokenizer:
    """Minimal Qwen-style chat template for suffix derivation."""

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False):
        out = ""
        for m in messages:
            out += "<|im_start|>" + m["role"] + "\n" + m["content"] + "<|im_end|>\n"
        if add_generation_prompt:
            out += "<|im_start|>assistant\n"
        return out


class TestAssistantTurnSuffix(unittest.TestCase):
    def test_suffix_derived_from_template(self):
        self.assertEqual(rp.assistant_turn_suffix(_FakeTokenizer()), "<|im_end|>\n")

    def test_suffix_none_when_template_breaks_probe(self):
        class Broken:
            def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False):
                return "no probe here"
        self.assertIsNone(rp.assistant_turn_suffix(Broken()))

    def test_full_close_equal(self):
        suffix = "<|im_end|>\n"
        server = "<|im_start|>user\nx<|im_end|>\n<|im_start|>assistant\ny"
        transformers = server + suffix
        self.assertTrue(rp.full_close_equal(transformers, server, suffix))
        self.assertFalse(rp.full_close_equal(transformers, server, "<|eot|>\n"))
        self.assertFalse(rp.full_close_equal(transformers, server, None))
        self.assertFalse(rp.full_close_equal(transformers, server + "z", suffix))


if __name__ == "__main__":
    unittest.main()
