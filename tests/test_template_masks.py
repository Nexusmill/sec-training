import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "ops"))
import check_template_masks as ctm


class FakeTokenizer:
    """Char-level tokenizer with a Qwen-like thinking template.

    Prompt render ends with "<think>\\n"; full render is prompt + assistant
    content + "< |im_end|>\\n". Token ids are Unicode code points, so the
    LCP / suffix checks exercise the real helper logic.
    """

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False):
        if add_generation_prompt:
            user = messages[0]["content"]
            return "< |im_start|>user\n%s< |im_end|>\n< |im_start|>assistant\n<think>\n" % user
        user_part = "< |im_start|>user\n%s< |im_end|>\n" % messages[0]["content"]
        assistant_part = ("< |im_start|>assistant\n<think>\n%s< |im_end|>\n"
                          % messages[1]["content"])
        return user_part + assistant_part

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": [ord(c) for c in text]}

    def decode(self, ids):
        return "".join(chr(i) for i in ids)


class BrokenSuffixTokenizer(FakeTokenizer):
    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False):
        if add_generation_prompt:
            return super().apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        # Full render diverges from the prompt render inside the prompt
        # (extra X before the <think> terminator): the prompt is no
        # longer a text prefix, so prefix_ok and suffix_ok must fail.
        return ("< |im_start|>user\n%s< |im_end|>\n< |im_start|>assistant\n<think>X\n%s< |im_end|>\n"
                % (messages[0]["content"], messages[1]["content"]))


class ProcessorLike:
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer


class TestTemplateMasks(unittest.TestCase):
    def test_longest_common_prefix(self):
        self.assertEqual(ctm.longest_common_prefix([1, 2, 3], [1, 2, 4]), 2)
        self.assertEqual(ctm.longest_common_prefix([], [1]), 0)
        self.assertEqual(ctm.longest_common_prefix([1, 2], [1, 2, 3]), 2)

    def test_suffix_matches(self):
        self.assertTrue(ctm.suffix_matches([1, 2, 3, 4], 2, [3, 4]))
        self.assertFalse(ctm.suffix_matches([1, 2, 3, 4], 2, [3]))
        self.assertFalse(ctm.suffix_matches([1, 2, 3, 4], 1, [3, 4]))

    def test_verify_sample_passes_with_fake_tokenizer(self):
        messages = [{"role": "user", "content": "Hello?"},
                    {"role": "assistant", "content": "Hi there."}]
        result = ctm.verify_sample(messages, FakeTokenizer())
        self.assertTrue(result["prefix_ok"], result)
        self.assertTrue(result["suffix_ok"], result)
        self.assertGreater(result["n_prompt"], 0)
        self.assertGreater(result["n_assistant"], 0)

    def test_verify_sample_detects_suffix_divergence(self):
        messages = [{"role": "user", "content": "Hello?"},
                    {"role": "assistant", "content": "Hi there."}]
        result = ctm.verify_sample(messages, BrokenSuffixTokenizer())
        self.assertFalse(result["suffix_ok"] and result["prefix_ok"], result)

    def test_unwrap_tokenizer(self):
        fake = FakeTokenizer()
        self.assertIs(ctm.unwrap_tokenizer(ProcessorLike(fake)), fake)
        self.assertIs(ctm.unwrap_tokenizer(fake), fake)

    def test_short_row_fails_closed(self):
        result = ctm.verify_sample([{"role": "user", "content": "only"}], FakeTokenizer())
        self.assertFalse(result["prefix_ok"])
        self.assertFalse(result["suffix_ok"])

    def test_normalize_text(self):
        self.assertEqual(ctm.normalize_text("\ufeffline1\r\nline2"), "line1\nline2")


if __name__ == "__main__":
    unittest.main()
