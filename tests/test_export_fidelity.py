import sys, tempfile, unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "ops"))
import export_fidelity as ef


class TestExportFidelity(unittest.TestCase):
    def test_parse_perplexity(self):
        out = "some log\nFinal estimate: PPL = 12.3456 +/- 0.1234\n"
        self.assertAlmostEqual(ef.parse_perplexity(out), 12.3456)
        self.assertIsNone(ef.parse_perplexity("no number here"))

    def test_similarity(self):
        self.assertEqual(ef.similarity("abc", "abc"), 1.0)
        self.assertEqual(ef.similarity("", ""), 1.0)
        self.assertLess(ef.similarity("abcdef", "zzzzzz"), 0.2)

    def test_evaluate_fails_closed_on_missing_files(self):
        with tempfile.TemporaryDirectory() as d:
            ok, rep = ef.evaluate(Path(d) / "bf16.gguf", Path(d) / "q8.gguf",
                                  Path(d) / "text.txt", Path(d) / "engine")
        self.assertFalse(ok)
        self.assertFalse(rep["pass"])
        self.assertFalse(rep["checks"]["files_exist"])

    def test_evaluate_pass_and_fail_with_stubs(self):
        orig_ppl, orig_smoke = ef.run_perplexity, ef.run_smoke
        try:
            with tempfile.TemporaryDirectory() as d:
                b = Path(d) / "bf16.gguf"; q = Path(d) / "q8.gguf"; t = Path(d) / "text.txt"
                for p in (b, q, t):
                    p.write_text("x", encoding="utf-8")
                # engine binaries must exist: a missing binary fails closed now
                for exe in ("llama-perplexity.exe", "llama-completion.exe"):
                    (Path(d) / exe).write_bytes(b"stub")
                # pass case: q8 ppl 1% over bf16, smoke identical
                ef.run_perplexity = lambda ed, m, tf, **kw: {"rc": 0, "ppl": 10.0 if m == b else 10.1, "tail": ""}
                ef.run_smoke = lambda ed, m, pr, **kw: {"rc": 0, "text": "same answer", "tail": ""}
                ok, rep = ef.evaluate(b, q, t, Path(d))
                self.assertTrue(ok, rep["reasons"])
                self.assertAlmostEqual(rep["ppl_delta"], 0.01)
                self.assertEqual(rep["smoke_similarity"], 1.0)
                # fail case: q8 ppl 5% over bf16
                ef.run_perplexity = lambda ed, m, tf, **kw: {"rc": 0, "ppl": 10.0 if m == b else 10.5, "tail": ""}
                ok2, rep2 = ef.evaluate(b, q, t, Path(d))
                self.assertFalse(ok2)
                self.assertFalse(rep2["checks"]["perplexity"])
                # fail case: smoke mismatch
                ef.run_perplexity = lambda ed, m, tf, **kw: {"rc": 0, "ppl": 10.0, "tail": ""}
                ef.run_smoke = lambda ed, m, pr, **kw: {"rc": 0, "text": "same answer" if m == b else "totally different", "tail": ""}
                ok3, rep3 = ef.evaluate(b, q, t, Path(d))
                self.assertFalse(ok3)
                self.assertFalse(rep3["checks"]["smoke"])
                # fail case: rc != 0
                ef.run_perplexity = lambda ed, m, tf, **kw: {"rc": 1, "ppl": None, "tail": "err"}
                ok4, rep4 = ef.evaluate(b, q, t, Path(d))
                self.assertFalse(ok4)
                self.assertFalse(rep4["checks"]["perplexity"])
        finally:
            ef.run_perplexity, ef.run_smoke = orig_ppl, orig_smoke


if __name__ == "__main__":
    unittest.main()
