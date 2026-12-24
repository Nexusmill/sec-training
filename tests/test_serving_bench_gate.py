import json, struct, sys, tempfile, unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "ops"))
import serving_bench_gate as sb


def make_gguf(path, file_type=7, extra_kv=True):
    # minimal GGUF v3 header: magic, version, tensor_count, kv_count, kv pairs
    with open(path, "wb") as f:
        f.write(b"GGUF")
        f.write(struct.pack("<I", 3))
        f.write(struct.pack("<Q", 0))  # tensor count
        kvs = []
        if extra_kv:
            kvs.append(("general.architecture", 8, "qwen3"))
        if file_type is not None:
            kvs.append(("general.file_type", 4, file_type))
        f.write(struct.pack("<Q", len(kvs)))
        for key, vt, val in kvs:
            kb = key.encode("utf-8")
            f.write(struct.pack("<Q", len(kb))); f.write(kb)
            f.write(struct.pack("<I", vt))
            if vt == 8:
                vb = val.encode("utf-8")
                f.write(struct.pack("<Q", len(vb))); f.write(vb)
            elif vt == 4:
                f.write(struct.pack("<I", val))


class TestServingBenchGate(unittest.TestCase):
    def test_parse_ini_preset(self):
        with tempfile.TemporaryDirectory() as d:
            ini = Path(d) / "models.ini"
            ini.write_text("[a]\nmodel = x.gguf\nctx-size = 1024\n\n[b]\nmodel = y.gguf\nspec-type = draft-mtp\n# comment\n", encoding="utf-8")
            p = sb.parse_ini_preset(ini, "b")
            self.assertEqual(p["model"], "y.gguf")
            self.assertEqual(p["spec-type"], "draft-mtp")
            self.assertNotIn("ctx-size", p)
            self.assertEqual(sb.parse_ini_preset(ini, "nope"), {})

    def test_gguf_file_type_and_quant_check(self):
        with tempfile.TemporaryDirectory() as d:
            good = Path(d) / "q8.gguf"; make_gguf(good, 7)
            self.assertEqual(sb.gguf_file_type(good), 7)
            ok, name, _ = sb.quant_check(good)
            self.assertTrue(ok); self.assertEqual(name, "MOSTLY_Q8_0")
            bf = Path(d) / "bf16.gguf"; make_gguf(bf, 32)
            self.assertTrue(sb.quant_check(bf)[0])
            q4 = Path(d) / "q4.gguf"; make_gguf(q4, 15)
            ok4, name4, _ = sb.quant_check(q4)
            self.assertFalse(ok4); self.assertEqual(name4, "MOSTLY_Q4_K_M")
            noft = Path(d) / "noft.gguf"; make_gguf(noft, None)
            self.assertFalse(sb.quant_check(noft)[0])
            notgguf = Path(d) / "bad.gguf"; notgguf.write_text("hello", encoding="utf-8")
            self.assertFalse(sb.quant_check(notgguf)[0])

    def test_spec_check(self):
        self.assertFalse(sb.spec_check({})[0])
        self.assertFalse(sb.spec_check({"spec-type": "none"})[0])
        with tempfile.TemporaryDirectory() as d:
            draft = Path(d) / "d.gguf"; draft.write_bytes(b"x")
            self.assertTrue(sb.spec_check({"spec-type": "draft-dflash", "spec-draft-model": str(draft)})[0])
            self.assertTrue(sb.spec_check({"spec-type": "draft-mtp"})[0])
            self.assertFalse(sb.spec_check({"spec-type": "draft-dflash"})[0])  # no draft model
            self.assertFalse(sb.spec_check({"spec-type": "draft-dflash", "spec-draft-model": str(Path(d) / "missing.gguf")})[0])
            self.assertTrue(sb.spec_check({"spec-type": "ngram-simple"})[0])

    def test_build_server_args(self):
        args = sb.build_server_args(Path("eng"), {
            "model": "m.gguf", "n-gpu-layers": "99", "threads": "8", "flash-attn": "on",
            "ctx-size": "4096", "cache-type-k": "q8_0", "cache-type-v": "q8_0",
            "jinja": "true", "spec-type": "draft-mtp", "spec-draft-n-max": "3"}, 8099)
        self.assertIn("-ngl", args); self.assertIn("--jinja", args)
        self.assertIn("--spec-type", args); self.assertIn("draft-mtp", args)
        self.assertIn("--spec-draft-n-max", args)

    def test_evaluate_static(self):
        with tempfile.TemporaryDirectory() as d:
            model = Path(d) / "m.gguf"; make_gguf(model, 7)
            draft = Path(d) / "d.gguf"; make_gguf(draft, 7)
            ini = Path(d) / "models.ini"
            ini.write_text(f"[p]\nmodel = {model}\nn-gpu-layers = 99\nspec-type = draft-dflash\nspec-draft-model = {draft}\n", encoding="utf-8")
            ok, rep = sb.evaluate(ini, "p", run=False)
            self.assertTrue(ok, rep["reasons"])
            self.assertTrue(rep["checks"]["quant_q8_or_higher"])
            self.assertTrue(rep["checks"]["spec_configured"])
            # no spec -> fail
            ini2 = Path(d) / "models2.ini"
            ini2.write_text(f"[p]\nmodel = {model}\n", encoding="utf-8")
            ok2, rep2 = sb.evaluate(ini2, "p", run=False)
            self.assertFalse(ok2)
            self.assertFalse(rep2["checks"]["spec_configured"])
            # q4 model -> fail
            q4 = Path(d) / "q4.gguf"; make_gguf(q4, 15)
            ini3 = Path(d) / "models3.ini"
            ini3.write_text(f"[p]\nmodel = {q4}\nspec-type = draft-mtp\n", encoding="utf-8")
            ok3, rep3 = sb.evaluate(ini3, "p", run=False)
            self.assertFalse(ok3)
            self.assertFalse(rep3["checks"]["quant_q8_or_higher"])


if __name__ == "__main__":
    unittest.main()
