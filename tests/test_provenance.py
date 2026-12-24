import json
import subprocess
import tempfile
import unittest
from pathlib import Path

from ops import provenance

GIT = r"C:\Program Files\Git\cmd\git.exe" if Path(r"C:\Program Files\Git\cmd\git.exe").exists() else "git"


def init_git_with_script(directory, script_path):
    subprocess.run([GIT, "-C", str(directory), "init", "-q"], check=True, capture_output=True)
    subprocess.run([GIT, "-C", str(directory), "config", "user.email", "t@example.com"], check=True, capture_output=True)
    subprocess.run([GIT, "-C", str(directory), "config", "user.name", "t"], check=True, capture_output=True)
    subprocess.run([GIT, "-C", str(directory), "add", script_path.name], check=True, capture_output=True)
    subprocess.run([GIT, "-C", str(directory), "commit", "-q", "-m", "script"], check=True, capture_output=True)


class ProvenanceTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        self.base = self.dir / "base.gguf"
        self.base.write_bytes(b"base-model-bytes")
        self.dataset = self.dir / "train.jsonl"
        self.dataset.write_text('{"prompt": "x"}\n', encoding="utf-8")
        self.script = self.dir / "train.py"
        self.script.write_text("print('train')\n", encoding="utf-8")
        self.hyperparams = self.dir / "hyperparams.json"
        self.hyperparams.write_text(json.dumps({"lr": 1e-5, "epochs": 2}), encoding="utf-8")
        self.adapter = self.dir / "adapter"
        self.adapter.mkdir()
        (self.adapter / "adapter.pt").write_bytes(b"adapter-bytes")
        self.merged = self.dir / "merged"
        self.merged.mkdir()
        (self.merged / "model.safetensors").write_bytes(b"merged-bytes")
        self.bf16 = self.dir / "model-bf16.gguf"
        self.bf16.write_bytes(b"bf16-bytes")
        self.q8 = self.dir / "model-q8_0.gguf"
        self.q8.write_bytes(b"q8-bytes")
        self.models_ini = self.dir / "models.ini"
        self.models_ini.write_text(
            "[other]\nctx = 4096\n\n[cyber-v1]\nctx = 131072\nquant = q8_0\n\n[later]\nctx = 1\n",
            encoding="utf-8")
        self.battery = self.dir / "battery.json"
        self.battery.write_text(json.dumps({"items": 48}), encoding="utf-8")
        self.pool = self.dir / "test-pool.json"
        self.pool.write_text(json.dumps([{"id": "t1", "prompt": "p"}]), encoding="utf-8")
        init_git_with_script(self.dir, self.script)

    def tearDown(self):
        self.tmp.cleanup()

    def build(self):
        return provenance.build_envelope(
            base=str(self.base), dataset=str(self.dataset), script=str(self.script),
            hyperparams=str(self.hyperparams), adapter=str(self.adapter),
            merged=str(self.merged), bf16=str(self.bf16), q8=str(self.q8),
            models_ini=str(self.models_ini), preset="cyber-v1",
            battery_config=str(self.battery), pool=str(self.pool),
            converter_version="gguf-py 1.0", quantizer_version="llama.cpp test")

    def test_envelope_build_and_verify(self):
        envelope = self.build()
        self.assertEqual(len(envelope["envelope_hash"]), 64)
        self.assertEqual(len(envelope["dataset"]["sha256"]), 64)
        self.assertEqual(len(envelope["models_ini"]["stanza_sha256"]), 64)
        self.assertIn("[cyber-v1]", envelope["models_ini"]["stanza"])
        self.assertNotIn("[later]", envelope["models_ini"]["stanza"])
        self.assertIsNotNone(envelope["git_head"])
        self.assertIn(len(envelope["git_head"]), (40, 64))
        ok, reasons = provenance.verify_envelope(envelope)
        self.assertTrue(ok, reasons)

    def test_tamper_one_file_fails_verify(self):
        envelope = self.build()
        self.bf16.write_bytes(b"tampered-bytes")
        ok, reasons = provenance.verify_envelope(envelope)
        self.assertFalse(ok)
        self.assertTrue(any("bf16" in r for r in reasons), reasons)

    def test_missing_mandatory_key_fails_verify(self):
        envelope = self.build()
        del envelope["q8"]
        ok, reasons = provenance.verify_envelope(envelope)
        self.assertFalse(ok)
        self.assertTrue(any("mandatory" in r for r in reasons), reasons)

    def test_uncommitted_script_has_no_git_head_and_verify_fails(self):
        other = self.dir / "untracked.py"
        other.write_text("print(1)\n", encoding="utf-8")
        env = provenance.build_envelope(
            base=str(self.base), dataset=str(self.dataset), script=str(other),
            hyperparams=str(self.hyperparams), adapter=str(self.adapter),
            merged=str(self.merged), bf16=str(self.bf16), q8=str(self.q8),
            models_ini=str(self.models_ini), preset="cyber-v1",
            battery_config=str(self.battery), pool=str(self.pool))
        self.assertIsNone(env["git_head"])
        ok, reasons = provenance.verify_envelope(env)
        self.assertFalse(ok)
        self.assertTrue(any("git_head" in r for r in reasons), reasons)

    def test_tamper_envelope_contents_fails_verify(self):
        envelope = self.build()
        envelope["hyperparams"]["lr"] = 999
        ok, reasons = provenance.verify_envelope(envelope)
        self.assertFalse(ok)

    def test_cli_build_and_verify(self):
        out = self.dir / "envelope.json"
        rc = provenance.main([
            "--base", str(self.base), "--dataset", str(self.dataset),
            "--script", str(self.script), "--hyperparams", str(self.hyperparams),
            "--adapter", str(self.adapter), "--merged", str(self.merged),
            "--bf16", str(self.bf16), "--q8", str(self.q8),
            "--models-ini", str(self.models_ini), "--preset", "cyber-v1",
            "--battery-config", str(self.battery), "--pool", str(self.pool),
            "--out", str(out)])
        self.assertEqual(rc, 0)
        self.assertEqual(provenance.main(["--verify", str(out)]), 0)
        self.q8.write_bytes(b"changed")
        self.assertEqual(provenance.main(["--verify", str(out)]), 1)


if __name__ == "__main__":
    unittest.main()
