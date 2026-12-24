
import subprocess, pathlib, sys
py = r"E:\sec-training\venv\Scripts\python.exe"
script = r"E:\sec-training\llama_cpp_scripts\convert_hf_to_gguf.py"
src, outfile, outtype = sys.argv[1], sys.argv[2], (sys.argv[3] if len(sys.argv) > 3 else "bf16")
out = pathlib.Path(outfile); out.parent.mkdir(parents=True, exist_ok=True)
r = subprocess.run([py, script, src, "--outfile", str(out), "--outtype", outtype], capture_output=True, text=True, timeout=1800)
print("convert rc", r.returncode)
print((r.stdout or "")[-800:])
print("ERR", (r.stderr or "")[-1200:])
print("exists", out.exists(), "size GB", round(out.stat().st_size/1e9, 3) if out.exists() else 0)
