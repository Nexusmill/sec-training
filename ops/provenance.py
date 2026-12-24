# ops/provenance.py - full 64-hex provenance envelope.
#
# Binds base -> dataset -> script/git HEAD -> hyperparams -> adapter ->
# merged -> BF16 GGUF -> Q8_0 GGUF -> exact models.ini stanza -> battery
# config -> eval pool, sealed with envelope_hash.
import argparse
import hashlib
import json
import subprocess
from pathlib import Path


def canonical_json(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def hash_json(obj):
    return hashlib.sha256(canonical_json(obj).encode("utf-8")).hexdigest()


def file_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def dir_sha256(path):
    p = Path(path)
    h = hashlib.sha256()
    files = sorted(
        (f for f in p.rglob("*") if f.is_file()),
        key=lambda f: f.relative_to(p).as_posix(),
    )
    for f in files:
        h.update(f.relative_to(p).as_posix().encode("utf-8"))
        h.update(b"\0")
        h.update(file_sha256(f).encode("ascii"))
        h.update(b"\n")
    return h.hexdigest()


def path_sha256(path):
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"provenance input missing: {path}")
    return dir_sha256(p) if p.is_dir() else file_sha256(p)


def _valid_sha(value):
    return bool(value) and len(value) in (40, 64) and all(c in "0123456789abcdefABCDEF" for c in value)


def git_head_sha(repo_dir):
    try:
        result = subprocess.run(
            ["git", "-C", str(repo_dir), "rev-parse", "HEAD"],
            capture_output=True, text=True, timeout=15)
    except Exception:
        return None
    if result.returncode != 0:
        return None
    value = result.stdout.strip()
    # accept SHA-1 (40 hex, default git) and SHA-256 (64 hex) object ids
    return value.lower() if _valid_sha(value) else None


def script_commit_sha(script_path):
    """The commit that last authored the script file (stable across later
    commits, unlike repo HEAD). None when the script is untracked or outside a
    git repo -> verify fails closed (gate_20261224-... HIGH: git_head pinned to
    HEAD self-invalidated the envelope on its own commit)."""
    p = Path(script_path).resolve()
    try:
        top = subprocess.run(["git", "-C", str(p.parent), "rev-parse", "--show-toplevel"],
                             capture_output=True, text=True, timeout=15)
        if top.returncode != 0:
            return None
        root = Path(top.stdout.strip())
        rel = p.relative_to(root).as_posix()
        out = subprocess.run(["git", "-C", str(root), "log", "-1", "--format=%H", "--", rel],
                             capture_output=True, text=True, timeout=15)
        if out.returncode != 0:
            return None
        value = out.stdout.strip()
        return value.lower() if _valid_sha(value) else None
    except Exception:
        return None


def extract_ini_stanza(ini_text, preset):
    lines = ini_text.splitlines()
    start = None
    for i, line in enumerate(lines):
        if line.strip() == f"[{preset}]":
            start = i
            break
    if start is None:
        raise ValueError(f"preset {preset!r} not found in models.ini")
    end = len(lines)
    for j in range(start + 1, len(lines)):
        if lines[j].lstrip().startswith("["):
            end = j
            break
    return "\n".join(lines[start:end]) + "\n"


def _entry(name, path, kind=None):
    p = Path(path)
    return {
        "name": name,
        "path": str(p),
        "kind": kind or ("dir" if p.is_dir() else "file"),
        "sha256": path_sha256(p),
    }


def _load_hyperparams(value):
    p = Path(value)
    if p.is_file():
        with open(p, "r", encoding="utf-8") as fh:
            return json.load(fh), str(p), file_sha256(p)
    return json.loads(value), None, None


def build_envelope(**kwargs):
    envelope = {}
    for name in ("base", "dataset", "script", "adapter", "merged", "bf16", "q8"):
        if kwargs.get(name):
            envelope[name] = _entry(name, kwargs[name])
    if kwargs.get("hyperparams"):
        parsed, hp_path, hp_sha = _load_hyperparams(kwargs["hyperparams"])
        envelope["hyperparams"] = parsed
        envelope["hyperparams_hash"] = hash_json(parsed)
        if hp_path:
            envelope["hyperparams_path"] = hp_path
            envelope["hyperparams_file_sha256"] = hp_sha
    if kwargs.get("script"):
        envelope["git_head"] = script_commit_sha(kwargs["script"])
        envelope["repo_head_at_build"] = git_head_sha(Path(kwargs["script"]).parent)
    if kwargs.get("models_ini") and kwargs.get("preset"):
        ini_path = Path(kwargs["models_ini"])
        stanza = extract_ini_stanza(ini_path.read_text(encoding="utf-8"), kwargs["preset"])
        envelope["models_ini"] = {
            "path": str(ini_path),
            "preset": kwargs["preset"],
            "stanza": stanza,
            "stanza_sha256": hashlib.sha256(stanza.encode("utf-8")).hexdigest(),
            "sha256": file_sha256(ini_path),
        }
    for name in ("battery_config", "pool"):
        if kwargs.get(name):
            envelope[name] = _entry(name, kwargs[name])
    envelope["converter_version"] = kwargs.get("converter_version")
    envelope["quantizer_version"] = kwargs.get("quantizer_version")
    envelope["envelope_hash"] = hash_json(envelope)
    return envelope


def _recompute(entry):
    if not isinstance(entry, dict) or "path" not in entry or "sha256" not in entry:
        return None
    return path_sha256(entry["path"])


REQUIRED_ENVELOPE_KEYS = ("base", "dataset", "script", "adapter", "merged", "bf16", "q8",
                         "hyperparams_hash", "models_ini", "battery_config", "pool", "git_head",
                         "envelope_hash")


def verify_envelope(envelope):
    reasons = []
    stored_hash = envelope.get("envelope_hash")
    missing = [k for k in REQUIRED_ENVELOPE_KEYS if k not in envelope or envelope.get(k) in (None, "", {})]
    if missing:
        reasons.append("envelope missing mandatory key(s): " + ", ".join(missing))
    without = {k: v for k, v in envelope.items() if k != "envelope_hash"}
    if stored_hash != hash_json(without):
        reasons.append("envelope_hash mismatch (envelope contents tampered or altered)")
    for name in ("base", "dataset", "script", "adapter", "merged", "bf16", "q8", "battery_config", "pool"):
        if name in envelope:
            try:
                if _recompute(envelope[name]) != envelope[name].get("sha256"):
                    reasons.append(f"{name} sha256 mismatch (file changed after envelope build)")
            except Exception as exc:
                reasons.append(f"{name} unreadable: {exc}")
    if "hyperparams_hash" in envelope:
        if hash_json(envelope.get("hyperparams")) != envelope["hyperparams_hash"]:
            reasons.append("hyperparams_hash mismatch")
        if envelope.get("hyperparams_file_sha256"):
            try:
                if file_sha256(envelope["hyperparams_path"]) != envelope["hyperparams_file_sha256"]:
                    reasons.append("hyperparams file sha256 mismatch")
            except Exception as exc:
                reasons.append(f"hyperparams file unreadable: {exc}")
    if envelope.get("script"):
        if envelope.get("git_head") is None:
            reasons.append("git_head missing (script not committed / not in a git repo)")
        elif script_commit_sha(envelope["script"]["path"]) != envelope["git_head"]:
            reasons.append("git_head mismatch (script commit changed since envelope build)")
    if "models_ini" in envelope:
        try:
            ini = envelope["models_ini"]
            stanza = extract_ini_stanza(Path(ini["path"]).read_text(encoding="utf-8"), ini["preset"])
            if stanza != ini.get("stanza"):
                reasons.append("models.ini stanza mismatch")
            if hashlib.sha256(stanza.encode("utf-8")).hexdigest() != ini.get("stanza_sha256"):
                reasons.append("models.ini stanza_sha256 mismatch")
            if file_sha256(ini["path"]) != ini.get("sha256"):
                reasons.append("models.ini file sha256 mismatch")
        except Exception as exc:
            reasons.append(f"models.ini unreadable: {exc}")
    return (not reasons, reasons)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Build or verify a provenance envelope.")
    parser.add_argument("--base")
    parser.add_argument("--dataset")
    parser.add_argument("--script")
    parser.add_argument("--hyperparams")
    parser.add_argument("--adapter")
    parser.add_argument("--merged")
    parser.add_argument("--bf16")
    parser.add_argument("--q8")
    parser.add_argument("--models-ini")
    parser.add_argument("--preset")
    parser.add_argument("--battery-config")
    parser.add_argument("--pool")
    parser.add_argument("--converter-version")
    parser.add_argument("--quantizer-version")
    parser.add_argument("--out")
    parser.add_argument("--verify")
    args = parser.parse_args(argv)
    if args.verify:
        try:
            envelope = json.loads(Path(args.verify).read_text(encoding="utf-8"))
            ok, reasons = verify_envelope(envelope)
        except Exception as exc:
            print("VERIFY FAIL")
            print(f"  - envelope unreadable: {exc}")
            return 1
        if ok:
            print("VERIFY OK")
            print(envelope.get("envelope_hash"))
        else:
            print("VERIFY FAIL")
            for reason in reasons:
                print(f"  - {reason}")
        return 0 if ok else 1
    if not args.out:
        parser.error("--out is required when building an envelope")
    try:
        envelope = build_envelope(
            base=args.base, dataset=args.dataset, script=args.script,
            hyperparams=args.hyperparams, adapter=args.adapter, merged=args.merged,
            bf16=args.bf16, q8=args.q8, models_ini=args.models_ini, preset=args.preset,
            battery_config=args.battery_config, pool=args.pool,
            converter_version=args.converter_version, quantizer_version=args.quantizer_version)
    except Exception as exc:
        print(f"ERROR: {exc}")
        return 1
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(envelope, fh, indent=2, sort_keys=True)
    print(envelope["envelope_hash"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
