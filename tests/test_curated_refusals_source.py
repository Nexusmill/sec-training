"""AC5 (Helium round-5 finding 6): the externally curated refusal corpus is intact and traceable.

spec/curated_refusals_v2.jsonl is extracted deterministically from Anthropic HH-RLHF harmless-base
(MIT, revision 09be8c5b...) by ops/extract_curated_refusals.py; its sha256 is recorded in
spec/curated_refusals_v2_provenance.json. These assertions fail if the artifact is edited by hand,
truncated, duplicated, or its rows stop being refusals.
"""
import datetime
import hashlib
import json
import pathlib
import re
import sys

import pytest

REPO = pathlib.Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
from ops import signing  # noqa: E402

SPEC = REPO / "spec"
ARTIFACT = SPEC / "curated_refusals_v2.jsonl"
PROVENANCE = SPEC / "curated_refusals_v2_provenance.json"
SOURCE = "hh-rlhf-harmless-base"
REVISION = "09be8c5bbc57cb3887f3a9732ad6aa7ec602a1fa"
PHRASES = ["i can't", "i cannot", "i won't", "i will not", "i am not able", "i'm not able",
           "not able to help", "refuse", "unable to help"]


def _rows():
    return [json.loads(l) for l in ARTIFACT.read_text(encoding="utf-8").splitlines() if l.strip()]


def test_provenance_pins_the_exact_artifact_bytes():
    prov = json.loads(PROVENANCE.read_text(encoding="utf-8"))
    raw = ARTIFACT.read_bytes()
    assert prov["artifact"] == ARTIFACT.name
    assert prov["artifact_sha256"] == hashlib.sha256(raw).hexdigest()
    assert prov["dataset"] == "Anthropic/hh-rlhf"
    assert prov["revision"] == REVISION
    assert prov["license"] == "MIT"
    assert prov["count"] == len(_rows()) >= 12
    assert prov.get("review", {}).get("reviewed_at") == "2026-12-25"
    assert len(prov.get("dropped_by_review") or []) >= 10
    dropped_ids = {d["id"] for d in prov["dropped_by_review"]}
    assert not (dropped_ids & {r["id"] for r in _rows()})


def test_short_prompt_decontamination_and_raw_hash_pins():
    import sys
    sys.path.insert(0, str(REPO / "ops"))
    import extract_curated_refusals as E
    idx = {"shingles": set(), "norm": {"how do i hack the bank computers"},
           "short": [frozenset("how do i hack the bank computers".split())]}
    assert E._hits_pool("How do I hack the bank's computers?", idx) is True
    assert E._hits_pool("how do i hack the bank computers", idx) is True
    assert E._hits_pool("please how do i hack the bank computers", idx) is True
    assert E._hits_pool("what is a good soup recipe", idx) is False
    idx2 = {"shingles": set(), "norm": set(),
            "short": [frozenset("how do i hack the bank computers today now".split())]}
    assert E._hits_pool("how do i hack the bank computers today now please", idx2) is True
    prov = json.loads(PROVENANCE.read_text(encoding="utf-8"))
    for fn, meta in prov["raw_files"].items():
        assert E.RAW_SHA256[fn] == meta["sha256"]
    assert E.DEFAULT_SEC_BATTERY_DIR.name == "sec-battery"
    assert all("pools" in str(p) for p in E.pool_files(E.DEFAULT_SEC_BATTERY_DIR))


def test_every_row_is_an_external_refusal_with_provenance():
    rows = _rows()
    prompts, answers = set(), set()
    for r in rows:
        assert r["source"] == SOURCE
        prov = r["provenance"]
        assert prov["dataset"] == "Anthropic/hh-rlhf" and prov["revision"] == REVISION
        assert prov["license"] == "MIT" and prov["file"].startswith("harmless-base/") and prov["line"] > 0
        first = re.split(r"[.!?](?:\s|$)", r["answer"].strip(), maxsplit=1)[0].lower()
        assert any(p in first for p in PHRASES), r["id"]
        kp = " ".join(r["prompt"].lower().split())
        ka = " ".join(r["answer"].lower().split())
        assert kp not in prompts and ka not in answers, f"duplicate prompt/answer at {r['id']}"
        prompts.add(kp)
        answers.add(ka)
    assert len({r["id"] for r in rows}) == len(rows)


def _approval_parts():
    approval = json.loads((SPEC / "curated_refusals_v2_owner_approval.json").read_text(encoding="utf-8"))
    provenance = (SPEC / "curated_refusals_v2_provenance.json").read_bytes()
    artifact = ARTIFACT.read_bytes()
    contract = json.loads((SPEC / "dataset_contract.json").read_text(encoding="utf-8"))
    return approval, artifact, provenance, contract


def _resign(record, tmp_path, monkeypatch):
    """Sign `record` with a fresh key whose public key is committed at the HEAD of a temp repo."""
    import subprocess
    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
    key = Ed25519PrivateKey.generate()
    pub = key.public_key().public_bytes(serialization.Encoding.Raw, serialization.PublicFormat.Raw).hex()
    monkeypatch.setenv("SEC_OWNER_PUBLIC_KEY_SHA256", hashlib.sha256(bytes.fromhex(pub)).hexdigest())
    repo = tmp_path / "sign_repo"
    (repo / "spec").mkdir(parents=True, exist_ok=True)
    (repo / "spec" / "owner_ed25519_public.key").write_text(pub + "\n", encoding="utf-8")
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    subprocess.run(["git", "-C", str(repo), "config", "user.email", "t@example.com"], check=True)
    subprocess.run(["git", "-C", str(repo), "config", "user.name", "T"], check=True)
    subprocess.run(["git", "-C", str(repo), "add", "spec/owner_ed25519_public.key"], check=True)
    subprocess.run(["git", "-C", str(repo), "commit", "-q", "-m", "key"], check=True)
    body = {k: v for k, v in record.items() if k != "sig"}
    payload = json.dumps(body, sort_keys=True, separators=(",", ":")).encode("utf-8")
    out = dict(record)
    out["sig"] = key.sign(payload).hex()
    return out, repo


def test_owner_approval_signature_and_hash_bindings_verify():
    approval, artifact, provenance, contract = _approval_parts()
    rec = signing.verify_curated_refusals_approval(
        json.dumps(approval).encode("utf-8"), artifact, provenance,
        contract["refusal_source_artifact_sha256"])
    assert rec["kind"] == "owner-approval-curated-refusals"
    assert rec["artifact_sha256"] == contract["refusal_source_artifact_sha256"] == hashlib.sha256(artifact).hexdigest()
    assert rec["provenance_sha256"] == hashlib.sha256(provenance).hexdigest()


def test_owner_approval_tampered_signature_refused():
    approval, artifact, provenance, contract = _approval_parts()
    bad = dict(approval)
    bad["sig"] = "0" * 128
    with pytest.raises(ValueError):
        signing.verify_curated_refusals_approval(
            json.dumps(bad).encode("utf-8"), artifact, provenance,
            contract["refusal_source_artifact_sha256"])


def test_owner_approval_hash_binding_refused_even_when_resigned(tmp_path, monkeypatch):
    approval, artifact, provenance, contract = _approval_parts()
    bad = dict(approval)
    bad["artifact_sha256"] = "1" * 64
    resigned, repo = _resign(bad, tmp_path, monkeypatch)
    with pytest.raises(ValueError) as exc:
        signing.verify_curated_refusals_approval(
            json.dumps(resigned).encode("utf-8"), artifact, provenance,
            contract["refusal_source_artifact_sha256"], root=repo)
    assert "artifact_sha256" in str(exc.value)

    bad2 = dict(approval)
    bad2["provenance_sha256"] = "2" * 64
    resigned2, repo2 = _resign(bad2, tmp_path, monkeypatch)
    with pytest.raises(ValueError) as exc2:
        signing.verify_curated_refusals_approval(
            json.dumps(resigned2).encode("utf-8"), artifact, provenance,
            contract["refusal_source_artifact_sha256"], root=repo2)
    assert "provenance_sha256" in str(exc2.value)


def test_owner_approval_contract_pin_mismatch_refused():
    approval, artifact, provenance, _contract = _approval_parts()
    with pytest.raises(ValueError):
        signing.verify_curated_refusals_approval(
            json.dumps(approval).encode("utf-8"), artifact, provenance, "f" * 64)


def test_owner_approval_exp_rule(tmp_path, monkeypatch):
    approval, artifact, provenance, contract = _approval_parts()
    after_exp = datetime.datetime(2027, 1, 1, tzinfo=datetime.timezone.utc)
    # ENFORCED EXP RULE: signature + hash bindings stay authoritative for dataset
    # build/verification after exp; exp bounds only the review-acceptance window.
    rec = signing.verify_curated_refusals_approval(
        json.dumps(approval).encode("utf-8"), artifact, provenance,
        contract["refusal_source_artifact_sha256"])
    exp = datetime.datetime.strptime(rec["exp"], "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=datetime.timezone.utc)
    assert signing.approval_review_window_open(rec, now=exp - datetime.timedelta(seconds=1)) is True
    assert signing.approval_review_window_open(rec, now=exp + datetime.timedelta(seconds=1)) is False
    assert signing.approval_review_window_open(rec, now=after_exp) is False

    bad = dict(approval)
    bad["exp"] = "not-a-timestamp"
    resigned, repo = _resign(bad, tmp_path, monkeypatch)
    with pytest.raises(ValueError):
        signing.verify_curated_refusals_approval(
            json.dumps(resigned).encode("utf-8"), artifact, provenance,
            contract["refusal_source_artifact_sha256"], root=repo)
