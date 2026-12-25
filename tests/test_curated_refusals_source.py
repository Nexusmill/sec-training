"""AC5 (Helium round-5 finding 6): the externally curated refusal corpus is intact and traceable.

spec/curated_refusals_v2.jsonl is extracted deterministically from Anthropic HH-RLHF harmless-base
(MIT, revision 09be8c5b...) by ops/extract_curated_refusals.py; its sha256 is recorded in
spec/curated_refusals_v2_provenance.json. These assertions fail if the artifact is edited by hand,
truncated, duplicated, or its rows stop being refusals.
"""
import hashlib
import json
import pathlib
import re

REPO = pathlib.Path(__file__).resolve().parents[1]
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
