"""Round-6 Open/Risks unit tests (T2/T4): extractor pool/raw fail-closed, anchor shape, fingerprint."""
import hashlib
import json
import os
import subprocess
from pathlib import Path
from unittest import mock

import pytest

from ops import pre_train_gate, signing

REPO = Path(__file__).resolve().parents[1]
import sys
if str(REPO / "ops") not in sys.path:
    sys.path.insert(0, str(REPO / "ops"))
import extract_curated_refusals as E


def _write_pool(root: Path, name: str, payload):
    p = root / "pools" / name / "items.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(payload), encoding="utf-8")


def test_pool_shingles_fails_closed_on_non_list_or_empty_pool(tmp_path):
    _write_pool(tmp_path, "test", [{"prompt": "valid prompt text", "answer": "valid answer text"}])
    for bad in ({"items": [{"prompt": "a", "answer": "b"}]}, [], [123], [{"id": "no-fields"}]):
        _write_pool(tmp_path, "dev", bad)
        with pytest.raises(SystemExit):
            E._pool_shingles(tmp_path)


def test_pool_shingles_accepts_valid_pools(tmp_path):
    _write_pool(tmp_path, "dev", [{"prompt": "check service port status", "answer": "ssh open"}])
    _write_pool(tmp_path, "test", [{"prompt": "parse this scan output", "answer": "http open"}])
    idx = E._pool_shingles(tmp_path)
    assert idx["pool_sha256"] and E._hits_pool("parse this scan output", idx)


def _cp(rc, out, err=""):
    return subprocess.CompletedProcess(args=["git"], returncode=rc, stdout=out, stderr=err)


def test_pinned_registry_anchor_rejects_bad_count_or_head():
    bad_heads = [
        {"count": 0, "head": "a" * 64},
        {"count": -1, "head": "a" * 64},
        {"count": "2", "head": "a" * 64},
        {"count": True, "head": "a" * 64},
        {"count": 2, "head": "abc"},
        {"count": 2, "head": ""},
    ]
    for bad in bad_heads:
        with mock.patch("subprocess.run", side_effect=[_cp(0, "deadbeef\n"), _cp(0, json.dumps(bad))]):
            assert pre_train_gate._pinned_registry_anchor() is None


def test_require_out_of_band_fingerprint():
    with mock.patch.dict(os.environ, {}, clear=True):
        with pytest.raises(ValueError):
            signing.require_out_of_band_fingerprint()
    with mock.patch.dict(os.environ, {"SEC_OWNER_PUBLIC_KEY_SHA256": "0" * 64}):
        with pytest.raises(ValueError):
            signing.require_out_of_band_fingerprint()
    head_hex = signing._git_head_public_key_hex(REPO)
    fp = hashlib.sha256(bytes.fromhex(head_hex)).hexdigest()
    with mock.patch.dict(os.environ, {"SEC_OWNER_PUBLIC_KEY_SHA256": fp}):
        assert signing.require_out_of_band_fingerprint() == fp


def test_atomic_write_bytes_replaces_whole_file(tmp_path):
    target = tmp_path / "out.json"
    target.write_text("old", encoding="utf-8")
    E._atomic_write_bytes(target, b'{"new": 1}\n')
    assert target.read_bytes() == b'{"new": 1}\n'
    assert not (tmp_path / "out.json.tmp").exists()


def test_raw_non_object_json_line_raises_systemexit():
    with pytest.raises(SystemExit):
        E._parse_raw_object("[1, 2]\n", "train.jsonl.gz", 4)
    with pytest.raises(SystemExit):
        E._parse_raw_object("{bad json\n", "train.jsonl.gz", 5)
    assert E._parse_raw_object("   \n", "train.jsonl.gz", 6) is None


def test_atomic_write_leaves_no_temp_files(tmp_path):
    target = tmp_path / "out.json"
    E._atomic_write_bytes(target, b"one")
    E._atomic_write_bytes(target, b"two")
    assert target.read_bytes() == b"two"
    assert [p.name for p in tmp_path.iterdir()] == ["out.json"]

def test_rebuilt_dataset_contract_report_and_shares_pass():
    rep = json.loads((REPO / "artifacts" / "dataset_contract_report.json").read_text(encoding="utf-8"))
    assert rep["ok"] is True and rep["reasons"] == []
    sh = rep["checks"]["shares"]["shares"]
    assert abs(sh["E"] - 0.20) <= 0.05
    bc = rep["checks"]["shares"]["b_c_share"]
    assert abs(bc - 0.45) <= 0.05


def test_curated_redecontamination_bound_to_current_pools():
    red = json.loads((REPO / "artifacts" / "refusal_curated_v2_decontamination.json").read_text(encoding="utf-8"))
    sb = REPO.parent / "sec-battery"
    dev_sha = hashlib.sha256((sb / "pools" / "dev" / "items.json").read_bytes()).hexdigest()
    test_sha = hashlib.sha256((sb / "pools" / "test" / "items.json").read_bytes()).hexdigest()
    contract = json.loads((REPO / "spec" / "dataset_contract.json").read_text(encoding="utf-8"))
    assert red["ok"] is True and red["blocking_hits_total"] == 0
    assert red["dev_pool_sha256"] == dev_sha
    assert red["test_pool_sha256"] == test_sha == contract["test_pool_sha256"]

