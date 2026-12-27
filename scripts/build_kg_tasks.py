"""Offline multi-hop KG synthetic task generator (work item kg-graphrag-and-taskgen, t3).

Walks 2-4 hop paths in manifests/kg/kg_source.json (outgoing typed edges only; no
Mitigations edge is ever fabricated), producing novel scenario prompts with a
recorded kg_path and a machine-checkable rubric. Deterministic under --seed,
decontaminated against supplied dev_160/test prompt hashes, and every row carries
template_id, skeleton_sha256 and train_only_template: true. Never outputs dev_160
items. Pure stdlib.
"""
import argparse
import hashlib
import json
import pathlib
import random
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ops.kg_graph_rag import (  # noqa: E402
    ROOT as KG_ROOT,
    _graph,
    compute_sampling_weights,
    cosine_similarity,
    load_config,
    lookup_cwe_graph,
)

TEMPLATE_TEXT = (
    "Security scenario analysis: an application handling {entry_name} exhibits "
    "behavior linked to {src_name}. Tracing the attack chain through "
    "{chain_names}, explain the CWE/CAPEC chain and classify the weaknesses and "
    "attack patterns involved."
)


def _canonical_skeleton(template_text):
    """Canonicalize CWE/CAPEC IDs and {slot} variables to placeholders, then hash."""
    import re
    canon = re.sub(r"(CWE|CAPEC)-\d+", "<ID>", template_text)
    canon = re.sub(r"\{[a-z_]+\}", "<SLOT>", canon)
    return hashlib.sha256(canon.encode("utf-8")).hexdigest()


def _sha256_text(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _sha256_file(path):
    return hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest()


def _load_hashes(path):
    p = pathlib.Path(path)
    text = p.read_text(encoding="utf-8")
    stripped = text.strip()
    is_json_like = str(path).lower().endswith(".json") or stripped.startswith(("[", "{"))
    if is_json_like:
        try:
            parsed = json.loads(text)
        except ValueError as exc:
            raise ValueError(f"malformed decontamination JSON file refused: {path}") from exc
        if not isinstance(parsed, list) or not all(isinstance(x, str) for x in parsed):
            raise ValueError("decontamination JSON must be a list of sha256 hex strings")
        vals = [x.strip().lower() for x in parsed]
    else:
        vals = [ln.strip().lower() for ln in text.splitlines() if ln.strip()]
    out = set()
    for v in vals:
        if len(v) != 64 or any(c not in "0123456789abcdef" for c in v):
            raise ValueError(f"invalid 64-hex sha256 value in decontamination file {path}")
        out.add(v)
    return out




def _walk(rng, graph, cfg, hop_len, weights):
    """Deterministic seeded outgoing-edge walk using sampling weights for seeds."""
    gcfg = cfg["generator"]
    nodes = graph["nodes"]
    out_adj = graph["out_adj"]
    preferred = list(gcfg["preferred_relation_sequence"])
    candidates = [i for i, _ in enumerate(nodes) if out_adj[i]]
    cand_ids = [nodes[i] for i in candidates]
    w_list = [weights[nid] for nid in cand_ids]
    cur = candidates[rng.choices(range(len(candidates)), weights=w_list, k=1)[0]]
    path = []
    for step in range(hop_len):
        avail = sorted(out_adj[cur].keys())
        pref_rel = preferred[step % len(preferred)] if preferred else None
        if pref_rel in avail:
            rel_name = pref_rel
        else:
            rel_name = avail[rng.randrange(len(avail))]
        neighbors = sorted(set(out_adj[cur][rel_name]))
        nxt = neighbors[rng.randrange(len(neighbors))]
        path.append([nodes[cur], rel_name, nodes[nxt]])
        cur = nxt
        if not out_adj[cur] and step < hop_len - 1:
            return None
    return path


def build_tasks(count, seed, config_path=None, decontam_hashes=None, dev_prompts=None):
    """Return a list of exactly `count` task rows (deterministic under seed); fail closed on shortfall."""
    cfg = load_config(config_path)
    gcfg = cfg["generator"]
    min_hops, max_hops = int(gcfg["min_hops"]), int(gcfg["max_hops"])
    if min_hops < 1 or max_hops < min_hops:
        raise ValueError("invalid hop bounds in config")
    if int(count) < 0:
        raise ValueError("--count must be >= 0")
    mult = int(gcfg["max_attempts_multiplier"])
    if mult < 1:
        raise ValueError("generator.max_attempts_multiplier must be >= 1")
    max_attempts = mult * max(int(count), 1)
    graph = _graph(cfg)
    rels_set = set(graph["rels"])
    weights = compute_sampling_weights(config_path=config_path)
    decontam = {str(h).strip().lower() for h in (decontam_hashes or [])}
    dev_prompts = list(dev_prompts or [])
    leak_thresh = float(gcfg["leakage_cosine_threshold"])
    rng = random.Random(seed)
    prefix = str(gcfg["template_id_prefix"])
    skeleton = _canonical_skeleton(TEMPLATE_TEXT)
    rows = []
    seen = set()
    emitted_prompts = set()
    for _attempt in range(max_attempts):
        if len(rows) >= count:
            break
        hop_len = rng.randint(min_hops, max_hops)
        path = _walk(rng, graph, cfg, hop_len, weights)
        if not path or len(path) < min_hops or len(path) > max_hops:
            continue
        assert all(step[1] in rels_set for step in path)
        key = tuple((s[0], s[1], s[2]) for s in path)
        if key in seen:
            continue
        nodes_in_chain = [path[0][0]] + [s[2] for s in path]
        names = [lookup_cwe_graph(nid, config_path=config_path)["name"] for nid in nodes_in_chain]
        chain_names = ", ".join(names)
        prompt = TEMPLATE_TEXT.format(
            entry_name=names[-1], src_name=names[0], chain_names=chain_names
        )
        ph = _sha256_text(prompt)
        if ph in decontam or ph in emitted_prompts:
            continue
        if dev_prompts and any(cosine_similarity(prompt, dp, config_path=config_path) >= leak_thresh for dp in dev_prompts):
            continue
        seen.add(key)
        emitted_prompts.add(ph)
        rel_chain = [s[1] for s in path]
        template_id = "%s_%dhop" % (prefix, hop_len)
        rows.append({
            "id": "taskgen-%s-%d" % (prefix, len(rows)),
            "prompt": prompt,
            "kg_path": path,
            "cwe_capec_chain": nodes_in_chain,
            "rubric": {
                "verifier": "kg_path_chain",
                "required_chain": path,
                "required_relations": rel_chain,
                "required_labels": nodes_in_chain,
            },
            "template_id": template_id,
            "skeleton_sha256": skeleton,
            "train_only_template": True,
        })
    if len(rows) != int(count):
        raise RuntimeError(f"KG task generation exhausted {max_attempts} attempts yielding {len(rows)}/{count} unique decontaminated tasks")
    return rows




def write_outputs(rows, out_path, seed, config_path=None):
    out = pathlib.Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    text = "".join(json.dumps(r, sort_keys=True, ensure_ascii=True) + "\n" for r in rows)
    data = text.encode("utf-8")
    out.write_bytes(data)
    cfg_file = pathlib.Path(config_path) if config_path else KG_ROOT / "config" / "kg_graphrag.json"
    manifest = {
        "jsonl_file": out.name,
        "jsonl_sha256": hashlib.sha256(data).hexdigest(),
        "count": len(rows),
        "seed": seed,
        "config_sha256": _sha256_file(cfg_file),
        "template_ids": sorted({r["template_id"] for r in rows}),
        "train_only_template": True,
    }
    manifest_path = pathlib.Path(str(out) + ".manifest.json")
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return manifest, manifest_path


def main(argv=None):
    parser = argparse.ArgumentParser(description="Build multi-hop KG synthetic tasks.")
    parser.add_argument("--count", type=int, default=10)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=str, default="kg_tasks.jsonl")
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--decontam-hashes", type=str, default=None)
    args = parser.parse_args(argv)
    if args.count < 0:
        parser.error("--count must be >= 0")
    cfg = load_config(args.config)
    decontam_path = args.decontam_hashes or cfg["generator"]["decontamination_hashes_path"]
    hashes = _load_hashes(decontam_path) if decontam_path else set()
    rows = build_tasks(args.count, args.seed, config_path=args.config, decontam_hashes=hashes)
    manifest, _ = write_outputs(rows, args.out, args.seed, config_path=args.config)
    print(json.dumps(manifest, sort_keys=True))
    return 0


def _selftest():
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        tdp = pathlib.Path(td)
        o1, o2 = tdp / "a.jsonl", tdp / "b.jsonl"
        rc1 = main(["--count", "8", "--seed", "7", "--out", str(o1)])
        rc2 = main(["--count", "8", "--seed", "7", "--out", str(o2)])
        assert rc1 == 0 and rc2 == 0
        assert o1.read_bytes() == o2.read_bytes(), "JSONL must be byte-identical for same seed"
        man = json.loads((tdp / "a.jsonl.manifest.json").read_text(encoding="utf-8"))
        assert man["jsonl_sha256"] == hashlib.sha256(o1.read_bytes()).hexdigest()
        assert man["count"] == 8
        cfg = load_config()
        rels_set = set(_graph(cfg)["rels"])
        gcfg = cfg["generator"]
        rows = [json.loads(line) for line in o1.read_text(encoding="utf-8").splitlines()]
        assert len(rows) == 8
        assert len({r["prompt"] for r in rows}) == len(rows), "prompt collision"
        for r in rows:
            kp = r["kg_path"]
            assert int(gcfg["min_hops"]) <= len(kp) <= int(gcfg["max_hops"])
            assert all(isinstance(s, list) and len(s) == 3 and s[1] in rels_set for s in kp)
            assert "Mitigations" not in [s[1] for s in kp]
            assert r["prompt"] and r["rubric"]["required_chain"] == kp
            assert r["template_id"] and len(r["skeleton_sha256"]) == 64
            assert r["train_only_template"] is True
            assert r["skeleton_sha256"] == _canonical_skeleton(TEMPLATE_TEXT)
        # Negative --count must fail, never persist an empty output as success
        try:
            main(["--count", "-1", "--seed", "1", "--out", str(o1)])
            raise AssertionError("negative --count must fail")
        except SystemExit as exc:
            assert exc.code not in (0, None), exc.code
        # Decontamination: supply sha256 of an existing prompt; none emitted may match
        target_hash = _sha256_text(rows[0]["prompt"])
        hf = tdp / "hashes.json"
        hf.write_text(json.dumps([target_hash]), encoding="utf-8")
        o3 = tdp / "c.jsonl"
        main(["--count", "8", "--seed", "7", "--out", str(o3), "--decontam-hashes", str(hf)])
        r3 = [json.loads(line) for line in o3.read_text(encoding="utf-8").splitlines()]
        assert all(_sha256_text(r["prompt"]) != target_hash for r in r3)
        assert _sha256_text(rows[0]["prompt"]) not in { _sha256_text(r["prompt"]) for r in r3 }
        # Cosine helper reachable and functional for leakage checks
        assert cosine_similarity("abc def", "abc def") > 0.99
        out = {"selftest": "ok", "count": len(rows), "decontam_filtered": True, "skeleton_sha256": rows[0]["skeleton_sha256"][:12]}
    print(json.dumps(out))
    return 0


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        sys.exit(_selftest())
    sys.exit(main())
