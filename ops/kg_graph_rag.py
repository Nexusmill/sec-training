"""Deterministic inference-time CWE/CAPEC KG lookup and balanced sampling weights.

Uses ONLY the existing manifests/kg/kg_source.json (nodes, rels, names, edges).
Relations come strictly from `rels` (ChildOf, CanPrecede, related_CAPEC, StartsWith,
etc.); no Mitigations edge is ever fabricated. MITRE mitigation text is exposed
only when an optional license-cleared mitigation JSON pack is configured AND its
sha256 matches the pinned hash in config/kg_graphrag.json; otherwise it is None.

Sampling returns WEIGHTS only (inverse to KG neighborhood/hub frequency, bounded
by config floor/ceiling) - never a sequential KG-order training bucket order.
Pure stdlib; no sklearn.
"""
import hashlib
import json
import math
import pathlib
import random
import re
import time

ROOT = pathlib.Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = ROOT / "config" / "kg_graphrag.json"
_ID_RE = re.compile(r"^(CWE|CAPEC)-\d+$")

_CONFIG_CACHE = {}
_GRAPH_CACHE = {}
_MITIGATION_CACHE = {}


def load_config(config_path=None):
    p = pathlib.Path(config_path) if config_path else DEFAULT_CONFIG_PATH
    p = p.resolve()
    key = str(p)
    data = json.loads(p.read_text(encoding="utf-8"))
    _CONFIG_CACHE[key] = data
    return data


def _graph(config):
    kg_rel = config["lookup"]["kg_source_path"]
    kg_path = pathlib.Path(kg_rel)
    if not kg_path.is_absolute():
        kg_path = ROOT / kg_path
    kg_path = kg_path.resolve()
    mtime = kg_path.stat().st_mtime_ns
    key = (str(kg_path), mtime)
    cached = _GRAPH_CACHE.get(key)
    if cached is not None:
        return cached
    raw = json.loads(kg_path.read_text(encoding="utf-8"))
    nodes = list(raw["nodes"])
    rels = list(raw["rels"])
    names = list(raw["names"])
    id_to_idx = {nid: i for i, nid in enumerate(nodes)}
    out_adj = {i: {} for i in range(len(nodes))}
    in_adj = {i: {} for i in range(len(nodes))}
    degrees = [0] * len(nodes)
    for a, b, c in raw["edges"]:
        rel_name = rels[b]
        out_adj[a].setdefault(rel_name, []).append(c)
        in_adj[c].setdefault(rel_name, []).append(a)
        degrees[a] += 1
        degrees[c] += 1
    graph = {
        "nodes": nodes,
        "names": names,
        "rels": rels,
        "id_to_idx": id_to_idx,
        "out_adj": out_adj,
        "in_adj": in_adj,
        "degrees": degrees,
    }
    _GRAPH_CACHE.clear()
    _GRAPH_CACHE[key] = graph
    return graph


def _node_kind(node_id):
    m = _ID_RE.match(node_id)
    if not m:
        return "unknown"
    return m.group(1)


def get_mitigation_text(node_id, config=None, config_path=None):
    """Return mitigation text from a hash-pinned pack, else None. Never invented."""
    if config is None:
        config = load_config(config_path)
    pack = config.get("lookup", {}).get("mitigation_pack") or {}
    path = pack.get("path")
    expected_sha = pack.get("sha256")
    if not path or not expected_sha:
        return None
    p = pathlib.Path(path)
    if not p.is_absolute():
        p = ROOT / p
    try:
        data_bytes = p.read_bytes()
    except OSError:
        return None
    if hashlib.sha256(data_bytes).hexdigest() != expected_sha:
        return None
    cache_key = (str(p), expected_sha)
    if cache_key not in _MITIGATION_CACHE:
        try:
            parsed = json.loads(data_bytes.decode("utf-8"))
        except (ValueError, UnicodeDecodeError):
            return None
        if isinstance(parsed, dict) and isinstance(parsed.get("mitigations"), dict):
            parsed = parsed["mitigations"]
        _MITIGATION_CACHE[cache_key] = parsed if isinstance(parsed, dict) else {}
    text = _MITIGATION_CACHE[cache_key].get(node_id)
    return text if isinstance(text, str) and text else None


def _not_found(node_id):
    return {
        "id": node_id if isinstance(node_id, str) else "",
        "name": "",
        "found": False,
        "relations": {},
        "node_kind": _node_kind(node_id) if isinstance(node_id, str) else "unknown",
        "mitigation_text": None,
    }


def lookup_cwe_graph(id, config_path=None):
    """Return {id, name, found, relations: {rel: [{id, name, ...}]}, node_kind, mitigation_text}.

    Never raises on a str ID value (unknown/malformed IDs under a valid graph return found=False).
    Operational config/KG load or parse failures PROPAGATE (never disguised as an unknown ID).
    """
    if not isinstance(id, str):
        return _not_found("")
    nid = id.strip()
    config = load_config(config_path)
    graph = _graph(config)
    kind = _node_kind(nid)
    idx = graph["id_to_idx"].get(nid)
    if idx is None or kind == "unknown":
        return _not_found(nid)
    nodes, names, rels = graph["nodes"], graph["names"], graph["rels"]
    relations = {}
    for rel_name in sorted(set(list(graph["out_adj"][idx].keys()) + list(graph["in_adj"][idx].keys()))):
        entries = []
        for j in sorted(set(graph["out_adj"][idx].get(rel_name, []))):
            entries.append({"id": nodes[j], "name": names[j], "direction": "out"})
        for j in sorted(set(graph["in_adj"][idx].get(rel_name, []))):
            entries.append({"id": nodes[j], "name": names[j], "direction": "in"})
        if entries:
            relations[rel_name] = entries
    return {
        "id": nid,
        "name": names[idx],
        "found": True,
        "relations": relations,
        "node_kind": kind,
        "mitigation_text": get_mitigation_text(nid, config=config),
    }




def compute_sampling_weights(node_ids=None, config_path=None):
    """Balanced sampling WEIGHTS only, inversely proportional to KG neighborhood frequency.

    Returns dict {node_id: float_weight} clamped to [sampler.floor, sampler.ceiling].
    Never returns a sequence/order of buckets.
    """
    config = load_config(config_path)
    sc = config["sampler"]
    floor, ceiling = float(sc["floor"]), float(sc["ceiling"])
    min_freq = max(float(sc["min_hub_frequency"]), 1.0)
    graph = _graph(config)
    nodes, degrees = graph["nodes"], graph["degrees"]
    wanted_ids = set(node_ids) if node_ids is not None else None
    ids = [n for n in nodes if wanted_ids is None or n in wanted_ids]
    freqs = [max(float(degrees[graph["id_to_idx"][n]]), min_freq) for n in ids]
    mean_freq = sum(freqs) / len(freqs) if freqs else 1.0
    weights = {}
    for nid, f in zip(ids, freqs):
        w = mean_freq / f
        if w < floor:
            w = floor
        elif w > ceiling:
            w = ceiling
        weights[nid] = float(w)
    return weights


def tokenize(text, config=None, config_path=None):
    if config is None:
        config = load_config(config_path)
    cc = config["cosine"]
    if cc.get("lowercase", True):
        text = text.lower()
    pattern = cc["token_pattern"]
    tokens = re.findall(pattern, text)
    n = int(cc.get("ngram_n", 1))
    if n <= 1:
        return tokens
    if len(tokens) < n:
        return tokens
    return [" ".join(tokens[i:i + n]) for i in range(len(tokens) - n + 1)]


def _tf(tokens):
    vec = {}
    for t in tokens:
        vec[t] = vec.get(t, 0.0) + 1.0
    return vec


def cosine_similarity(a, b, config_path=None):
    """Pure-python token-vector cosine similarity in [0.0, 1.0] for leakage checks."""
    if not isinstance(a, str) or not isinstance(b, str):
        return 0.0
    config = load_config(config_path)
    va, vb = _tf(tokenize(a, config)), _tf(tokenize(b, config))
    if not va or not vb:
        return 0.0
    dot = sum(v * vb.get(k, 0.0) for k, v in va.items())
    na = math.sqrt(sum(v * v for v in va.values()))
    nb = math.sqrt(sum(v * v for v in vb.values()))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return dot / (na * nb)


def _selftest():
    cfg = load_config()
    budget_ms = float(cfg["lookup"]["timing_budget_ms"])
    res = lookup_cwe_graph("CWE-79")
    assert res["found"] is True and res["name"], res
    assert "Mitigations" not in res["relations"]
    assert set(res["relations"]).issubset(set(_graph(cfg)["rels"]))
    for bad in ("CWE-999999", "not-an-id", ""):
        r = lookup_cwe_graph(bad)
        assert r["found"] is False and r["relations"] == {}, (bad, r)
    assert lookup_cwe_graph("CWE-79") == lookup_cwe_graph("CWE-79")
    assert res["mitigation_text"] is None
    lookup_cwe_graph("CWE-79")  # warm
    rng = random.Random(0)
    sample_ids = ["CWE-79", "CWE-89", "CWE-78", "CWE-119"] * 20
    times = []
    for sid in sample_ids:
        t0 = time.perf_counter()
        lookup_cwe_graph(sid)
        times.append((time.perf_counter() - t0) * 1000.0)
    times.sort()
    p95 = times[int(0.95 * (len(times) - 1))]
    assert p95 < budget_ms, (p95, budget_ms)
    w = compute_sampling_weights()
    sc = cfg["sampler"]
    assert all(sc["floor"] - 1e-12 <= v <= sc["ceiling"] + 1e-12 for v in w.values())
    assert isinstance(w, dict)
    assert abs(cosine_similarity("Buffer Overflow via Heap", "buffer overflow via heap") - 1.0) < 1e-9
    assert cosine_similarity("alpha beta", "gamma delta") == 0.0
    # Sampler weights inverse to degree/hub frequency (rare not drowned by hub)
    g = _graph(cfg)
    deg = {nid: g["degrees"][g["id_to_idx"][nid]] for nid in w}
    rare = min(deg, key=lambda n: deg[n])
    hub = max(deg, key=lambda n: deg[n])
    assert w[rare] >= w[hub], (rare, w[rare], hub, w[hub])
    # Mitigation pack: None by default; populated when hash-pinned; None on mismatch
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        tdp = pathlib.Path(td)
        pack_file = tdp / "pack.json"
        pack_file.write_text(json.dumps({"CWE-79": "Use input validation and parameter binding."}), encoding="utf-8")
        pack_sha = hashlib.sha256(pack_file.read_bytes()).hexdigest()
        base_cfg = json.loads(DEFAULT_CONFIG_PATH.read_text(encoding="utf-8"))
        for label, sha, want in (
            ("null-path", None, False),
            ("pinned", pack_sha, True),
            ("mismatch", "0" * 64, False),
        ):
            c = json.loads(json.dumps(base_cfg))
            if label == "null-path":
                c["lookup"]["mitigation_pack"] = {"path": None, "sha256": None}
            else:
                c["lookup"]["mitigation_pack"] = {"path": str(pack_file), "sha256": sha}
            cp = tdp / ("cfg_" + label + ".json")
            cp.write_text(json.dumps(c), encoding="utf-8")
            got = lookup_cwe_graph("CWE-79", config_path=str(cp))["mitigation_text"]
            assert (got is not None) is want, (label, got)
            if want:
                assert "input validation" in got
    print(json.dumps({"selftest": "ok", "p95_ms": round(p95, 4), "budget_ms": budget_ms}))
    return 0


if __name__ == "__main__":
    import sys
    if "--selftest" in sys.argv:
        sys.exit(_selftest())
    raise SystemExit("usage: python -m ops.kg_graph_rag --selftest")
