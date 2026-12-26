#!/usr/bin/env python3
"""Deterministic spectral knowledge-graph node embeddings (numpy eigh, fixed sign, L2 rows).

Closed-form symmetric eigendecomposition on a fixed-order symmetric normalized adjacency
matrix with explicit canonical eigenvector sign convention -> byte-identical float32 arrays (deterministic .npy + compact manifest)
across separate runs on the same numpy/LAPACK build (no SGD, no random initializations).
"""
import argparse
import hashlib
import html
import json
import math
import re
import os
import pathlib
import tempfile


def _atomic_write(path, data):
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=path.name + ".", dir=str(path.parent))
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def _unpack_triple(t):
    if isinstance(t, dict):
        return str(t["head"]), str(t["rel"]), str(t["tail"])
    h, r, tail = t
    return str(h), str(r), str(tail)


def _validated_weights(config):
    self_w = float(config["self_loop_weight"])
    default_rw = float(config.get("default_relation_weight", 1.0))
    if not math.isfinite(self_w) or self_w <= 0.0:
        raise ValueError(f"self_loop_weight must be finite and > 0, got {self_w}")
    if not math.isfinite(default_rw) or default_rw < 0.0:
        raise ValueError(f"default_relation_weight must be finite and >= 0, got {default_rw}")
    clean_rel = {}
    for k, v in sorted((config.get("relation_weights") or {}).items(), key=lambda kv: str(kv[0])):
        fv = float(v)
        if not math.isfinite(fv) or fv < 0.0:
            raise ValueError(f"relation weight {k}={v} must be finite and >= 0")
        clean_rel[str(k)] = fv
    return self_w, default_rw, clean_rel


def compute_basis_and_evals(triples, node_names, config):
    """Core spectral computation returning (V32, nodes, degrees, meta).

    V32 is float32 [N, effective_dim] with L2-normalized, canonical-sign rows covering COMPLETE
    eigenvalue bands (k_eff >= dim). Fourth return value `meta` is a dict with keys:
    `top_eigenvalues` (list of k_eff float eigenvalues), `effective_dim` (int k_eff >= dim),
    `boundary_gap` (float > 0 when effective_dim < N, else None) and `band_tolerance` (float).
    """
    import numpy as np
    nodes = sorted(node_names.keys())
    n = len(nodes)
    dim = int(config["dim"])
    if n == 0 or not (1 <= dim <= n):
        raise ValueError(f"dim {dim} must satisfy 1 <= dim <= n ({n})")
    self_w, default_rw, rel_weights = _validated_weights(config)
    idx = {nid: i for i, nid in enumerate(nodes)}
    S = np.zeros((n, n), dtype=np.float64)
    for raw_t in triples:
        h, r, tail = _unpack_triple(raw_t)
        if h not in idx or tail not in idx:
            continue
        w = float(rel_weights.get(r, default_rw))
        i, j = idx[h], idx[tail]
        S[i, j] += w
        S[j, i] += w
    S[np.diag_indices(n)] += self_w
    d = S.sum(axis=1)
    degrees = [float(x) for x in d]
    dinv = 1.0 / np.sqrt(d)
    M = dinv[:, None] * S * dinv[None, :]
    band_tol = float(config.get("band_tolerance", 1e-9))
    if not math.isfinite(band_tol) or band_tol <= 0.0:
        raise ValueError(f"band_tolerance must be finite and > 0, got {band_tol}")
    evals, evecs = np.linalg.eigh(M)
    full_order = np.argsort(-evals, kind="stable")
    desc = evals[full_order]
    # Expand cutoff to COMPLETE tied eigenvalue band so selected subspace is unique across LAPACK
    cut = float(desc[dim - 1])
    k_eff = min(n, int(np.sum(desc >= cut - band_tol)))
    chosen = full_order[:k_eff]
    top_evals = [float(desc[k]) for k in range(k_eff)]
    boundary_gap = (float(desc[k_eff - 1] - desc[k_eff]) if k_eff < n else None)
    if boundary_gap is not None and boundary_gap <= 0.0:
        raise ValueError(f"non-positive spectral boundary gap {boundary_gap} after band completion")
    V = evecs[:, chosen].copy()
    for j in range(k_eff):
        col = V[:, j]
        imax = int(np.argmax(np.abs(col)))
        if float(col[imax]) < 0.0:
            V[:, j] *= -1.0
    norms = np.linalg.norm(V, axis=1, keepdims=True)
    zero_rows = np.nonzero(norms[:, 0] < 1e-9)[0].tolist()
    if zero_rows:
        raise ValueError(f"selected spectral basis of effective_dim {k_eff} leaves zero-norm node rows at "
                         f"indices {zero_rows[:10]} (increase dim or adjust relation weights)")
    V = (V / norms).astype(np.float32)
    meta = {"top_eigenvalues": top_evals, "effective_dim": int(k_eff),
            "boundary_gap": boundary_gap, "band_tolerance": band_tol}
    return V, nodes, degrees, meta


def build_embeddings(triples, node_names, config):
    """Return (float32 np.ndarray [N, k_eff] with complete eigenvalue bands, sorted node IDs, degrees)."""
    V, nodes, degrees, _meta = compute_basis_and_evals(triples, node_names, config)
    return V, nodes, degrees

def _license_only_excerpt(text, marker, max_chars):
    """Extract complete license sentences (never whole-page fallback, never mid-word cut).

    Decodes ALL HTML entities via html.unescape FIRST, requires marker (else returns ""),
    stops before DISCLAIMERS, replaces any double quotes with apostrophes, and accumulates
    ONLY complete period-terminated sentences that fit within max_chars.
    """
    t = html.unescape(html.unescape(str(text or "")))
    pos = t.find(marker)
    if pos < 0:
        return ""
    seg = t[pos:].replace('"', "'")
    dpos = seg.find("DISCLAIMERS")
    if dpos >= 0:
        seg = seg[:dpos]
    picked = []
    total = 0
    # regex matches ONLY spans ending in a literal source period -> NEVER fabricates a period
    for m in re.finditer(r"[^.]+\.", seg):
        s = m.group(0).strip()
        if not s or re.search(r"&(?:#\d+|#[xX][0-9a-fA-F]+|[a-zA-Z][a-zA-Z0-9]*);", s):
            continue
        cand_len = total + len(s) + (1 if picked else 0)
        if cand_len > int(max_chars):
            break
        picked.append(s)
        total = cand_len
    return " ".join(picked)


def build_kg_source_dict(triples, node_names, config):
    """Canonical integer-indexed compact graph payload (stdlib-only, deterministic).

    nodes = sorted names; rels = sorted unique relation strings; names aligned to nodes;
    edges = deduplicated sorted [node_idx, rel_idx, node_idx] integer triples.
    """
    nodes = sorted(node_names.keys())
    nidx = {nid: i for i, nid in enumerate(nodes)}
    uniq = set()
    for raw in triples:
        h, r, t = _unpack_triple(raw)
        if h in nidx and t in nidx:
            uniq.add((h, r, t))
    rels = sorted({r for _h, r, _t in uniq})
    ridx = {r: i for i, r in enumerate(rels)}
    edges = sorted({(nidx[h], ridx[r], nidx[t]) for h, r, t in uniq})
    self_w, default_rw, clean_rel = _validated_weights(config)
    band_tol = float(config.get("band_tolerance", 1e-9))
    if not math.isfinite(band_tol) or band_tol <= 0.0:
        raise ValueError("band_tolerance must be finite and > 0")
    clean_cfg = {
        "dim": int(config["dim"]),
        "band_tolerance": band_tol,
        "self_loop_weight": self_w,
        "default_relation_weight": default_rw,
        "relation_weights": clean_rel,
    }
    return {
        "config": clean_cfg,
        "nodes": nodes,
        "rels": rels,
        "names": [str(node_names[nid]) for nid in nodes],
        "edges": [[a, b, c] for a, b, c in edges],
    }


def expand_kg_source(src):
    """Inverse of build_kg_source_dict -> (triples list of tuples, node_names dict, config dict)."""
    nodes = list(src["nodes"])
    rels = list(src["rels"])
    names = list(src["names"])
    if len(nodes) != len(names) or nodes != sorted(nodes):
        raise ValueError("kg_source nodes/names length or ordering invalid")
    node_names = {nid: str(nm) for nid, nm in zip(nodes, names)}
    triples = []
    for row in src["edges"]:
        hi, ri, ti = int(row[0]), int(row[1]), int(row[2])
        if not (0 <= hi < len(nodes) and 0 <= ti < len(nodes) and 0 <= ri < len(rels)):
            raise ValueError("kg_source edge index out of range")
        triples.append((nodes[hi], rels[ri], nodes[ti]))
    return triples, node_names, dict(src["config"])


def serialize_kg_source(src):
    """Deterministic line-oriented JSON text (one edge per line -> clean diff windows, no giant line)."""
    lines = ["{"]
    for key in ("config", "nodes", "rels", "names"):
        lines.append(f"  {json.dumps(key)}: " + json.dumps(src[key], separators=(",", ":"), ensure_ascii=True) + ",")
    lines.append('  "edges": [')
    for i, e in enumerate(src["edges"]):
        comma = "," if i + 1 < len(src["edges"]) else ""
        lines.append("    " + json.dumps(e, separators=(",", ":")) + comma)
    lines.append("  ]")
    lines.append("}")
    return ("\n".join(lines) + "\n").encode("utf-8")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--edges", required=True)
    ap.add_argument("--nodes", required=True)
    ap.add_argument("--config", required=True)
    ap.add_argument("--snapshot-manifest", required=True)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args(argv)

    edges_bytes = pathlib.Path(args.edges).read_bytes()
    names_bytes = pathlib.Path(args.nodes).read_bytes()
    cfg_bytes = pathlib.Path(args.config).read_bytes()
    snap_bytes = pathlib.Path(args.snapshot_manifest).read_bytes()
    raw_triples = [json.loads(l) for l in edges_bytes.decode("utf-8").splitlines() if l.strip()]
    node_names = json.loads(names_bytes.decode("utf-8"))
    cfg_full = json.loads(cfg_bytes.decode("utf-8"))
    snap = json.loads(snap_bytes.decode("utf-8"))

    import numpy as np
    src_dict = build_kg_source_dict(raw_triples, node_names, cfg_full)
    # expand back to exact canonical builder inputs so hashes correspond to exact rebuilt matrix
    triples, names_clean, cfg_clean = expand_kg_source(src_dict)
    V, nodes, _deg, bmeta = compute_basis_and_evals(triples, names_clean, cfg_clean)
    arr_sha = hashlib.sha256(np.asarray(V, dtype=np.float32).tobytes()).hexdigest()
    src_bytes = serialize_kg_source(src_dict)
    _atomic_write(pathlib.Path(args.out_dir) / "kg_source.json", src_bytes)

    terms = snap.get("terms_of_use") or {}
    man = {
        "source_file": "kg_source.json",
        "source_sha256": hashlib.sha256(src_bytes).hexdigest(),
        "embeddings_sha256": arr_sha,
        "shape": [int(V.shape[0]), int(V.shape[1])],
        "dim": int(cfg_clean["dim"]),
        "top_eigenvalues": bmeta["top_eigenvalues"],
        "effective_dim": bmeta["effective_dim"],
        "boundary_gap": bmeta["boundary_gap"],
        "band_tolerance": bmeta["band_tolerance"],
        "builder_script_sha256": hashlib.sha256(pathlib.Path(__file__).read_bytes()).hexdigest(),
        "mitre_sources": {
            "cwe_sha256": snap.get("cwe_sha256"), "capec_sha256": snap.get("capec_sha256"),
            "cwe_url": snap.get("cwe_url"), "capec_url": snap.get("capec_url"),
        },
        "attribution": {
            "notice": ("Copyright The MITRE Corporation. CWE and CAPEC content used under MITRE Terms of Use "
                       "(https://cwe.mitre.org/about/termsofuse.html and https://capec.mitre.org/about/termsofuse.html). "
                       "MITRE copyright designation and non-exclusive royalty-free license terms reproduced per CAPEC copy condition."),
            "capec_terms_excerpt": _license_only_excerpt((terms.get("capec") or {}).get("excerpt", ""), "The MITRE Corporation (MITRE) hereby grants", 700),
            "cwe_terms_excerpt": _license_only_excerpt((terms.get("cwe") or {}).get("excerpt", ""), "CWE\u2122 is free to use", 500),
        },
    }
    man_bytes = (json.dumps(man, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
    _atomic_write(pathlib.Path(args.out_dir) / "kg_embeddings_manifest.json", man_bytes)
    print(json.dumps({"ok": True, "shape": man["shape"], "source_bytes": len(src_bytes),
                      "embeddings_sha256": arr_sha}, ensure_ascii=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
