"""Deterministic KG-curriculum ordering and training-only KG alignment loss helpers.

Pure curriculum functions use stdlib math/random only so tests run in minimal CI without
numpy or torch. Torch is imported lazily inside the tensor loss helpers used by the GPU trainer.
All graph tensors/vectors stay OUTSIDE the model's parameter/buffer tree, so exported
adapters and merged GGUF checkpoints are standard self-contained transformers.
"""
import json
import math
import random
import re

_ID_RE = re.compile(r"\b(CWE|CAPEC)-(\d+)\b", re.I)
_WORD_RE = re.compile(r"[a-z0-9]{4,}")


def _mean_vec(vecs):
    if not vecs:
        return []
    n = len(vecs)
    d = len(vecs[0])
    return [math.fsum(v[j] for v in vecs) / n for j in range(d)]


def _unit(v):
    n = math.sqrt(math.fsum(x * x for x in v))
    return [x / n for x in v] if n > 1e-12 else list(v)


def _cos(a, b):
    na = math.sqrt(math.fsum(x * x for x in a))
    nb = math.sqrt(math.fsum(x * x for x in b))
    if na <= 1e-12 or nb <= 1e-12:
        return 0.0
    return math.fsum(x * y for x, y in zip(a, b)) / (na * nb)


def _row_vec(embeddings, i):
    return [float(x) for x in embeddings[i]]


def row_anchors_and_scores(rows, nodes, embeddings, node_names, hub_count, node_degrees=None):
    """Return (anchors_per_row, difficulty_scores) for each training row.

    Exact CWE-/CAPEC- IDs present in nodes win (deduplicated, numeric-sorted); otherwise
    shared >=4-char tokens with node names (ties by smallest node ID); zero-overlap rows
    anchor on the highest-degree node (or first node). Difficulty score is cosine to the
    hub-core vector (mean of L2-normalized hub embeddings, then normalized).
    """
    if not nodes:
        raise ValueError("nodes must be non-empty")
    idx_of = {nid: i for i, nid in enumerate(nodes)}
    hub_count = max(1, min(int(hub_count), len(nodes)))
    if node_degrees is not None:
        hub_ids = sorted(range(len(nodes)), key=lambda i: (-float(node_degrees[i]), nodes[i]))[:hub_count]
    else:
        hub_ids = list(range(hub_count))
    hub_vecs = [_unit(_row_vec(embeddings, i)) for i in hub_ids]
    hub_core = _unit(_mean_vec(hub_vecs))
    # fallback hub anchor = top degree node when degrees supplied
    fallback_nid = (nodes[sorted(range(len(nodes)), key=lambda i: (-float(node_degrees[i]), nodes[i]))[0]]
                    if node_degrees is not None else nodes[0])
    # precompute lowercase word sets for names once
    name_words = {nid: set(_WORD_RE.findall(str(node_names.get(nid, "")).lower())) for nid in nodes}

    anchors_all, scores = [], []
    for r in rows:
        text = " ".join(str(m.get("content", "")) for m in r.get("messages", []) if isinstance(m, dict))
        found = set()
        for m in _ID_RE.finditer(text):
            nid = f"{m.group(1).upper()}-{int(m.group(2))}"
            if nid in idx_of:
                found.add(nid)
        if found:
            anchors = sorted(found, key=lambda s: (int(s.split("-")[1]), s))
        else:
            words = set(_WORD_RE.findall(text.lower()))
            scored = sorted(((len(words & name_words[nid]), nid) for nid in nodes),
                            key=lambda kv: (-kv[0], kv[1]))
            anchors = [scored[0][1] if scored[0][0] > 0 else fallback_nid]
        avec = _unit(_mean_vec([_row_vec(embeddings, idx_of[a]) for a in anchors]))
        anchors_all.append(anchors)
        scores.append(_cos(avec, hub_core))
    return anchors_all, scores


def order_from_scores(scores, epoch, seed, buckets):
    """Deterministic permutation: sorted by (-score, index), partitioned into contiguous
    buckets in sorted order, shuffled ONLY within each bucket (buckets==1 = pure sort)."""
    if isinstance(buckets, bool) or not isinstance(buckets, int) or buckets < 1:
        raise ValueError("buckets must be a positive integer")
    base = sorted(range(len(scores)), key=lambda i: (-float(scores[i]), i))
    if buckets == 1 or not base:
        return base
    n = len(base)
    eff_b = min(buckets, n)
    q, rem = divmod(n, eff_b)
    sizes = [q + (1 if k < rem else 0) for k in range(eff_b)]
    out = []
    start = 0
    nonempty_bi = 0
    for s in sizes:
        chunk = base[start:start + s]
        start += s
        if chunk:
            random.Random(int(seed) * 1000 + int(epoch) + nonempty_bi * 100000).shuffle(chunk)
            out.extend(chunk)
            nonempty_bi += 1
    return out


def order_for_epoch(hp, scores, epoch):
    if hp.get("curriculum", "random") != "kg":
        raise ValueError("order_for_epoch is for curriculum='kg' only")
    return order_from_scores(scores, epoch, int(hp.get("seed", 0)), int(hp.get("curriculum_buckets", 4)))


def target_vectors_for_rows(anchors, nodes, node_names, token_id_lookup, embed_rows):
    """Mean of detached base token-embedding rows for each row's canonical anchor strings."""
    import torch
    H = int(embed_rows.shape[1])
    out_vecs = []
    for row_anc in anchors:
        per_node = []
        for nid in row_anc:
            text = nid + " " + str(node_names.get(nid, ""))
            ids = list(token_id_lookup(text) or [])
            if ids:
                per_node.append(embed_rows[ids].float().mean(dim=0))
        if per_node:
            v = torch.stack(per_node, dim=0).mean(dim=0)
        else:
            v = torch.zeros(H, dtype=torch.float32)
        out_vecs.append(v)
    return torch.stack(out_vecs, dim=0)


def kg_alignment_loss(hidden_last, labels, target_vectors, weights):
    """Weighted mean of (1 - cosine(answer_mean_hidden, target_vec)) over anchored rows.

    Computes in float32 for bf16-model stability; target_vectors/weights moved to hidden device.
    Zero total applicable weight returns graph-connected 0.0.
    """
    import torch
    h32 = hidden_last.float()
    t32 = target_vectors.to(device=h32.device, dtype=torch.float32)
    w32 = weights.to(device=h32.device, dtype=torch.float32)
    acc = torch.zeros((), dtype=torch.float32, device=h32.device)
    denom = torch.zeros((), dtype=torch.float32, device=h32.device)
    for b in range(h32.shape[0]):
        mask = labels[b] != -100
        wb = w32[b]
        if float(wb) > 0.0 and bool(mask.any()):
            hb = h32[b][mask].mean(dim=0)
            tb = t32[b]
            sim = (torch.nn.functional.normalize(hb, dim=0) * torch.nn.functional.normalize(tb, dim=0)).sum()
            acc = acc + wb * (1.0 - sim)
            denom = denom + wb
    if float(denom.detach().item()) == 0.0:
        return hidden_last.sum().float() * 0.0
    return acc / denom


def verify_and_load_embeddings(manifest_path, expected_manifest_sha256, builder_path=None):
    """Single uniform verification path on EVERY machine (no platform/numpy branch):
    1. exact manifest file sha256 == expected_manifest_sha256;
    2. bare sibling source_file + exact source_sha256 (binds graph and builder config);
    3. exact builder_script_sha256 of executing build_kg_embeddings.py BEFORE calling it;
    4. deterministic compute via compute_basis_and_evals -> shape, finiteness, unit row norms
       within 1e-4, and eigenvalue spectrum match via np.allclose(rtol=1e-8, atol=1e-9) against
       man['top_eigenvalues'] (eigenvalues are invariant to rotations in repeated-eigenvalue
       subspaces, so BLAS/LAPACK-only basis rotations pass while wrong builder outputs fail).
    embeddings_sha256 in manifest is provenance-only, never a cross-LAPACK byte refusal gate.
    """
    import hashlib
    import pathlib
    import numpy as np
    mbytes = pathlib.Path(manifest_path).read_bytes()
    if hashlib.sha256(mbytes).hexdigest() != str(expected_manifest_sha256):
        raise ValueError("kg_manifest sha256 mismatch vs kg_manifest_sha256 hyperparam")
    man = json.loads(mbytes.decode("utf-8"))
    sfile = man.get("source_file")
    if not isinstance(sfile, str) or pathlib.Path(sfile).name != sfile or sfile in ("", ".", ".."):
        raise ValueError("kg manifest source_file must be a bare filename (no directory traversal)")
    src_p = pathlib.Path(manifest_path).resolve().parent / sfile
    try:
        sbytes = src_p.read_bytes()
    except OSError as exc:
        raise ValueError(f"kg source graph unreadable at {src_p}: {exc}") from exc
    if hashlib.sha256(sbytes).hexdigest() != man["source_sha256"]:
        raise ValueError("kg source graph sha256 mismatch vs manifest source_sha256")
    # locate executing builder module file (or explicit override for tests) and pin its sha BEFORE running
    try:
        from ops import build_kg_embeddings as be_mod
    except ImportError:
        import build_kg_embeddings as be_mod
    bpath = pathlib.Path(builder_path) if builder_path is not None else pathlib.Path(be_mod.__file__).resolve()
    if hashlib.sha256(bpath.read_bytes()).hexdigest() != man.get("builder_script_sha256"):
        raise ValueError("executing build_kg_embeddings.py sha256 mismatch vs manifest (stale/mixed builder)")
    src = json.loads(sbytes.decode("utf-8"))
    triples, node_names, cfg = be_mod.expand_kg_source(src)
    V, nodes, degrees, bmeta = be_mod.compute_basis_and_evals(triples, node_names, cfg)
    V32 = np.asarray(V, dtype=np.float32)
    if tuple(int(x) for x in V32.shape) != tuple(int(x) for x in man["shape"]):
        raise ValueError("rebuilt kg embeddings shape mismatch vs manifest")
    norms = np.linalg.norm(V32.astype(np.float64), axis=1)
    if not bool(np.isfinite(V32).all()) or not bool(np.all(np.abs(norms - 1.0) < 1e-4)):
        raise ValueError("kg embeddings failed finiteness/unit-norm invariant")
    if int(bmeta["effective_dim"]) != int(man["effective_dim"]):
        raise ValueError("kg effective_dim mismatch vs manifest")
    bg_c, bg_m = bmeta["boundary_gap"], man.get("boundary_gap")
    if bg_c is None or bg_m is None:
        if bg_c is not bg_m:
            raise ValueError("kg boundary_gap null mismatch vs manifest")
    elif (not np.isfinite(float(bg_c)) or not np.isfinite(float(bg_m))
          or abs(float(bg_c) - float(bg_m)) >= 1e-7 or float(bg_c) <= 0.0):
        raise ValueError("kg spectral boundary gap mismatch vs manifest (cutoff band not uniquely bounded)")
    ev_c = np.asarray(bmeta["top_eigenvalues"], dtype=np.float64)
    ev_m = np.asarray(man["top_eigenvalues"], dtype=np.float64) if isinstance(man.get("top_eigenvalues"), list) else None
    if (ev_m is None or ev_c.ndim != 1 or ev_m.ndim != 1 or ev_c.shape != ev_m.shape
            or ev_c.size != int(man["effective_dim"])
            or not bool(np.isfinite(ev_m).all())
            or not np.allclose(ev_c, ev_m, rtol=1e-8, atol=1e-9)):
        raise ValueError("kg eigenvalue spectrum mismatch vs manifest (basis-invariant integrity refusal)")
    info = dict(man, nodes=nodes, node_names=node_names, node_degrees=degrees)
    return info, V32
