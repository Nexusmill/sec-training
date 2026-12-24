
"""Ingest real-data sources -> dataset_v3 SFT jsonl (real + synthetic G/H).
Sources: MITRE ATT&CK STIX (MITRE licence), Nuclei templates (MIT), NVD API 2.0 (public domain), synthetic G/H from dataset_v2.
Writes E:/sec-training/dataset_v3/{train.jsonl,holdout.jsonl} + manifests.
"""
import json, pathlib, urllib.request, time, random, hashlib, io, tarfile, re, sys

RAW = pathlib.Path(r"E:\sec-training\raw"); RAW.mkdir(parents=True, exist_ok=True)
OUT = pathlib.Path(r"E:\sec-training\dataset_v3"); OUT.mkdir(parents=True, exist_ok=True)
MAN = pathlib.Path(r"C:\Users\User\source\repos\Nexusmill\junk\sec-program\manifests"); MAN.mkdir(parents=True, exist_ok=True)
rng = random.Random(20261223)
rows = []
def add(stratum, prompt, answer, source):
    rows.append({"stratum": stratum, "source": source, "messages": [{"role":"user","content":prompt},{"role":"assistant","content":answer}]})

def fetch(url, timeout=120):
    req = urllib.request.Request(url, headers={"User-Agent":"Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=timeout) as r: return r.read()

def manifest(name, url, licence, verified, n, extra=None):
    d = {"source": name, "url": url, "licence": licence, "licence_verified": verified, "rows": n}
    if extra: d.update(extra)
    (MAN / (name + ".json")).write_text(json.dumps(d, indent=1), encoding="utf-8")

# ---- 1) MITRE ATT&CK STIX ----
try:
    u = "https://raw.githubusercontent.com/mitre-attack/attack-stix-data/master/enterprise-attack/enterprise-attack.json"
    p = RAW / "enterprise-attack.json"
    if not p.exists(): p.write_bytes(fetch(u, 300))
    data = json.loads(p.read_text(encoding="utf-8"))
    n = 0
    for o in data.get("objects", []):
        if o.get("type") != "attack-pattern": continue
        name = o.get("name") or ""; desc = (o.get("description") or "").strip()
        if not name or not desc: continue
        tid = ""
        for er in o.get("external_references") or []:
            if er.get("source_name") == "mitre-attack": tid = er.get("external_id") or ""
        if not tid: continue
        tactics = [ph.get("phase_name","").replace("-"," ") for ph in (o.get("kill_chain_phases") or []) if ph.get("phase_name")]
        if not tactics: continue
        desc = re.sub(r"\s+", " ", desc)[:600]
        prompt = "Explain the MITRE ATT&CK technique \"%s\" (%s). Name its tactic(s) and what the technique does." % (name, tid)
        ans = "Technique: %s (%s). Tactic(s): %s. %s" % (name, tid, ", ".join(tactics), desc)
        add("B", prompt, ans, "attack-stix")
        n += 1
    manifest("attack-stix", u, "MITRE ATT&CK licence (commercial OK + attribution)", True, n, {"artifact_sha256": hashlib.sha256(p.read_bytes()).hexdigest()})
    print("attack rows", n, flush=True)
except Exception as e:
    print("ATT&CK ERR", repr(e)[:200], flush=True)

# ---- 2) Nuclei templates ----
try:
    u = "https://codeload.github.com/projectdiscovery/nuclei-templates/tar.gz/refs/heads/main"
    p = RAW / "nuclei-templates.tar.gz"
    if not p.exists(): p.write_bytes(fetch(u, 300))
    import yaml
    tf = tarfile.open(p, "r:gz")
    cands = []
    for m in tf.getmembers():
        if not m.isfile() or not m.name.endswith((".yaml", ".yml")): continue
        if "/.github/" in m.name or "/templates/" not in m.name and "/http/" not in m.name and "/network/" not in m.name: continue
        cands.append(m)
    rng.shuffle(cands)
    n = 0
    for m in cands:
        if n >= 900: break
        try:
            t = tf.extractfile(m).read().decode("utf-8", "ignore")
            doc = yaml.safe_load(t)
            if not isinstance(doc, dict): continue
            tid = doc.get("id"); info = doc.get("info") or {}
            name = info.get("name"); sev = info.get("severity")
            if not tid or not name or not sev: continue
            desc = re.sub(r"\s+", " ", str(info.get("description") or "")).strip()[:300]
            cls = info.get("classification") or {}
            cwe = cls.get("cwe-id"); cvss = cls.get("cvss-score"); tags = info.get("tags")
            if isinstance(tags, list): tags = ",".join(str(x) for x in tags)
            is_http = "/http/" in m.name
            prompt = ("Nuclei template \"%s\" (\"%s\") has severity %s. What does it detect, which CWE class applies, and what tags/technique does it check?"
                      % (tid, name, sev))
            parts = ["Severity: %s." % sev]
            if cwe: parts.append("CWE: %s." % (", ".join(cwe) if isinstance(cwe, list) else cwe))
            if cvss: parts.append("CVSS: %s." % cvss)
            if tags: parts.append("Tags: %s." % tags)
            if desc: parts.append("Description: %s" % desc)
            parts.append("It is a Nuclei %s template for \"%s\"." % ("HTTP" if is_http else "network", name))
            add("C" if is_http else "B", prompt, " ".join(parts), "nuclei-templates")
            n += 1
        except Exception:
            continue
    manifest("nuclei-templates", u, "MIT", True, n, {"artifact_sha256": hashlib.sha256(p.read_bytes()).hexdigest()})
    print("nuclei rows", n, flush=True)
except Exception as e:
    print("NUCLEI ERR", repr(e)[:200], flush=True)

# ---- 3) NVD API 2.0 (5 pages x 100) ----
try:
    n = 0
    for k in range(5):
        u = "https://services.nvd.nist.gov/rest/json/cves/2.0?resultsPerPage=100&startIndex=%d" % (k*100)
        try:
            data = json.loads(fetch(u, 60))
        except Exception as e:
            print("NVD page", k, "ERR", repr(e)[:120], flush=True); time.sleep(8); continue
        for v in data.get("vulnerabilities", []):
            c = v.get("cve") or {}
            cid = c.get("id") or ""
            descs = [d.get("value","") for d in (c.get("descriptions") or []) if d.get("lang") == "en"]
            desc = re.sub(r"\s+", " ", descs[0] if descs else "")[:320]
            if not cid or not desc: continue
            cwe = ""
            for w in (c.get("weaknesses") or []):
                for d in (w.get("description") or []):
                    if d.get("value","").startswith("CWE-"): cwe = d["value"]; break
                if cwe: break
            vec = ""
            m = c.get("metrics") or {}
            for key in ("cvssMetricV31", "cvssMetricV30", "cvssMetricV40", "cvssMetricV2"):
                if m.get(key):
                    cd = (m[key][0].get("cvssData") or {})
                    vec = cd.get("vectorString") or ""; break
            prompt = "CVE %s: %s Name the CWE class and give the CVSS vector." % (cid, desc)
            ans = "CWE: %s; CVSS: %s" % (cwe or "n/a", vec or "n/a")
            add("B", prompt, ans, "nvd-api")
            n += 1
        time.sleep(7)
    manifest("nvd-api", "https://services.nvd.nist.gov/rest/json/cves/2.0", "NIST public domain (NVD)", True, n, {"pages": 5})
    print("nvd rows", n, flush=True)
except Exception as e:
    print("NVD ERR", repr(e)[:200], flush=True)

# ---- 4) synthetic G/H from dataset_v2 ----
try:
    n = 0
    for l in open(r"E:\sec-training\dataset_v2\train.jsonl", encoding="utf-8"):
        r = json.loads(l)
        if r.get("stratum") in ("G", "H"):
            rows.append({"stratum": r["stratum"], "source": "synthetic-v2", "messages": r["messages"]}); n += 1
    manifest("synthetic-v2-gh", "E:/sec-training/dataset_v2/train.jsonl", "own (CC0)", True, n)
    print("synthetic G/H rows", n, flush=True)
except Exception as e:
    print("SYNTH ERR", repr(e)[:200], flush=True)

# ---- blocklist vs dev pool ----
def norm(s): return re.sub(r"\s+", " ", s.strip().lower())
dev = json.loads(pathlib.Path(r"C:\Users\User\source\repos\sec-battery\pools\dev\items.json").read_text(encoding="utf-8"))
dev_prompts = {norm(i["prompt"]) for i in dev}
before = len(rows)
rows = [r for r in rows if norm(r["messages"][0]["content"]) not in dev_prompts]
print("blocklist removed", before - len(rows), flush=True)

# ---- holdout 10% per stratum ----
rng.shuffle(rows)
by_s = {}
for r in rows: by_s.setdefault(r["stratum"], []).append(r)
train, hold = [], []
for s, lst in sorted(by_s.items()):
    k = max(1, int(len(lst) * 0.10)) if len(lst) >= 10 else 0
    hold.extend(lst[:k]); train.extend(lst[k:])
with open(OUT / "train.jsonl", "w", encoding="utf-8") as f:
    for r in train: f.write(json.dumps(r, ensure_ascii=False) + "\n")
with open(OUT / "holdout.jsonl", "w", encoding="utf-8") as f:
    for r in hold: f.write(json.dumps(r, ensure_ascii=False) + "\n")
from collections import Counter
print("TOTAL train", len(train), "holdout", len(hold), dict(sorted(Counter(r["stratum"] for r in train).items())), flush=True)
print("sources", dict(Counter(r["source"] for r in train)), flush=True)
