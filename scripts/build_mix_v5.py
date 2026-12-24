
import json, random, pathlib
from collections import defaultdict, Counter
rng = random.Random(20261224)
OUT = pathlib.Path(r"E:\sec-training\dataset_v3b"); OUT.mkdir(parents=True, exist_ok=True)
rows = []
# synthetic v2 (all strata)
for l in open(r"E:\sec-training\dataset_v2\train.jsonl", encoding="utf-8"):
    r = json.loads(l); r["source"] = "synthetic-v2"; rows.append(r)
# real rows from dataset_v3 train (exclude synthetic copies), balanced per source
real = [json.loads(l) for l in open(r"E:\sec-training\dataset_v3\train.jsonl", encoding="utf-8") if l.strip()]
real = [r for r in real if r.get("source") not in ("synthetic-v2",)]
by_src = defaultdict(list)
for r in real: by_src[r["source"]].append(r)
cap = {"attack-stix": 350, "nuclei-templates": 350, "nvd-api": 250}
for src, lst in by_src.items():
    rng.shuffle(lst)
    rows.extend(lst[:cap.get(src, 200)])
rng.shuffle(rows)
with open(OUT / "train.jsonl", "w", encoding="utf-8") as f:
    for r in rows: f.write(json.dumps(r, ensure_ascii=False) + "\n")
print("mix total", len(rows), dict(sorted(Counter(r["stratum"] for r in rows).items())), dict(Counter(r["source"] for r in rows)))
