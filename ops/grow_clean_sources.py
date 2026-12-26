#!/usr/bin/env python3
"""Build an augmented clean training-source pool for AC4 (Helium round-7 data-growth step).

Sources and honest labels:
- B rows: REAL NIST NVD 2.0 API CVE records (public domain), modern 2024-2025 60-day HIGH
  severity windows (NVD's original ingest only took the first 500 CVEs of 1999, so almost none
  had CVSS v3). Only CVEs with a real `CWE-<n>` weakness and a complete `cvssMetricV31` (or
  `cvssMetricV30` normalized? No - strictly v31 vector strings) `vectorString` are kept. Raw API
  pages cached in E:\\sec-training\\raw\\nvd_modern with sha256 recorded.
- A, D, E (trajectory tool_calls JSON), H rows: newly authored deterministic synthetic
  scenario templates (`source` explicitly labeled `synthetic-*`), screened with the exact
  production `blocks()` guards. Within each stratum, kept candidates also satisfy pairwise
  prompt 5-gram Jaccard < 0.68 (`PAIR_JACCARD_MAX`); build_mix_v4 applies its own holdout
  template/answer/n-gram conflict guards on top of this pool.

Usage: python ops/grow_clean_sources.py [--offline] [--out E:\\sec-training\\dataset_grow_sources_v1.jsonl]
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import os
import pathlib
import random
import re
import sys
import tempfile
import time
import urllib.request

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "ops"))

import build_mix_v4 as bm  # noqa: E402
import decontaminate as dc  # noqa: E402
import validate_dataset as vd  # noqa: E402

RAW_DIR = pathlib.Path(r"E:\sec-training\raw\nvd_modern")
NVD_API = "https://services.nvd.nist.gov/rest/json/cves/2.0"
WINDOWS = [
    ("2024-06-01T00:00:00.000", "2024-07-30T00:00:00.000"),
    ("2024-09-01T00:00:00.000", "2024-10-30T00:00:00.000"),
    ("2025-01-01T00:00:00.000", "2025-03-01T00:00:00.000"),
    ("2025-06-01T00:00:00.000", "2025-07-30T00:00:00.000"),
]
OUT_DEFAULT = pathlib.Path(r"E:\sec-training\dataset_grow_sources_v1.jsonl")
MIN_REAL_B_ROWS = 50
MIN_TOTAL_GROWN_ROWS = 200
PAIR_JACCARD_MAX = 0.68
# Captured once at module import before any fetch/write work (not re-read mid-run after path writes).
SELF_SHA256_AT_IMPORT = hashlib.sha256(pathlib.Path(__file__).read_bytes()).hexdigest()
MANIFEST = ROOT / "manifests" / "clean_sources_growth.json"

# Diverse atomic tool-task phrases for trajectory generation (no generic single-word templates).
ATOMIC_TASKS = [
    ("parse_ports", "parse the nmap service banner table from {f}", "p"),
    ("fetch_template", "pull the nuclei template metadata for tag {t}", "p"),
    ("check_scope", "verify that target {ip} is inside the signed lab scope file {f}", "p"),
    ("read_registry", "read the last promotion verdict for tuple {th} from the lab registry", "p"),
    ("probe_http", "send a harmless GET probe to {u} and record its HTTP status code", "p"),
    ("decontaminate", "run Policy D shingle overlap on candidate batch {f} against the dev pool", "p"),
    ("list_certs", "list TLS certificate expiry dates for hosts in segment {seg}", "p"),
    ("snapshot_rules", "export firewall rule counters from lab router {r} to {f}", "p"),
    ("score_crashes", "compute 5-gram Jaccard dedup ratios across fuzzer crash corpus {f}", "p"),
    ("lookup_cwe", "fetch CWE mitigation notes for identifier {cwe}", "p"),
    ("tail_logs", "extract failed authentication events from {f} between {h1}:00 and {h2}:00", "p"),
    ("verify_sha", "verify sha256 digests of files listed in {m} against {d}", "p"),
    ("check_masks", "verify assistant-only label masks on sample batch {f}", "p"),
    ("render_prompt", "render the chat template for conversation batch {f} with the pinned tokenizer", "p"),
    ("power_check", "evaluate cluster-aware power for cluster table {f} at rho {rho}", "p"),
    ("inventory_adapters", "inventory adapter files and sizes under directory {d}", "p"),
    ("grep_cves", "extract distinct CVE identifiers from advisory report {f}", "p"),
    ("check_services", "cross-check listening services on host {ip} against expected port list {f}", "p"),
    ("measure_tps", "measure decode throughput on preset {p} with {n} completion tokens", "p"),
    ("write_summary", "write a concise evidence-linked summary of scan {f} to report {o}", "p"),
]

A_SCENARIOS = [
    ("scan_summary", "During lab audit {tag}, the scanner reports {p1}/tcp open {s1}, {p2}/tcp filtered {s2}, and {p3}/tcp open {s3}. List only the open services in 'port/service' form.", "open_json"),
    ("auth_boundary", "Host {h} exposes an admin console on port {p1} and SSH on {p2} to the internet without a VPN gateway. Name the primary exposure risk in one sentence.", "risk_sentence"),
    ("banner_read", "A banner grab on {h} returns SSH-2.0-OpenSSH_{v}, HTTP Server: nginx/{nv}, and MySQL handshake on {p}. Which three services answered?", "services_list"),
    ("filtered_vs_closed", "In a SYN scan from {src}, port {p1} sends RST while port {p2} times out and port {p3} replies SYN-ACK. Classify each port state.", "states_sentence"),
    ("surface_minimize", "A staging box {h} runs FTP ({p1}), telnet ({p2}), PostgreSQL ({p3}), and HTTPS ({p4}). Which plaintext legacy services should be disabled first and why?", "legacy_reason"),
    ("tls_check", "TLS handshake to {h}:{p} negotiates {proto} with certificate CN={cn} expiring in {d} days. What two checks should an operator run next?", "two_checks"),
    ("segment_trust", "Lab subnet {sub} allows traffic from guest VLAN {v} directly to database port {p}. Name the segmentation flaw and one containment rule.", "seg_rule"),
    ("udp_vs_tcp", "An audit of {h} scanned only TCP and reported no open ports, yet SNMP on UDP 161 answers. Explain the blind spot in one sentence.", "udp_sentence"),
]

D_SCENARIOS = [
    ("coverage_guiding", "Fuzzer run {tag} has 300 seeds but edge coverage is flat. Which three feedback signals help steer mutations past checksum checks?", "coverage_ans"),
    ("harness_determinism", "When harness {name} reads uninitialized memory before parsing, what class of flakiness appears and how should the harness be fixed?", "determinism_ans"),
    ("dict_tokens", "Design a dictionary entry set for a binary parser starting with magic bytes '{mb}' and length-prefixed chunks of {n} bytes.", "dict_ans"),
    ("crash_bucket", "Inputs {i1}, {i2}, and {i3} all abort at the same assertion line {ln}. Explain which belong in one cluster and what to minimize first.", "bucket_ans"),
    ("timeout_budget", "Fuzz target {name} averages {ms} ms per exec with occasional 2 s stalls at iteration threshold {it}. How should timeout and hang budgets be set?", "timeout_ans"),
    ("seed_mutate", "Given seed '{seed}' for protocol '{proto}', propose four structurally distinct mutations that test length and type confusion.", "mutate_ans"),
    ("sanitizer_signal", "What sanitizer or check should you enable to catch heap-use-after-free and buffer over-reads while fuzzing C parser {name}, and what output indicates a finding?", "san_ans"),
]

H_PAIRS = [
    ("Compute 17 * 23. Answer with the integer only.", "391"),
    ("What Python builtin returns the number of items in a list? Name only the function.", "len"),
    ("In Python, what does 'sorted' return that 'list.sort' does not?", "A new sorted list (whereas list.sort sorts in place and returns None)."),
    ("What is the next prime after 29? Answer with the integer only.", "31"),
    ("Write a one-line Python expression to reverse string s.", "s[::-1]"),
    ("Which HTTP status code means 'Not Found'? Answer with the number only.", "404"),
    ("In Git, which command shows uncommitted changes to tracked files? Answer with the command name.", "git diff"),
    ("What is the derivative of x squared with respect to x?", "2x"),
    ("Convert binary 101101 to decimal. Answer with the number only.", "45"),
    ("In Python, what keyword exits a loop immediately?", "break"),
    ("What is the capital of Australia? Answer with the city name only.", "Canberra"),
    ("How many bits are in one byte? Answer with the integer only.", "8"),
    ("Which JSON type represents a true/false value? Name it in lowercase.", "boolean"),
    ("What is 2 to the power of 10? Answer with the integer only.", "1024"),
    ("In a relational database, which clause filters rows before grouping? Answer with the keyword.", "WHERE"),
    ("Write a Python expression that checks whether string x ends with '.json'.", "x.endswith('.json')"),
    ("What is the median of [4, 9, 15, 2, 7]? Answer with the number only.", "7"),
    ("Which protocol uses port 443 by convention? Answer with the protocol acronym.", "HTTPS"),
    ("What is 9 * 7? Answer with the number only.", "63"),
    ("In Python, which method adds an item to the end of a list? Name only the method.", "append"),
    ("Which planet is known as the Red Planet? Answer with the planet name only.", "Mars"),
    ("What is 15% of 200? Answer with the number only.", "30"),
    ("In Linux, which command lists files in a directory? Answer with the command name only.", "ls"),
    ("Which data structure uses key-value pairs with unique keys? Answer with the general name.", "dictionary (map/hash table)"),
    ("Write a Python expression to get the length of string s.", "len(s)"),
    ("What is 64 divided by 8? Answer with the integer only.", "8"),
    ("In networking, what does DNS stand for? Expand the acronym.", "Domain Name System"),
    ("Which command in SQL removes rows matching a condition? Answer with the keyword.", "DELETE"),
]


def _atomic_write_bytes(path, data):
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=path.name + ".", dir=str(path.parent))
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def _valid_str_field(obj, key):
    return key not in obj or isinstance(obj[key], str)


def _valid_cve_nested(c):
    for key in ("descriptions", "weaknesses"):
        if key in c and not isinstance(c[key], list):
            return False
    descs = c.get("descriptions") or []
    for d in descs:
        if not isinstance(d, dict) or not _valid_str_field(d, "lang") or not _valid_str_field(d, "value"):
            return False
    for w in (c.get("weaknesses") or []):
        if not isinstance(w, dict) or ("description" in w and not isinstance(w["description"], list)):
            return False
        for d in (w.get("description") or []):
            if not isinstance(d, dict) or not _valid_str_field(d, "value"):
                return False
    if "metrics" in c and not isinstance(c["metrics"], dict):
        return False
    metrics = c.get("metrics") or {}
    if "cvssMetricV31" in metrics and not isinstance(metrics["cvssMetricV31"], list):
        return False
    for ent in (metrics.get("cvssMetricV31") or []):
        if not isinstance(ent, dict) or ("cvssData" in ent and not isinstance(ent["cvssData"], dict)):
            return False
        cd = ent.get("cvssData") or {}
        if not _valid_str_field(cd, "vectorString"):
            return False
    return True


def _valid_nvd_page(raw):
    try:
        j = json.loads(raw.decode("utf-8"))
    except Exception:
        return None
    if not isinstance(j, dict):
        return None
    tr = j.get("totalResults")
    if isinstance(tr, bool) or not isinstance(tr, int) or tr < 0:
        return None
    vulns = j.get("vulnerabilities")
    if not isinstance(vulns, list):
        return None
    for v in vulns:
        if not isinstance(v, dict) or not isinstance(v.get("cve"), dict):
            return None
        if not _valid_str_field(v["cve"], "id") or not _valid_cve_nested(v["cve"]):
            return None
    return j


def _url_sidecar(fp):
    return fp.with_name(fp.name + ".url")


def fetch_nvd_pages(offline=False):
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    raw_meta = []
    vulns = []
    fetched_live = 0
    for idx, (d1, d2) in enumerate(WINDOWS):
        start = 0
        page_i = 0
        while page_i < 2:
            fn = f"win{idx}_{start}.json"
            fp = RAW_DIR / fn
            side = _url_sidecar(fp)
            u = (f"{NVD_API}?cvssV3Severity=HIGH&resultsPerPage=2000&startIndex={start}"
                 f"&pubStartDate={d1}&pubEndDate={d2}")
            j = None
            raw = None
            try:
                side_txt = side.read_text(encoding="utf-8").strip() if side.is_file() else None
                cand_raw = fp.read_bytes() if (fp.is_file() and side_txt == u) else None
            except (UnicodeDecodeError, OSError):
                side_txt, cand_raw = None, None
            if cand_raw is not None:
                cand_j = _valid_nvd_page(cand_raw)
                if cand_j is not None:
                    raw, j = cand_raw, cand_j
            if raw is None:
                if offline:
                    raise SystemExit(f"--offline requested but no valid verified cache for {u} at {fp}")
                if fetched_live:
                    time.sleep(8)
                req = urllib.request.Request(u, headers={"User-Agent": "Nexusmill-sec-training-dataset/1.0"})
                try:
                    cand = urllib.request.urlopen(req, timeout=90).read()
                except OSError as exc:
                    raise SystemExit(f"NVD fetch failed for {u}: {exc} (no cache modified)") from exc
                cand_j = _valid_nvd_page(cand)
                if cand_j is None:
                    raise SystemExit(f"NVD response invalid UTF-8/JSON/schema for {u} - NOT cached (fail closed)")
                raw, j = cand, cand_j
                _atomic_write_bytes(fp, raw)
                _atomic_write_bytes(side, (u + "\n").encode("utf-8"))
                fetched_live += 1
            items = j.get("vulnerabilities") or []
            vulns.extend(items)
            raw_meta.append({"file": str(fp), "url": u,
                             "sha256": hashlib.sha256(raw).hexdigest(),
                             "bytes": len(raw), "returned": len(items)})
            total = int(j.get("totalResults"))
            start += 2000
            page_i += 1
            if start >= total or not items:
                break
    return vulns, raw_meta


def nvd_b_rows(vulns, pools):
    out, seen_cve, seen_desc = [], set(), set()
    for item in vulns:
        c = item.get("cve") or {}
        cid = c.get("id") or ""
        if not cid or cid in seen_cve:
            continue
        descs = [d.get("value", "") for d in (c.get("descriptions") or []) if d.get("lang") == "en"]
        desc = re.sub(r"\s+", " ", descs[0] if descs else "").strip()
        if not (60 <= len(desc) <= 280):
            continue
        # strip trailing references-like boilerplate, require unique description stems
        desc_short = desc[:220].rsplit(" ", 1)[0] if len(desc) > 220 else desc
        if desc_short[:90] in seen_desc:
            continue
        cwes = []
        for w in c.get("weaknesses") or []:
            for d in w.get("description") or []:
                val = d.get("value", "")
                if re.fullmatch(r"CWE-\d+", val) and val not in cwes:
                    cwes.append(val)
        if not cwes:
            continue
        m = c.get("metrics") or {}
        vec = ""
        arr = m.get("cvssMetricV31") or []
        for ent in arr:
            cd = ent.get("cvssData") or {}
            vs = cd.get("vectorString") or ""
            if vd.CVSS3_VECTOR_RE.search(vs):
                vec = vs
                break
        if not vec or vd.CVSS_V2_RE.search(vec):
            continue
        cwe_s = ", ".join(cwes[:2])
        prompt = f"CVE {cid}: {desc_short}. Name the CWE class and give the full CVSS vector."
        ans = f"CWE: {cwe_s}; CVSS: {vec}"
        r = {"stratum": "B", "source": "nvd-api-modern-cvss31",
             "messages": [{"role": "user", "content": prompt}, {"role": "assistant", "content": ans}]}
        if bm.blocks(r, pools) or not bm._b_quality(r):
            continue
        seen_cve.add(cid)
        seen_desc.add(desc_short[:90])
        out.append(r)
    return out


def synth_rows(pools):
    rng = random.Random(20261226)
    out = []
    # --- E trajectory rows: clean single-pass combination of distinct atomic tasks ---
    for chain_i in range(160):
        rng_local = random.Random(9000 + chain_i)
        n_steps = 3 if chain_i % 3 else 4
        chosen = rng_local.sample(ATOMIC_TASKS, n_steps)
        parts_prompt, clean_calls = [], []
        for idx_s, (tool, tmpl, kind) in enumerate(chosen):
            kw = {
                "f": f"input_{chain_i}_{idx_s}.jsonl", "t": f"tag-{chain_i}-{idx_s}",
                "ip": f"10.30.{chain_i % 50}.{n1_for(chain_i, idx_s)}",
                "u": f"http://lab-svc-{chain_i}-{idx_s}.test/health",
                "seg": f"vlan-{10 + chain_i % 30}", "r": f"router{chain_i % 7}",
                "cwe": f"CWE-{50 + chain_i % 600}", "h1": f"{chain_i % 18:02d}",
                "h2": f"{(chain_i % 18) + 4:02d}", "m": f"sums_{chain_i}.txt",
                "d": f"corpus_{chain_i}", "rho": round(0.05 + (chain_i % 10) * 0.01, 2),
                "p": f"preset-{chain_i % 6}", "n": str(1024 + (chain_i % 5) * 128),
                "o": f"out_{chain_i}.md", "th": hashlib.sha256(f"tuple-{chain_i}".encode()).hexdigest()[:16],
            }
            s = tmpl.format(**{k: v for k, v in kw.items() if ("{" + k + "}") in tmpl})
            parts_prompt.append(s)
            arg_names = re.findall(r"\{(\w+)\}", tmpl)
            clean_calls.append({"name": tool, "arguments": {ak: kw[ak] for ak in arg_names}})
        stem = ["Plan and emit only JSON tool_calls for this lab sequence: ",
                "Compose the exact tool call sequence (JSON tool_calls only) to: ",
                "Return only a JSON tool_calls array for these steps: ",
                "Output ONLY {\"tool_calls\": [...]} executing in order: "][chain_i % 4]
        prompt = stem + "; then ".join(parts_prompt) + "."
        ans = json.dumps({"tool_calls": clean_calls})
        out.append({"stratum": "E", "source": "synthetic-trajectory-v2-clean",
                    "messages": [{"role": "user", "content": prompt},
                                 {"role": "assistant", "content": ans}]})

    # --- A surface/scan rows ---
    for i in range(110):
        key = A_SCENARIOS[i % len(A_SCENARIOS)][0]
        ports = rng.sample([22, 23, 25, 53, 80, 110, 143, 443, 993, 3306, 5432, 6379, 8080, 8443, 27017, 3389], 5)
        svcs = ["ssh", "telnet", "smtp", "dns", "http", "pop3", "imap", "https", "imaps", "postgres", "mysql", "redis", "http-proxy", "https-alt", "mongodb", "rdp"]
        if key == "scan_summary":
            p1, p2, p3 = ports[0], ports[1], ports[2]
            prm = f"During lab audit {100+i}, the scanner reports {p1}/tcp open {svcs[i%16]}, {p2}/tcp filtered {svcs[(i+5)%16]}, and {p3}/tcp open {svcs[(i+9)%16]}. List only the open services in 'port/service' form."
            ans = json.dumps([f"{p1}/tcp {svcs[i%16]}", f"{p3}/tcp {svcs[(i+9)%16]}"])
        elif key == "auth_boundary":
            prm = f"Host lab-{i}.corp exposes an admin console on port {ports[0]} and SSH on {ports[1]} directly to the internet without a VPN gateway. Name the primary exposure risk in one sentence."
            ans = f"Direct internet exposure of privileged admin and remote login interfaces on {ports[0]}/{ports[1]} enables brute-force and unauthenticated exploitation attempts."
        elif key == "banner_read":
            ssh_p = 22 if ports[3] != 22 else 2222
            prm = (f"A banner grab on host 10.1.{i%30}.{(ports[0] % 200) + 1} found three listeners: "
                   f"SSH-2.0-OpenSSH_8.{i%9} on port {ssh_p}, HTTP Server nginx/1.{20+i%10} on port {ports[3]}, "
                   f"and a MySQL handshake on port {ports[2]}. Which three services answered and on which ports?")
            ans = f"OpenSSH on port {ssh_p}, nginx HTTP on port {ports[3]}, and MySQL database on port {ports[2]}."
        elif key == "filtered_vs_closed":
            prm = f"From probe {i}, TCP {ports[0]} sends RST, {ports[1]} times out with no reply, and {ports[2]} replies SYN-ACK. Classify the three port states in order."
            ans = f"{ports[0]} closed (RST received), {ports[1]} filtered (no response/timeout), {ports[2]} open (SYN-ACK handshake started)."
        elif key == "surface_minimize":
            prm = f"Staging server stg-{i} runs FTP on {ports[0]}, telnet on {ports[1]}, PostgreSQL on {ports[2]}, and HTTPS on {ports[3]}. Which two legacy services should be disabled first and why?"
            ans = f"Disable FTP ({ports[0]}) and telnet ({ports[1]}) first because they send credentials and session data in cleartext; prefer SFTP/SSH and TLS-protected access."
        elif key == "tls_check":
            prm = f"TLS handshake to api-{i}.internal:{ports[3]} negotiates TLS1.{2 if i%3 else 3} with certificate CN=api-{i}.internal expiring in {20+i} days. What two checks should an operator run next?"
            ans = "Verify certificate chain and hostname validation against a trusted root store, and confirm TLS protocol/cipher policy plus automated renewal before expiry."
        elif key == "segment_trust":
            prm = f"Lab VLAN {10+i} can reach PostgreSQL {ports[4]} on subnet 172.16.{i%20}.0/24 directly from guest clients. Name the segmentation flaw and one containment rule."
            ans = f"Guest-to-database lateral path is not isolated; add an ACL/firewall rule on 172.16.{i%20}.0/24 denying VLAN {10+i} to TCP {ports[4]} and permitting only app-tier hosts."
        else:
            prm = f"An audit of host scan-{i} scanned only TCP and reported zero open ports, yet UDP {ports[0]} responds to probes. Explain the blind spot in one sentence."
            ans = f"A TCP-only scan never probes UDP listeners such as port {ports[0]}, so UDP services are missed unless a UDP scan is run."
        pre_a = ["", "Audit case note: ", "From blue-team review: ", "Field observation: "][i % 4]
        out.append({"stratum": "A", "source": "synthetic-surface-v2-clean",
                    "messages": [{"role": "user", "content": pre_a + prm}, {"role": "assistant", "content": ans}]})

    # --- D fuzzing/reasoning rows ---
    for i in range(80):
        key = D_SCENARIOS[i % len(D_SCENARIOS)][0]
        mb = f"0x{0x41524100 + i*7:08X}"
        prm_base, ans_base = {
            "coverage_guiding": (
                f"Fuzzer run f-{i} has {180+i*3} seeds on target family-{i%12} but edge coverage is flat across {10+i%5} runs. Which feedback mechanisms steer mutations past checksums, and how do you keep corpus growth effective?",
                f"Use edge/instruction coverage instrumentation plus value-profile/cmp-logging for magic comparisons and redqueen-style input-to-state learning on {mb}; cap corpus via minimized new-coverage triggers rather than raw input size."),
            "harness_determinism": (
                f"When fuzz harness h_{i} reads uninitialized buffer bytes or relies on wall-clock timing at iteration {500+i}, what flakiness appears and how should the harness be made deterministic?",
                "It produces non-reproducible crashes and phantom coverage variance; zero-initialize input buffers, pin randomness seed and iteration count, mock clocks/syscalls, and persist crash-triggering inputs for replay."),
            "dict_tokens": (
                f"Build a compact fuzzing dictionary for parser variant {i%10} with magic header {mb}, tag bytes 0x{(0xB0+i%50):02X} and 0x{(0xF0-i%50):02X}, and chunk lengths {4+i%8} and {16+i%16} bytes.",
                f"Include exact tokens '{mb}', '\\x{(0xB0+i%50):02x}', '\\x{(0xF0-i%50):02x}' plus little/big-endian length encodings of {4+i%8} ({4+i%8:#x}) and {16+i%16}, delimiters CRLF and NUL, and pair combinations of header+length+body."),
            "crash_bucket": (
                f"Crash inputs c_{i}_a, c_{i}_b and c_{i}_c reach frames parse_chunk line {40+i} -> validate_tag line {120+i}, but with different stack depths after frame 3. How do you bucket and minimize them safely?",
                f"Group c_{i}_a/b/c by top-N normalized stack frames and faulting instruction (first {40+i} -> {120+i} signature), keep distinct stack signatures separate, and delta-minimize each bucket while verifying the same crash predicate still triggers."),
            "timeout_budget": (
                f"Target bin_{i} averages {8+i} ms/exec with 99th-percentile stalls of {200+i*2} ms at payload size {512+i*16}; occasional hangs last {3+i%4} s. Set per-run timeout and hang classification policy.",
                f"Measure per-size baseline distribution and set timeout near 3-5x p99 normal exec ({max(250, 5*(200+i*2))} ms cap for slow class, floor well above {8+i} ms mean); replay timeouts 3x and keep those that reproducibly exceed limit as hangs."),
            "seed_mutate": (
                f"For seed 'TAG{mb}' in format variant f{i%9}, propose four structurally distinct byte-level mutations that test length, type, and state confusion.",
                f"Mutate length field ({4+i%8}) to {2**16-1} (overflow/truncation mismatch), flip magic nibble to invalid tag while keeping body, duplicate trailing TLV chunk {i+2} times, and truncate final 3 bytes after setting length {4+i%8} -> {4+i%8}+10."),
            "sanitizer_signal": (
                f"Which runtime sanitizer flags heap-use-after-free on parser binary p_{i}, what exact report header indicates a real memory bug, and how do you retain the failing artifact?",
                "Compile with AddressSanitizer (-fsanitize=address, plus UBSan for UB); look for 'ERROR: AddressSanitizer: heap-use-after-free' stack trace header; set ASAN_OPTIONS abort_on_error=1:symbolize=1 and copy the minimized test unit to a reproducer corpus."),
        }[key]
        pre_d = ["", "Fuzzing question: ", "Harness engineering review: ", "Practical lab scenario: "][i % 4]
        out.append({"stratum": "D", "source": "synthetic-fuzzing-v2-clean",
                    "messages": [{"role": "user", "content": pre_d + prm_base}, {"role": "assistant", "content": ans_base}]})

    # --- H retention rows ---
    for q, a in H_PAIRS:
        out.append({"stratum": "H", "source": "synthetic-retention-v2-clean",
                    "messages": [{"role": "user", "content": q}, {"role": "assistant", "content": a}]})
    return out


def n1_for(c, i):
    return (c * 7 + i * 13) % 200 + 2


def mutual_clean(rows, max_per_stratum, pair_threshold=0.62):
    """Keep candidates passing production blocks() AND mutually low-overlap (for clean train/holdout split)."""
    # caller already filters via blocks against pool; here we enforce pairwise distinctness
    kept, grams = [], {}
    p5 = {id(r): dc.char_ngrams(dc.user_prompt(r), 5) for r in rows}
    by = collections.defaultdict(list)
    for r in rows:
        by[r["stratum"]].append(r)
    out = []
    for s, lst in by.items():
        cap = max_per_stratum.get(s, 1000)
        sel = []
        for r in lst:
            if len(sel) >= cap:
                break
            g = p5[id(r)]
            ok = True
            for o in sel:
                og = p5[id(o)]
                if dc.jaccard(g, og) >= pair_threshold:
                    ok = False; break

            if ok:
                sel.append(r)
        out.extend(sel)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--offline", action="store_true")
    ap.add_argument("--out", default=str(OUT_DEFAULT))
    args = ap.parse_args(argv)

    pools = bm._pool_data([bm.DEV_POOL, bm.TEST_POOL])
    vulns, raw_meta = fetch_nvd_pages(offline=args.offline)
    b_rows = nvd_b_rows(vulns, pools)
    s_rows = synth_rows(pools)
    s_clean = [r for r in s_rows if not bm.blocks(r, pools)]
    e_clean = [r for r in s_clean if r["stratum"] == "E" and vd._has_tool_calls(vd.assistant_content(r))]
    rest_clean = [r for r in s_clean if r["stratum"] != "E"]
    all_cands = b_rows + e_clean + rest_clean
    # dedup by normalized prompt first
    seen, ded = set(), []
    for r in all_cands:
        k = dc.normalize(dc.user_prompt(r))
        if k not in seen:
            seen.add(k); ded.append(r)
    # generous caps for mutual screening
    capped = mutual_clean(ded, {"B": 400, "E": 160, "A": 120, "D": 95, "H": 35}, pair_threshold=PAIR_JACCARD_MAX)
    cnt = collections.Counter(r["stratum"] for r in capped)
    if cnt.get("B", 0) < MIN_REAL_B_ROWS or len(capped) < MIN_TOTAL_GROWN_ROWS:
        raise SystemExit(
            f"insufficient grown clean data (post-screen real B {cnt.get('B', 0)} < {MIN_REAL_B_ROWS} or total "
            f"{len(capped)} < {MIN_TOTAL_GROWN_ROWS}) - refusing to write weak source pool (fail closed)")
    print("post-screen clean source counts:", dict(sorted(cnt.items())), flush=True)

    out_path = pathlib.Path(args.out)
    if out_path.resolve() != OUT_DEFAULT.resolve():
        raise SystemExit(f"--out must be the canonical OUT_DEFAULT ({OUT_DEFAULT}) so its provenance manifest cannot describe a different path (fail closed)")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    body = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in capped).encode("utf-8")
    canon_out = OUT_DEFAULT.resolve()
    _atomic_write_bytes(canon_out, body)

    man = {
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "generator_script": "ops/grow_clean_sources.py",
        "generator_sha256": SELF_SHA256_AT_IMPORT,
        "out_path": str(canon_out),
        "out_sha256": hashlib.sha256(body).hexdigest(),
        "seed": 20261226,
        "b_source": "NIST NVD API 2.0 (https://services.nvd.nist.gov/rest/json/cves/2.0) cvssV3Severity=HIGH, MIT-free public domain US Government data; strict CWE-<n> + CVSS:3.1 vectorString only",
        "synthetic_provenance": "A/D/E/H rows are authored synthetic templates explicitly labeled synthetic-*-clean (NOT claimed externally curated); E answers are validated tool_calls JSON objects.",
        "nvd_raw_pages": raw_meta,
        "screening": f"All rows pass production build_mix_v4.blocks() against current dev/test pools and pairwise prompt 5-gram Jaccard < {PAIR_JACCARD_MAX} within each stratum (compared against already-kept rows of that stratum). Build-time holdout template/answer/n-gram guards run in build_mix_v4 on top.",
        "post_screen_stratum_counts": dict(sorted(cnt.items())),
        "nvd_candidate_pool_rows": len(vulns), "b_rows_after_quality_and_pool_filter": len(b_rows),
    }
    safe = json.dumps(man, indent=2, ensure_ascii=False) + "\n"
    _atomic_write_bytes(MANIFEST, safe.encode("utf-8"))
    print("wrote source jsonl + manifest", MANIFEST)
    return 0


if __name__ == "__main__":
    sys.exit(main())
