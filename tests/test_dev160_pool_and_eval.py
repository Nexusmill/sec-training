#!/usr/bin/env python3
"""Unit tests for dev_160 pool builder and evaluation harness (Helium v3.1/v3.2)."""
from __future__ import annotations

import hashlib
import inspect
import json
import random
import sys
import tempfile
import time
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ops import dev160_pool as pool_mod
from ops import dev160_eval as eval_mod


VOCAB = [chr(a) + chr(b) + chr(c) for a in range(97, 123) for b in range(97, 123) for c in range(97, 123)]


def make_items(n_per_stratum=25, prefix="dev", seed=1234, total_strata="ABCDEFGH"):
    rng = random.Random(seed)
    out = []
    for s in total_strata:
        for i in range(n_per_stratum):
            words = rng.sample(VOCAB, 45)
            out.append({
                "id": f"{prefix}-{s}-{i:03d}",
                "stratum": s,
                "prompt": f"task {s} " + " ".join(words),
            })
    return out


def write_json(path, payload):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(payload), encoding="utf-8")
    return str(p)


def write_jsonl(path, rows):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    return str(p)


class TestDev160Pool(unittest.TestCase):
    def setUp(self):
        self.cfg = pool_mod.load_config()
        self.tmp_ctx = tempfile.TemporaryDirectory()
        self.d = Path(self.tmp_ctx.name)
        self._repo_pool = REPO_ROOT / "config" / "dev160_pool.json"
        self._pre_existed = self._repo_pool.exists()
        self._pre_bytes = self._repo_pool.read_bytes() if self._pre_existed else None

    def tearDown(self):
        self.tmp_ctx.cleanup()
        post = self._repo_pool.exists()
        self.assertEqual(post, self._pre_existed, "unit test must not create/delete repo dev160_pool.json")
        if self._pre_existed:
            self.assertEqual(self._repo_pool.read_bytes(), self._pre_bytes)

    def _train_file(self, n=12):
        rng = random.Random(99)
        rows = [{"id": f"tr-{i}", "messages": [{"role": "user", "content": " ".join(rng.sample(VOCAB, 40))}]}
                for i in range(n)]
        return write_jsonl(self.d / "train.jsonl", rows)

    def test_separate_dev_source_option_b_deterministic_and_manifest(self):
        dev_items = make_items(25, "devsrc", seed=11)
        test_items = make_items(6, "test624", seed=22, total_strata="A")
        dev_path = write_json(self.d / "dev_source.json", {"items": dev_items})
        test_path = write_json(self.d / "test624.json", {"items": test_items})
        train_path = self._train_file()

        p1 = pool_mod.build_pool(self.cfg, source_path=test_path, dev_source_path=dev_path,
                                 train_sources=[train_path])
        p2 = pool_mod.build_pool(self.cfg, source_path=test_path, dev_source_path=dev_path,
                                 train_sources=[train_path])
        self.assertEqual(pool_mod.canonical_json(p1), pool_mod.canonical_json(p2))
        self.assertEqual(len(p1["items"]), 160)
        self.assertEqual(p1["counts"], {s: 20 for s in "ABCDEFGH"})
        self.assertEqual(p1["partition"]["mode"], "separate_dev_source_option_b")
        self.assertEqual(p1["partition"]["overlap_ids"], 0)
        self.assertIn("policy", p1["partition"])
        test_ids = {it["id"] for it in test_items}
        self.assertFalse({it["id"] for it in p1["items"]} & test_ids)
        self.assertEqual(p1["source_battery_sha256"], pool_mod.file_sha256(dev_path))
        self.assertEqual(len(p1["pool_sha256"]), 64)
        self.assertTrue(pool_mod.validate_pool(p1)["ok"])
        out = pool_mod.write_pool(p1, self.d / "pool.json")
        self.assertEqual(json.loads(Path(out).read_text(encoding="utf-8"))["pool_sha256"], p1["pool_sha256"])

    def test_combined_pool_requires_explicit_split_flag(self):
        combined = make_items(78, "comb", seed=33)
        src = write_json(self.d / "combined.json", {"items": combined})
        with self.assertRaises(ValueError):
            pool_mod.build_pool(self.cfg, source_path=src, train_sources=[self._train_file()])
        p = pool_mod.build_pool(self.cfg, source_path=src, train_sources=[self._train_file()],
                                allow_split_from_624=True)
        self.assertEqual(len(p["items"]), 160)
        self.assertEqual(p["partition"]["test_464"], 464)
        self.assertEqual(p["partition"]["overlap_ids"], 0)
        dev_ids = {it["id"] for it in p["items"]}
        self.assertFalse(dev_ids & set(p["partition"]["test_464_ids"]))

    def test_overlap_with_test624_and_train_refused(self):
        dev_items = make_items(25, "devsrc", seed=44)
        test_items = make_items(5, "t624", seed=55, total_strata="A")
        train_path = self._train_file()

        # 1) prompt SHA-256 overlap with test_624 (different item ID) -> refuse
        planted = [dict(x) for x in dev_items]
        planted[0]["prompt"] = test_items[0]["prompt"]
        with self.assertRaises(ValueError):
            pool_mod.build_pool(self.cfg, dev_items=planted, test_624_items=test_items,
                                train_sources=[train_path])

        # 2) item ID overlap with test_624 (different prompt) -> refuse
        planted2 = [dict(x) for x in dev_items]
        planted2[0]["id"] = test_items[0]["id"]
        with self.assertRaises(ValueError):
            pool_mod.build_pool(self.cfg, dev_items=planted2, test_624_items=test_items,
                                train_sources=[train_path])

        # 3) prompt overlap with train source -> refuse
        bad_train = write_jsonl(self.d / "bad_train.jsonl",
                                [{"id": "x", "prompt": dev_items[0]["prompt"]}])
        with self.assertRaises(ValueError):
            pool_mod.build_pool(self.cfg, dev_items=dev_items, test_624_items=test_items,
                                train_sources=[bad_train])

    def test_template_id_and_skeleton_and_tfidf_firewalls(self):
        dev_items = make_items(25, "devsrc", seed=66)
        for it in dev_items:
            it["template_id"] = "fam-ok"
        dev_items[0]["template_id"] = "fam-train"
        with self.assertRaises(ValueError) as cm_tid:
            pool_mod.build_pool(self.cfg, dev_items=dev_items,
                                test_624_items=make_items(5, "tid-heldout", seed=88, total_strata="A"),
                                train_sources=[self._train_file()], train_template_ids=["fam-train"])
        self.assertIn("template_id", str(cm_tid.exception).lower(), str(cm_tid.exception))

        # SKELETON collision through build_pool: identical skeleton after digit strip, disjoint shingles not blocking (threshold 1.1)
        # Build 160 letter-distinct dev prompts so no intra-dev skeleton collisions exist.
        alpha_pool = ["alpha", "bravo", "charlie", "delta", "echo", "foxtrot", "golf", "hotel", "india", "juliet",
                      "kilo", "lima", "mike", "november", "oscar", "papa", "quebec", "romeo", "sierra", "tango"]
        sk_dev_rows = []
        for si, s in enumerate("ABCDEFGH"):
            for j in range(20):
                w1 = alpha_pool[si]
                w2 = alpha_pool[20 - 1 - j] if j < 19 else alpha_pool[0]
                w3 = f"qx" + "".join(chr(97 + ((si * 11 + j * 5 + k * 7) % 26)) for k in range(4))
                sk_dev_rows.append({"id": f"skd-{si}-{j}", "stratum": s, "prompt": f"{w1} {w2} {w3} router analysis"})
        self.assertEqual(len(sk_dev_rows), 160)
        self.assertEqual(len({pool_mod.skeleton_sha256(r["prompt"]) for r in sk_dev_rows}), 160)
        held_skel = [{"id": "sk-held-0", "prompt": "inspect gate valve assembly 999"}, {"id": "sk-held-1", "prompt": "quartz beacon sample northfield"},
                     {"id": "sk-held-2", "prompt": "velvet harbor lantern signal"}, {"id": "sk-held-3", "prompt": "cobalt orchard pipeline metric"}]
        # Ensure planted dev row 0 shares skeleton with held_skel[0] but differs from other dev skeletons and other held skeletons
        sk_dev_rows[0]["prompt"] = "inspect gate valve assembly 123"
        self.assertEqual(pool_mod.skeleton_sha256(sk_dev_rows[0]["prompt"]), pool_mod.skeleton_sha256(held_skel[0]["prompt"]))
        self.assertNotEqual(pool_mod.skeleton_sha256(sk_dev_rows[0]["prompt"]), pool_mod.skeleton_sha256(sk_dev_rows[1]["prompt"]))
        cfg_sk = dict(self.cfg, template_firewall=[], shingle_jaccard_threshold=1.0, tfidf_max_cosine=0.99)
        with self.assertRaises(ValueError) as cm_sk:
            pool_mod.build_pool(cfg_sk, dev_items=sk_dev_rows, test_624_items=held_skel, train_sources=[self._train_file()])
        self.assertIn("skeleton", str(cm_sk.exception).lower(), str(cm_sk.exception))

        # TF-IDF firewall through build_pool: no skeleton collisions, shingle decon relaxed, low tfidf_max_cosine trips on near-duplicate body
        tf_dev = [dict(r) for r in sk_dev_rows]
        held_tf = [{"id": f"tf-h-{i}", "prompt": p} for i, p in enumerate(
            ["quartz beacon signal drift calibration", "velvet harbor lantern pulse",
             "cobalt orchard pipeline telemetry", "granite summit glacier flow"])]
        tf_dev[0]["prompt"] = "quartz beacon signal drift calibration plus extra alphabet word"
        assert pool_mod.skeleton_sha256(tf_dev[0]["prompt"]) != pool_mod.skeleton_sha256(held_tf[0]["prompt"])
        assert len({pool_mod.skeleton_sha256(r["prompt"]) for r in tf_dev}) == 160
        cfg_tf = dict(self.cfg, template_firewall=[], shingle_jaccard_threshold=1.0, tfidf_max_cosine=0.05)
        with self.assertRaises(ValueError) as cm_tf:
            pool_mod.build_pool(cfg_tf, dev_items=tf_dev, test_624_items=held_tf, train_sources=[self._train_file()])
        self.assertIn("tf-idf", str(cm_tf.exception).lower(), str(cm_tf.exception))

        # build_pool config template_firewall file-source refusal branch (line 495-497)
        tpl_phrase = "firewall sentinel template unique instruction sequence for sandboxed routing checks"
        tpl_py = Path(self.d) / "tpl_source.py"
        tpl_py.write_text(f'TEMPLATE_TEXT = "{tpl_phrase}"\n', encoding="utf-8")
        fw_dev = [dict(r) for r in sk_dev_rows]
        fw_dev[0]["prompt"] = fw_dev[0]["prompt"] + " " + tpl_phrase
        # Assert template extraction sees the phrase (so failure is overlap refusal, not zero-template extraction)
        self.assertTrue(pool_mod.extract_generator_templates([str(tpl_py)]), "template source must yield extractable strings")
        with self.assertRaises(ValueError) as cm_fw:
            pool_mod.build_pool(dict(self.cfg, template_firewall=[str(tpl_py)], shingle_jaccard_threshold=1.0, tfidf_max_cosine=0.99),
                                dev_items=fw_dev, test_624_items=held_tf, train_sources=[self._train_file()])
        self.assertIn("template firewall", str(cm_fw.exception).lower(), str(cm_fw.exception))

    def test_boilerplate_stripped_before_tfidf(self):
        header = " ".join(["tool_schema_header_block"] * 0) + " ".join(
            f"schematoken{i % 17}" for i in range(140))
        p1_body = " ".join(VOCAB[i] for i in range(100, 170))
        p2_body = " ".join(VOCAB[i] for i in range(400, 470))
        t1 = header + "\n\n" + p1_body
        t2 = header + "\n\n" + p2_body
        stripped = pool_mod.strip_boilerplate(t1, [header])
        self.assertEqual(stripped, p1_body)
        self.assertNotIn("schematoken", stripped)

        cos_stripped, _ = pool_mod.max_tfidf_cosine([t1], [t2], boilerplate_prefixes=[header])
        self.assertLess(cos_stripped, 0.35)
        # Without explicit caller prefixes, shared leading content is NEVER auto-stripped (decontamination must score full text)
        cos_auto, _ = pool_mod.max_tfidf_cosine([t1], [t2])
        self.assertGreater(cos_auto, 0.75, cos_auto)
        # true near-duplicate body remains high similarity after boilerplate strip
        t3 = header + "\n\n" + p1_body + " extra"
        cos_same, _ = pool_mod.max_tfidf_cosine([t1], [t3], boilerplate_prefixes=[header])
        self.assertGreater(cos_same, 0.85)
    def test_r2_separate_dev_auto_loads_configured_final_test_and_catches_overlap(self):
        ref_items = make_items(20, "hermetic-heldout-ref", seed=999, total_strata="A")
        ref_path = write_jsonl(self.d / "hermetic_heldout_pool.jsonl", ref_items)
        cfg_local = dict(self.cfg, final_test_pool_path=str(ref_path))
        clean_dev = make_items(20, "clean-separated-dev-src", seed=4242)
        p_ok = pool_mod.build_pool(cfg_local, dev_items=clean_dev, train_sources=[self._train_file()])
        self.assertIsInstance(p_ok, dict)
        self.assertGreater(p_ok["partition"]["test_624_checked"], 0)
        planted = [dict(x) for x in clean_dev]
        hit = ref_items[0]
        planted[0] = {"id": hit["id"], "prompt": hit["prompt"], "stratum": planted[0]["stratum"]}
        with self.assertRaises(ValueError) as cm_ov:
            pool_mod.build_pool(cfg_local, dev_items=planted, train_sources=[self._train_file()])
        self.assertIn("overlap", str(cm_ov.exception).lower(), str(cm_ov.exception))
    def test_r3_empty_explicit_test_items_or_empty_path_fail_closed(self):
        dev = make_items(20, "clean-empty-test-dev", seed=515)
        with self.assertRaises(ValueError) as cm1:
            pool_mod.build_pool(dict(self.cfg, template_firewall=[]), dev_items=dev, test_624_items=[], train_sources=[self._train_file()])
        self.assertIn("reference", str(cm1.exception).lower())
        empty_p = write_jsonl(self.d / "empty_test.jsonl", [])
        with self.assertRaises(ValueError) as cm_ep:
            pool_mod.build_pool(dict(self.cfg, template_firewall=[]), dev_items=dev, test_624_path=str(empty_p), train_sources=[self._train_file()])
        self.assertIn("held-out test reference", str(cm_ep.exception).lower())

    def test_r3_provenance_in_memory_overrides_do_not_keep_other_file_sha_or_path(self):
        ref_b = make_items(5, "mem-ref-b", seed=321, total_strata="A")
        file_a = write_jsonl(self.d / "ref_file_a.jsonl", make_items(5, "file-ref-a", seed=222, total_strata="A"))
        dev_b = make_items(20, "mem-dev-b", seed=654)
        dev_file_a = write_jsonl(self.d / "dev_file_a.jsonl", make_items(20, "file-dev-a", seed=111))
        out = pool_mod.build_pool(self.cfg, dev_items=dev_b, dev_source_path=str(dev_file_a),
                                  test_624_items=ref_b, test_624_path=str(file_a),
                                  train_sources=[self._train_file()])
        self.assertIsNone(out["source_battery_path"])
        self.assertEqual(out["source_battery_kind"], "in_memory_items")
        self.assertEqual(out["source_battery_sha256"], hashlib.sha256(
            pool_mod.canonical_json([{"id": r["id"], "prompt": r["prompt"], "stratum": r["stratum"]} for r in dev_b]).encode()).hexdigest())
        self.assertNotEqual(out["partition"]["test_624_sha256"], pool_mod.file_sha256(file_a))
        self.assertEqual(out["partition"]["test_624_source_kind"], "in_memory_items")

    def test_r3_tfidf_generator_queries_supported_via_materialized_list(self):
        overall, per_q = pool_mod.max_tfidf_cosine((x for x in ["alpha beta gamma delta epsilon", "theta eta iota kappa"]),
                                                    ["alpha beta gamma delta epsilon"])
        self.assertIsInstance(overall, float)
        self.assertEqual(len(per_q), 2)
    def test_r4_train_zero_usable_rows_and_numeric_template_ids_fail_closed(self):
        dev = make_items(20, "r4-clean-dev", seed=777)
        ref = make_items(5, "r4-heldout", seed=778, total_strata="A")
        # Existing train file with unsupported dict schema / non-dict rows / all empty prompts -> PoolError before vacuous train decon
        for bad_rows in ({"unexpected": []}, [1, 2], [{"id": "x", "prompt": ""}]):
            if isinstance(bad_rows, list):
                bad_p = write_jsonl(self.d / "bad_train_src.jsonl", bad_rows)
            else:
                bad_p = Path(self.d) / "bad_schema.json"
                bad_p.write_text(json.dumps(bad_rows), encoding="utf-8")
            with self.assertRaises(ValueError) as cm:
                pool_mod.build_pool(dict(self.cfg, template_firewall=[]), dev_items=dev, test_624_items=ref, train_sources=[str(bad_p)])
            self.assertIn("train", str(cm.exception).lower(), str(cm.exception))
        # Explicit empty train_sources=[] also refused (no vacuous train references)
        with self.assertRaises(ValueError):
            pool_mod.build_pool(dict(self.cfg, template_firewall=[]), dev_items=dev, test_624_items=ref, train_sources=[])

        # Numeric template_id=123 on dev item vs train_template_ids=[123] stringified to match -> firewall refuses with template_id reason
        num_dev = [dict(x) for x in dev]
        num_dev[0]["template_id"] = 123
        with self.assertRaises(ValueError) as cm_t:
            pool_mod.build_pool(dict(self.cfg, template_firewall=[]), dev_items=num_dev, test_624_items=ref,
                                train_sources=[self._train_file()], train_template_ids=[123])
        self.assertIn("template_id", str(cm_t.exception).lower(), str(cm_t.exception))

    def test_r4_combined_split_empty_remainder_and_stale_provenance_fixed(self):
        # Exactly 160 combined items (20/stratum), partition_counts omits test_464 -> empty remainder MUST raise PoolError
        comb160 = make_items(20, "comb-exact-160", seed=901)
        cfg_norem = dict(self.cfg, partition_counts={"dev_160": 160}, template_firewall=[], shingle_jaccard_threshold=0.99)
        with self.assertRaises(ValueError) as cm_e:
            pool_mod.build_pool(cfg_norem, source_path=write_jsonl(self.d / "comb160.jsonl", comb160),
                                allow_split_from_624=True, train_sources=[self._train_file()])
        self.assertIn("held-out test reference is empty", str(cm_e.exception).lower())

        # Combined split with external test_624_items also supplied -> test_kind combined_partition and sha matches actual remainder (not external rows)
        comb624 = make_items(25, "comb624", seed=902)
        ext = make_items(5, "external-ignored-ref", seed=903, total_strata="A")
        p_sp = pool_mod.build_pool(dict(self.cfg, template_firewall=[], partition_counts={"dev_160": 160, "test_464": 40}), source_path=write_jsonl(self.d / "comb624.jsonl", comb624),
                                   test_624_items=ext, allow_split_from_624=True, train_sources=[self._train_file()])
        self.assertEqual(p_sp["partition"]["test_624_source_kind"], "combined_partition")
        ext_norm = [pool_mod._normalize_ref(r, f"t-{i}") for i, r in enumerate(ext)]
        stale_ext_sha = hashlib.sha256(pool_mod.canonical_json(ext_norm).encode("utf-8")).hexdigest()
        self.assertNotEqual(p_sp["partition"]["test_624_sha256"], stale_ext_sha)
        p_sp_no_ext = pool_mod.build_pool(dict(self.cfg, template_firewall=[], partition_counts={"dev_160": 160, "test_464": 40}), source_path=str(self.d / "comb624.jsonl"), allow_split_from_624=True, train_sources=[self._train_file()])
        self.assertEqual(p_sp["partition"]["test_624_sha256"], p_sp_no_ext["partition"]["test_624_sha256"])
        self.assertEqual(len(p_sp["partition"]["test_464_ids"]), 40)
    def test_r5_promptless_heldout_unknown_schema_and_whitespace_train_fail_closed(self):
        dev = make_items(20, "r5-clean-dev", seed=811)
        cfg_l = dict(self.cfg, template_firewall=[])
        with self.assertRaises(ValueError) as cm_a:
            pool_mod.build_pool(cfg_l, dev_items=dev, test_624_items=[{"id": "heldout", "prompt": ""}], train_sources=[self._train_file()])
        self.assertIn("held-out", str(cm_a.exception).lower())
        with self.assertRaises(ValueError):
            pool_mod.build_pool(cfg_l, dev_items=dev, test_624_items=[{"id": "no-prompt-field"}], train_sources=[self._train_file()])
        obj_p = Path(self.d) / "just_empty_obj.json"
        obj_p.write_text("{}", encoding="utf-8")
        with self.assertRaises(ValueError):
            pool_mod.build_pool(cfg_l, dev_items=dev, test_624_path=str(obj_p), train_sources=[self._train_file()])
        ws_p = write_jsonl(self.d / "ws_train.jsonl", [{"id": "tr", "prompt": "   "}])
        with self.assertRaises(ValueError) as cm_ws:
            pool_mod.build_pool(cfg_l, dev_items=dev, test_624_items=make_items(5, "r5-ref", seed=812, total_strata="A"), train_sources=[str(ws_p)])
        self.assertIn("train", str(cm_ws.exception).lower())

    def test_r5_combined_unconfigured_stratum_conservation_refused(self):
        comb = make_items(78, "r5-c624", seed=813)
        assert len(comb) == 624
        comb.append({"id": "extra-stratum-x", "prompt": "unique extra stratum x prompt zqx", "stratum": "X"})
        sp = write_jsonl(self.d / "comb625.jsonl", comb)
        with self.assertRaises(ValueError) as cm_s:
            pool_mod.build_pool(dict(self.cfg, template_firewall=[]), source_path=sp,
                                allow_split_from_624=True, train_sources=[self._train_file()])
        self.assertIn("strata", str(cm_s.exception).lower(), str(cm_s.exception))
    def test_r6_mixed_non_dict_rows_in_jsonl_refused_fail_closed(self):
        bad = write_jsonl(self.d / "mixed_rows.jsonl", [{"id": "ok1", "prompt": "unique held-out prompt one xyz"}, 42])
        with self.assertRaises(ValueError):
            pool_mod.load_items(bad)
        dev = make_items(20, "r6-dev", seed=901)
        with self.assertRaises(ValueError):
            pool_mod.build_pool(dict(self.cfg, template_firewall=[]), dev_items=dev, test_624_path=str(bad), train_sources=[self._train_file()])
    def test_r7_numeric_zero_item_id_overlap_detected_not_rewritten(self):
        dev = make_items(20, "r7-zero-dev", seed=955)
        ref = make_items(5, "r7-zero-ref", seed=956, total_strata="A")
        dev[0] = dict(dev[0], id=0)
        ref[0] = dict(ref[0], id=0)
        self.assertEqual(pool_mod.item_id({"id": 0}), "0")
        with self.assertRaises(ValueError) as cm:
            pool_mod.build_pool(dict(self.cfg, template_firewall=[]), dev_items=dev, test_624_items=ref, train_sources=[self._train_file()])
        self.assertIn("overlap", str(cm.exception).lower(), str(cm.exception))
        # File-backed path also preserves numeric 0 id
        dp = write_jsonl(self.d / "zero_dev.jsonl", dev)
        rp = write_jsonl(self.d / "zero_ref.jsonl", ref)
        with self.assertRaises(ValueError):
            pool_mod.build_pool(dict(self.cfg, template_firewall=[]), dev_source_path=str(dp), test_624_path=str(rp), train_sources=[self._train_file()])
    def test_r10_punctuation_only_prompts_have_no_tokens_refused(self):
        p_bad = write_jsonl(self.d / "bang_train.jsonl", [{"id": "tr", "prompt": "!!!"}])
        dev = make_items(20, "r10-dev", seed=981)
        with self.assertRaises(ValueError) as cm_t:
            pool_mod.build_pool(dict(self.cfg, template_firewall=[]), dev_items=dev,
                                test_624_items=make_items(5, "r10-ref", seed=982, total_strata="A"),
                                train_sources=[str(p_bad)])
        self.assertIn("train", str(cm_t.exception).lower(), str(cm_t.exception))
        with self.assertRaises(ValueError) as cm_h:
            pool_mod.build_pool(dict(self.cfg, template_firewall=[]), dev_items=dev,
                                test_624_items=[{"id": "heldout", "prompt": "!!!"}],
                                train_sources=[self._train_file()])
        self.assertIn("held-out", str(cm_h.exception).lower(), str(cm_h.exception))
    def test_r12_train_id_overlap_with_distinct_prompt_refused(self):
        # Train row id "shared-1" with unique prompt; dev row with SAME id but different wording -> must fail ID decontamination
        t_file = write_jsonl(self.d / "train_with_id.jsonl", [
            {"id": "shared-1", "prompt": "lumberjack orchard compass bearings reference row"},
            {"id": "other-train-2", "prompt": "meteorology barometer pressure gradient notes"},
        ])
        dev = make_items(20, "r12-unique-dev", seed=991)
        dev[0] = {"id": "shared-1", "prompt": "zeppelin hangar turbine voltage regulator schematic", "stratum": dev[0]["stratum"]}
        with self.assertRaises(ValueError) as cm:
            pool_mod.build_pool(dict(self.cfg, template_firewall=[], shingle_jaccard_threshold=1.0, tfidf_max_cosine=0.99),
                                dev_items=dev, test_624_items=make_items(5, "r12-held-ref", seed=992, total_strata="A"),
                                train_sources=[str(t_file)])
        self.assertIn("decontamination", str(cm.exception).lower(), str(cm.exception))
    def test_r13_unusable_prompt_train_row_id_still_blocks_dev_id_overlap(self):
        t_file = write_jsonl(self.d / "mixed_train_ids.jsonl", [
            {"id": "shared-1", "prompt": ""},
            {"id": "other-train", "prompt": "valid token bearing training reference words"},
        ])
        dev = make_items(20, "r13-mix-dev", seed=9911)
        dev[0] = {"id": "shared-1", "prompt": "entirely separate dev wording with distinct tokens here", "stratum": dev[0]["stratum"]}
        with self.assertRaises(ValueError) as cm:
            pool_mod.build_pool(dict(self.cfg, template_firewall=[], shingle_jaccard_threshold=1.0, tfidf_max_cosine=0.99),
                                dev_items=dev, test_624_items=make_items(5, "r13-ref", seed=9922, total_strata="A"),
                                train_sources=[str(t_file)])
        self.assertIn("id decontamination", str(cm.exception).lower(), str(cm.exception))

    def test_r13_direct_reference_container_and_row_type_confusion_refused(self):
        dev = make_items(20, "r13-clean", seed=9933)
        ref = make_items(5, "r13-href", seed=9944, total_strata="A")
        tr = [self._train_file()]
        for bad_test in ({"id": "held-1", "prompt": "actual held-out prompt"}, "abc", [None], [42]):
            with self.assertRaises(ValueError):
                pool_mod.build_pool(dict(self.cfg, template_firewall=[]), dev_items=dev, test_624_items=bad_test, train_sources=tr)
        for bad_extra in ({"a": 1}, "abc", [None]):
            with self.assertRaises(ValueError):
                pool_mod.build_pool(dict(self.cfg, template_firewall=[]), dev_items=dev, test_624_items=ref, extra_ref_items=bad_extra, train_sources=tr)
        for bad_dev in ("abcd", {"a": 1}, [None, 5]):
            with self.assertRaises(ValueError):
                pool_mod.build_pool(dict(self.cfg, template_firewall=[]), dev_items=bad_dev, test_624_items=ref, train_sources=tr)
        for q_bad, r_bad in (("abc", ["alpha beta"]), (["alpha beta"], "xyz")):
            with self.assertRaises(ValueError):
                pool_mod.max_tfidf_cosine(q_bad, r_bad)
    def test_r14_zero_dev_quota_refused_and_anonymous_files_disjoint_without_false_id_overlap(self):
        dev = make_items(20, "r14-zero-dev", seed=8801)
        ref = make_items(5, "r14-zero-ref", seed=8802, total_strata="A")
        cfg_zero = dict(self.cfg, strata={s: 0 for s in "ABCDEFGH"}, partition_counts={}, template_firewall=[])
        with self.assertRaises(ValueError) as cm0:
            pool_mod.build_pool(cfg_zero, dev_items=dev, test_624_items=ref, train_sources=[self._train_file()])
        self.assertIn("dev pool requires positive", str(cm0.exception).lower(), str(cm0.exception))
        with self.assertRaises(ValueError):
            pool_mod.build_pool(cfg_zero, source_path=write_jsonl(self.d / "zcomb.jsonl", make_items(25, "zc", seed=8803)),
                                allow_split_from_624=True, train_sources=[self._train_file()])

        # Anonymous (no id) JSONL files for dev, held-out and train have disjoint prompts: must SUCCEED (synthetic row-i never collides)
        def strip_ids(items):
            return [{"prompt": it["prompt"], "stratum": it.get("stratum", "A")} for it in items]
        d_an = write_jsonl(self.d / "anon_dev.jsonl", strip_ids(make_items(20, "anon-d-src", seed=8810)))
        r_an = write_jsonl(self.d / "anon_ref.jsonl", strip_ids(make_items(5, "anon-r-src", seed=8820, total_strata="A")))
        t_an = write_jsonl(self.d / "anon_train.jsonl", strip_ids(make_items(2, "anon-t-src", seed=8830, total_strata="A")))
        p_ok = pool_mod.build_pool(dict(self.cfg, template_firewall=[]), dev_source_path=str(d_an), test_624_path=str(r_an), train_sources=[str(t_an)])
        self.assertEqual(len(p_ok["items"]), 160)
        self.assertEqual(p_ok["partition"]["overlap_ids"], 0)

        # Same explicit source ID still caught across files even when another explicit collision is absent
        d_exp_rows = make_items(20, "exp-d", seed=8840)
        d_exp_rows[0]["id"] = "real-explicit-777"
        t_exp_rows = [{"id": "real-explicit-777", "prompt": "distinct train text with shared id"}, {"id": "uniq-t", "prompt": "other training line words"}]
        with self.assertRaises(ValueError):
            pool_mod.build_pool(dict(self.cfg, template_firewall=[]), dev_items=d_exp_rows,
                                test_624_items=ref, train_sources=[write_jsonl(self.d / "exp_tr.jsonl", t_exp_rows)])
    def test_r15_scalar_template_id_collections_cannot_char_split_bypass(self):
        dev = make_items(20, "r15-tid-dev", seed=7001)
        for it in dev:
            it["template_id"] = "fam-ok"
        dev[0]["template_id"] = "fam-train"
        ref = make_items(5, "r15-tid-ref", seed=7002, total_strata="A")
        for kw in ({"train_template_ids": "fam-train"}, {"taskgen_template_ids": "fam-train"}):
            with self.assertRaises(ValueError):
                pool_mod.build_pool(dict(self.cfg, template_firewall=[]), dev_items=dev, test_624_items=ref, train_sources=[self._train_file()], **kw)
        cfg_b = dict(self.cfg, template_firewall=[], forbidden_template_ids="fam-train")
        with self.assertRaises(ValueError):
            pool_mod.build_pool(cfg_b, dev_items=dev, test_624_items=ref, train_sources=[self._train_file()])

    def test_r15_negative_fractional_and_bool_quotas_refused_exact_compensated_trigger(self):
        src25 = make_items(25, "r15-q25", seed=7101)
        cfg_neg = dict(self.cfg, strata=dict(self.cfg["strata"], A=-1, B=16), partition_counts={"dev_160": 160}, template_firewall=[])
        with self.assertRaises(ValueError) as cm:
            pool_mod.build_pool(cfg_neg, dev_items=src25, test_624_items=make_items(5, "r15-qref", seed=7102, total_strata="A"), train_sources=[self._train_file()])
        self.assertIn("quota", str(cm.exception).lower())
        for badq in (20.5, True, "20"):
            cfg_q = dict(self.cfg, strata=dict(self.cfg["strata"], A=badq), template_firewall=[])
            with self.assertRaises(ValueError):
                pool_mod.build_pool(cfg_q, dev_items=src25, test_624_items=make_items(5, "r15-qref2", seed=7103, total_strata="A"), train_sources=[self._train_file()])

    def test_r15_load_source_file_hashes_exact_bytes_read_and_handles_crlf(self):
        rows = [{"id": "é-1", "prompt": "unicode prompt alpha beta gamma", "stratum": "A"}, {"id": "é-2", "prompt": "second unicode prompt delta", "stratum": "A"}]
        raw_b = ("\r\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\r\n").encode("utf-8")
        fp = Path(self.d) / "crlf_utf8.jsonl"
        fp.write_bytes(raw_b)
        items, sha = pool_mod.load_source_file(fp)
        self.assertEqual(sha, hashlib.sha256(raw_b).hexdigest())
        self.assertEqual(sha, pool_mod.file_sha256(fp))
        self.assertEqual(len(items), 2)
    def test_r16_non_string_prompt_values_refused_no_str_laundering(self):
        tr_path = write_jsonl(self.d / "r16_ok_train.jsonl", [{"id": "ok-tr", "prompt": "clean token bearing training words"}])
        ref = make_items(5, "r16-ref", seed=9201, total_strata="A")
        for bad_p in (["alpha", "beta"], 123, True, {"text": "alpha"}):
            # file train row malformed
            bad_tr = write_jsonl(self.d / f"r16_badtr_{type(bad_p).__name__}.jsonl", [{"id": "b1", "prompt": bad_p}])
            with self.assertRaises(ValueError):
                pool_mod.build_pool(dict(self.cfg, template_firewall=[]), dev_items=make_items(20, "r16-dev", seed=9202), test_624_items=ref, train_sources=[str(bad_tr)])
            # direct dev_items malformed
            d_bad = make_items(20, "r16-dev2", seed=9203)
            d_bad[0]["prompt"] = bad_p
            with self.assertRaises(ValueError):
                pool_mod.build_pool(dict(self.cfg, template_firewall=[]), dev_items=d_bad, test_624_items=ref, train_sources=[str(tr_path)])
            # direct test_624_items malformed
            with self.assertRaises(ValueError):
                pool_mod.build_pool(dict(self.cfg, template_firewall=[]), dev_items=make_items(20, "r16-dev3", seed=9204), test_624_items=[{"id": "h", "prompt": bad_p}] + ref[:4], train_sources=[str(tr_path)])
    def test_r17_nonfinite_threshold_strings_and_floats_fail_closed(self):
        dev = make_items(20, "r17-th-dev", seed=9301)
        ref = make_items(5, "r17-th-ref", seed=9302, total_strata="A")
        for bad_v in ("nan", "inf", float("nan"), float("inf"), float("-inf"), True):
            for key in ("shingle_jaccard_threshold", "tfidf_max_cosine"):
                with self.assertRaises(ValueError):
                    pool_mod.build_pool(dict(self.cfg, template_firewall=[], **{key: bad_v}), dev_items=dev, test_624_items=ref, train_sources=[self._train_file()])
        for bad_t in (float("nan"), float("inf"), "nan", True):
            with self.assertRaises(ValueError):
                pool_mod.check_decontamination([{"id": "d", "prompt": "alpha beta gamma delta"}], [{"id": "r", "prompt": "alpha beta gamma delta"}], 16, bad_t)

    def test_r17_multilingual_cjk_near_duplicates_caught_by_similarity_firewalls(self):
        cjk_body = "输入验证边界检查与路径遍历防御审计规则集用于验证训练样本的安全性测试段落"
        # Exact reviewer trigger shape: leading ASCII markers x vs y differing, shared long CJK body, distinct IDs and hashes
        dev = make_items(20, "r17-cjk-dev", seed=9401)
        dev[0]["prompt"] = "x " + cjk_body * 3
        held = make_items(5, "r17-cjk-held", seed=9402, total_strata="A")
        held[0]["prompt"] = "y " + cjk_body * 3
        # Ensure normalized prompt hashes and skeleton hashes differ (same exact conditions reviewer cited)
        assert pool_mod.prompt_sha256(dev[0]["prompt"]) != pool_mod.prompt_sha256(held[0]["prompt"])
        assert pool_mod.skeleton_sha256(dev[0]["prompt"]) != pool_mod.skeleton_sha256(held[0]["prompt"])
        with self.assertRaises(ValueError) as cm:
            pool_mod.build_pool(dict(self.cfg, template_firewall=[]), dev_items=dev, test_624_items=held, train_sources=[self._train_file()])
        msg = str(cm.exception).lower()
        self.assertTrue("decontamination" in msg or "tf-idf" in msg, msg)
        # Pure CJK token-bearing prompt is ALSO recognized as token-bearing (tokens() non-empty)
        self.assertTrue(len(pool_mod.tokens(cjk_body)) > 10)
        self.assertTrue(len(pool_mod.tokens(cjk_body)) > 10)
    def test_r18_non_bmp_cjk_extb_bodies_caught_by_similarity_firewalls(self):
        c = "\U00020000" * 100
        a, b = "x " + c, "y " + c
        toks_a = pool_mod.tokens(a)
        self.assertGreater(len(toks_a), 50)
        # Direct TF-IDF cosine and shingle similarity must now be high, not 0.336/0
        cos_over, _ = pool_mod.max_tfidf_cosine([a], [b])
        self.assertGreater(cos_over, 0.75, cos_over)
        dev = make_items(20, "r18-extb-dev", seed=9501)
        dev[0]["prompt"] = a
        held = make_items(5, "r18-extb-ref", seed=9502, total_strata="A")
        held[0]["prompt"] = b
        with self.assertRaises(ValueError):
            pool_mod.build_pool(dict(self.cfg, template_firewall=[]), dev_items=dev, test_624_items=held, train_sources=[self._train_file()])

    def test_r18_default_config_paths_repo_relative_and_root_resolved(self):
        # Fully HERMETIC: never assert existence of real sibling ../sec-battery on the host filesystem.
        # Test repo-relative config strings AND _resolve_cfg_path against a temporary sibling tree with patched ROOT.
        import os
        cfg_j = json.loads((Path(__file__).resolve().parent.parent / "config" / "dev160.json").read_text(encoding="utf-8"))
        for key in ("source_battery_path", "final_test_pool_path"):
            self.assertNotIn(":\\", cfg_j[key])
            self.assertFalse(Path(cfg_j[key]).is_absolute(), f"{key} must be relative, got {cfg_j[key]}")
        for p_s in cfg_j["train_prompt_sources"]:
            self.assertFalse(Path(p_s).is_absolute(), f"train path must be relative, got {p_s}")
        with tempfile.TemporaryDirectory() as tmp_root:
            tmp_root_p = Path(tmp_root)
            fake_repo = tmp_root_p / "sec-training"
            fake_repo.mkdir()
            rel_test = cfg_j["source_battery_path"]
            rel_ft = cfg_j["final_test_pool_path"]
            rel_tr = cfg_j["train_prompt_sources"][0]
            for rel in {rel_test, rel_ft, rel_tr}:
                resolved = Path(rel)
                abs_under_tmp_sibling = (fake_repo / resolved).resolve()
                # Only create inside our temp sibling tree (guard no escape outside tmp_root)
                self.assertTrue(str(abs_under_tmp_sibling).startswith(str(tmp_root_p.resolve())))
                abs_under_tmp_sibling.parent.mkdir(parents=True, exist_ok=True)
                abs_under_tmp_sibling.write_text('{"items": []}', encoding="utf-8")
            old_root = pool_mod.ROOT
            self.addCleanup(setattr, pool_mod, "ROOT", old_root)
            pool_mod.ROOT = fake_repo
            for rel in {rel_test, rel_ft, rel_tr}:
                rp = pool_mod._resolve_cfg_path(rel)
                self.assertTrue(str(Path(rp).resolve()).startswith(str(tmp_root_p.resolve())), rp)
                self.assertTrue(Path(rp).is_file(), rp)
            with tempfile.TemporaryDirectory() as other_cwd:
                old_cwd = os.getcwd()
                try:
                    os.chdir(other_cwd)
                    self.assertEqual(pool_mod._resolve_cfg_path(rel_test),
                                     str(Path(pool_mod._resolve_cfg_path(rel_test)).resolve()))
                    self.assertTrue(Path(pool_mod._resolve_cfg_path(rel_test)).is_file())
                finally:
                    os.chdir(old_cwd)
    def test_r19_thresholds_above_one_or_negative_fail_closed(self):
        dev = make_items(20, "r19-th-dev", seed=9601)
        ref = make_items(5, "r19-th-ref", seed=9602, total_strata="A")
        for bad_v in (1.1, 1.5, -0.1, "1.1"):
            for key in ("shingle_jaccard_threshold", "tfidf_max_cosine"):
                with self.assertRaises(ValueError):
                    pool_mod.build_pool(dict(self.cfg, template_firewall=[], **{key: bad_v}), dev_items=dev, test_624_items=ref, train_sources=[self._train_file()])
            with self.assertRaises(ValueError):
                pool_mod.check_decontamination([{"id": "d", "prompt": "a b c d e f g h i j k l m n o p q r"}], [{"id": "r", "prompt": "a b c d e f g h i j k l m n o p q r"}], 16, bad_v)
        # Boundary values 0.0 and 1.0 accepted as domain-valid (1.0 allows distinct pools)
        pool_mod.check_decontamination([{"id": "d1", "prompt": "alpha beta gamma delta"}], [{"id": "r1", "prompt": "omega sigma theta zeta"}], 2, 1.0)

    def test_r19_general_feature_collapse_uF900_thai_and_long_ascii_blocked(self):
        for ch in ("\uf900", "\u0e01", "z"):
            body = ch * 100
            a, b = "x " + body, "y " + body
            self.assertTrue(pool_mod.tokens(a))
            cos_v, _ = pool_mod.max_tfidf_cosine([a], [b])
            self.assertGreater(cos_v, 0.8, (ch, cos_v))
            dev = make_items(20, "r19-gen-dev", seed=9701)
            dev[0]["prompt"] = a
            held = make_items(5, "r19-gen-ref", seed=9702, total_strata="A")
            held[0]["prompt"] = b
            with self.assertRaises(ValueError):
                pool_mod.build_pool(dict(self.cfg, template_firewall=[]), dev_items=dev, test_624_items=held, train_sources=[self._train_file()])
        # Short sequence token_shingles never collapses to one whole-sequence tuple
        sh_a = pool_mod.token_shingles("alpha beta", 16)
        sh_b = pool_mod.token_shingles("gamma beta", 16)
        self.assertGreater(len(sh_a), 1)
        self.assertGreater(pool_mod.jaccard(sh_a, sh_b), 0.0)

    def test_r19_manifest_md_and_json_text_exact_parity_for_all_dev_rows(self):
        jdoc = json.loads((Path(__file__).resolve().parent.parent / "docs" / "remediation_manifest.json").read_text(encoding="utf-8"))
        md_txt = (Path(__file__).resolve().parent.parent / "docs" / "REMEDIATION_MANIFEST.md").read_text(encoding="utf-8")
        blocks = md_txt.split("\n\n- **ID:** ")
        md_ids = [b.split("\n", 1)[0].strip() for b in blocks[1:] if b.startswith("DEV160-")]
        json_ids = [str(e["id"]) for e in jdoc["entries"] if str(e.get("id", "")).startswith("DEV160-")]
        self.assertEqual(len(md_ids), len(set(md_ids)), f"duplicate MD IDs present: {md_ids}")
        self.assertEqual(len(json_ids), len(set(json_ids)), f"duplicate JSON IDs present: {json_ids}")
        self.assertEqual(set(md_ids), set(json_ids), f"MD-only={set(md_ids)-set(json_ids)} JSON-only={set(json_ids)-set(md_ids)}")
        self.assertEqual(len(md_ids), len(json_ids))
        bmap = {b.split("\n", 1)[0].strip(): b for b in blocks[1:] if b.startswith("DEV160-")}
        self.assertEqual(set(bmap.keys()), set(json_ids))
        for e in jdoc["entries"]:
            rid = str(e.get("id", ""))
            if rid.startswith("DEV160-"):
                self.assertIn(rid, bmap)
                b = bmap[rid]
                self.assertEqual(b.rstrip("\n").splitlines(),
                                 [rid, f"- **File:** {e.get('file', '')}", f"- **Finding:** {e['finding']}", f"- **Fix:** {e['fix']}"])
    def test_r20_shared_15_token_header_plus_unique_16th_word_cannot_launder_past_firewalls(self):
        header = "alpha bravo charlie delta echo foxtrot golf hotel india juliet kilo lima mike november oscar"
        # 160 unique pure-alpha 6-char 16th tokens for dev, distinct ones for held-out and train
        def w16(k):
            return "".join(chr(97 + (k // (26 ** j)) % 26) for j in range(6))
        dev = []
        for si, s in enumerate("ABCDEFGH"):
            for j in range(20):
                k = si * 20 + j
                dev.append({"id": f"d15-{k}", "stratum": s, "prompt": f"{header}\n\n{w16(k)}"})
        held = [{"id": f"h15-{i}", "prompt": f"{header}\n\n{w16(1000 + i)}"} for i in range(6)]
        tr_rows = [{"id": f"tr15-{i}", "prompt": f"{header}\n\n{w16(2000 + i)}"} for i in range(20)]
        tr_p = write_jsonl(self.d / "shared_hdr_train.jsonl", tr_rows)
        # Direct TF-IDF on header-sharing prompts without explicit prefix must be HIGH (not stripped to 0)
        cos_v, _ = pool_mod.max_tfidf_cosine([dev[0]["prompt"]], [held[0]["prompt"]])
        self.assertGreater(cos_v, 0.75, cos_v)  # shipped tfidf_max_cosine refusal cap
        # Full build with shipped shingle=0.6 and tfidf=0.75 thresholds must REFUSE
        cfg_ship = dict(self.cfg, template_firewall=[], shingle_ngram_tokens=16, shingle_jaccard_threshold=0.6, tfidf_max_cosine=0.75)
        with self.assertRaises(ValueError):
            pool_mod.build_pool(cfg_ship, dev_items=dev, test_624_items=held, train_sources=[str(tr_p)])
    def test_r22_nfc_canonical_equivalence_uniform_across_all_features(self):
        # Reviewer exact pair: U+F900 (canonical decomposition U+8C48) vs U+8C48 — written with escapes only
        a = "\uF900" * 100
        b = "\u8C48" * 100
        self.assertNotEqual(a, b)  # distinct raw code points before normalization
        self.assertEqual(pool_mod.prompt_sha256(a), pool_mod.prompt_sha256(b))
        self.assertEqual(pool_mod.skeleton_sha256(a), pool_mod.skeleton_sha256(b))
        self.assertEqual(pool_mod.tokens(a), pool_mod.tokens(b))
        self.assertGreater(pool_mod.jaccard(pool_mod.token_shingles(a, 16), pool_mod.token_shingles(b, 16)), 0.8)
        self.assertGreater(pool_mod.max_tfidf_cosine([a], [b])[0], 0.99)
        # Template firewall must also catch canonically equivalent template text
        a_t = a[:50] + " " + a[50:]
        b_t = b[:50] + " " + b[50:]
        tpl_py = Path(self.d) / "nfc_tpl.py"
        tpl_py.write_text(f'T = "{a_t}"\n', encoding="utf-8")
        fw = pool_mod.check_template_firewall([{"id": "d-nfc", "prompt": b_t}], [str(tpl_py)])
        self.assertFalse(fw["ok"], fw)
        # Full build with dev prompt a and held-out prompt b must refuse via decontamination
        dev = make_items(20, "r22-nfc-dev", seed=9801)
        dev[0] = {"id": "d-nfc-dev", "prompt": a, "stratum": dev[0]["stratum"]}
        held = make_items(5, "r22-nfc-held", seed=9802, total_strata="A")
        held[0] = {"id": "h-nfc-held", "prompt": b}
        with self.assertRaises(ValueError):
            pool_mod.build_pool(dict(self.cfg, template_firewall=[]), dev_items=dev, test_624_items=held, train_sources=[self._train_file()])
    def test_r24_combined_external_test_624_refs_checked_not_silently_discarded(self):
        src = make_items(25, "r24-comb-src", seed=9811)  # 25 per stratum = 200 source rows -> remainder 40 (non-empty!)
        sp = write_jsonl(self.d / "r24_comb.jsonl", src)
        quotas = dict(self.cfg["strata"], A=25, B=19, C=19, D=19, E=20, F=20, G=19, H=19)
        self.assertEqual(sum(quotas.values()), 160)
        # All 25 stratum-A items selected (quota=25), remainder = 200-160 = 40 non-empty -> never hits empty-reference guard
        cfg_c = dict(self.cfg, strata=quotas, partition_counts={"dev_160": 160, "test_464": 40}, template_firewall=[])
        a_items = [x for x in src if x["stratum"] == "A"]
        self.assertEqual(len(a_items), 25)

        # 1) External ref shares ID with a guaranteed-selected A dev item -> exact branch-specific message
        ext_id = [{"id": a_items[0]["id"], "prompt": "completely distinct external held-out wording zqx wvk mnb"}] + [
            {"id": f"ex-id-{i}", "prompt": f"distinct external held line {i} unique words abc def"} for i in range(1, 6)]
        with self.assertRaises(ValueError) as cm_id:
            pool_mod.build_pool(cfg_c, source_path=sp, allow_split_from_624=True, test_624_items=ext_id, train_sources=[self._train_file()])
        self.assertIn("dev IDs overlap", str(cm_id.exception), str(cm_id.exception))

        # 2) External ref has different ID but exact prompt SHA of a guaranteed-selected A dev row -> exact branch message
        ext_sha = [{"id": "ext-other-id-1", "prompt": a_items[1]["prompt"]}] + [
            {"id": f"ex-sha-{i}", "prompt": f"another disjoint held-out line {i} text mnb qwe"} for i in range(1, 6)]
        with self.assertRaises(ValueError) as cm_sha:
            pool_mod.build_pool(cfg_c, source_path=sp, allow_split_from_624=True, test_624_items=ext_sha, train_sources=[self._train_file()])
        self.assertIn("prompt SHA-256 overlaps", str(cm_sha.exception), str(cm_sha.exception))

        # 3) Disjoint external refs (5 items) on 40-item remainder -> succeeds and checked count reports 45 (not 40) while test_464 stays 40
        ext_ok = [{"id": f"ex-ok-{i}", "prompt": f"clean external reference row {i} with distinct vocabulary zzz uuu iii ooo ppp"} for i in range(5)]
        p_ok = pool_mod.build_pool(cfg_c, source_path=sp, allow_split_from_624=True, test_624_items=ext_ok, train_sources=[self._train_file()])
        self.assertEqual(p_ok["partition"]["test_464"], 40)
        self.assertEqual(len(p_ok["partition"]["test_464_ids"]), 40)
        self.assertEqual(p_ok["partition"]["test_624_checked"], 45)
    def test_r26_container_valued_ids_and_template_ids_rejected(self):
        with self.assertRaises(ValueError):
            pool_mod.item_id({"id": {"a": 1, "b": 2}})
        dev = make_items(20, "r26-id-dev", seed=9901)
        ref = make_items(5, "r26-id-ref", seed=9902, total_strata="A")
        with self.assertRaises(ValueError):
            pool_mod.build_pool(dict(self.cfg, template_firewall=[]), dev_items=dev, test_624_items=[{"id": {"x": 1}, "prompt": "valid held prompt words here"}] + ref[1:], train_sources=[self._train_file()])
        dev_bad_tid = [dict(d) for d in dev]
        dev_bad_tid[0]["template_id"] = {"a": 1, "b": 2}
        with self.assertRaises(ValueError):
            pool_mod.build_pool(dict(self.cfg, template_firewall=[]), dev_items=dev_bad_tid, test_624_items=ref, train_sources=[self._train_file()], train_template_ids=[{"b": 2, "a": 1}])
    def _load_eval_cfg(self):
        cfg_path = Path(__file__).resolve().parent.parent / "config" / "dev160.json"
        return json.loads(cfg_path.read_text(encoding="utf-8"))
    def test_r28_reference_prompt_guards_cover_external_and_extra_refs(self):
        src = make_items(25, "r28-comb", seed=9910)
        sp = write_jsonl(self.d / "r28_comb.jsonl", src)
        cfg_c = dict(self.cfg, template_firewall=[])
        with self.assertRaises(ValueError):
            pool_mod.build_pool(cfg_c, source_path=sp, allow_split_from_624=True,
                                test_624_items=[{"id": "blank-ext", "prompt": ""}], train_sources=[self._train_file()])
        dev = make_items(20, "r28-dev", seed=9911)
        ref = make_items(5, "r28-ref", seed=9912)
        with self.assertRaises(ValueError):
            pool_mod.build_pool(cfg_c, dev_items=dev, test_624_items=ref,
                                extra_ref_items=[{"id": "blank-extra", "prompt": "   "}], train_sources=[self._train_file()])

    def test_r28_promotion_gate_rejects_malformed_nested_mappings_cleanly(self):
        # Exact reviewer 20-vs-0 false-promotion trigger for explicit promotion=None
        strong_cand = {"pass": [1] * 20, "runaway_rate": 0.0}
        strong_base = {"pass": [0] * 20, "runaway_rate": 0.1}
        base_cfg = self._load_eval_cfg()
        res_none = eval_mod.promotion_gate(strong_cand, strong_base, dict(base_cfg, promotion=None))
        self.assertIsInstance(res_none, dict)
        self.assertFalse(res_none["pass"])
        for bad in (None, [], True, "bad"):
            res = eval_mod.promotion_gate(strong_cand, strong_base, dict(base_cfg, promotion=bad))
            self.assertIsInstance(res, dict)
            self.assertFalse(res["pass"])
            for bad_bs in (None, True, [1], "x"):
                res_b = eval_mod.promotion_gate(strong_cand, strong_base, dict(base_cfg, promotion=base_cfg["promotion"], bootstrap=bad_bs))
                self.assertIsInstance(res_b, dict)
                self.assertFalse(res_b["pass"])
        # Direct statistical helper never dereferences a None/non-dict bootstrap mapping
        ci_res = eval_mod.paired_bootstrap_ci([0.1, 0.2, -0.05, 0.3], n_resamples=50, cfg={"bootstrap": None})
        self.assertIsInstance(ci_res, dict)

    def test_r28_short_shingle_emits_unigrams_and_adjacent_bigrams(self):
        sh = pool_mod.token_shingles("alpha beta", 16)
        self.assertIn(("alpha",), sh)
        self.assertIn(("beta",), sh)
        self.assertIn(("alpha", "beta"), sh)
        self.assertTrue(any(isinstance(g, tuple) and len(g) == 2 and g[0] == "~c4~" for g in sh))
    def test_r30_strict_optin_bool_and_validate_pool_quota_symmetry(self):
        src = make_items(20, "r30-comb", seed=9930)
        sp = write_jsonl(self.d / "r30_comb.jsonl", src)
        cfg_c = dict(self.cfg, template_firewall=[])
        for bad_flag in ("False", "no", 1, 0, None):
            with self.assertRaises(ValueError):
                pool_mod.build_pool(cfg_c, source_path=sp, allow_split_from_624=bad_flag, train_sources=[self._train_file()])
        # Valid baseline pool passes validate_pool, malformed quota types rejected identically to build_pool
        dev = make_items(20, "r30-dev", seed=9931)
        ref = make_items(5, "r30-ref", seed=9932)
        p = pool_mod.build_pool(dict(self.cfg, template_firewall=[]), dev_items=dev, test_624_items=ref, train_sources=[self._train_file()])
        self.assertTrue(pool_mod.validate_pool(p, config=dict(self.cfg, template_firewall=[]))["ok"])
        for bad_q in (20.5, "20", True, -1):
            bad_cfg = dict(self.cfg, strata=dict(self.cfg["strata"], A=bad_q))
            self.assertFalse(pool_mod.validate_pool(p, config=bad_cfg)["ok"])
    def test_r31_bootstrap_tail_resolution_and_gate_selector_cfg_guards(self):
        base_cfg = self._load_eval_cfg()
        cfg_one = dict(base_cfg, bootstrap=dict(base_cfg["bootstrap"], seed=1))
        r_deg = eval_mod.promotion_gate({"item_scores": [0.08, 0.0], "runaway_rate": 0.0},
                                        {"item_scores": [0.0, 0.0], "runaway_rate": 0.1}, cfg_one, n_resamples=1)
        self.assertIsInstance(r_deg, dict)
        self.assertFalse(r_deg["pass"])
        for bad_b in (1, 2):
            with self.assertRaises(ValueError):
                eval_mod.paired_bootstrap_ci([0.08, 0.0], n_resamples=bad_b, seed=1, ci_alpha=0.05)
        ok_b = eval_mod.paired_bootstrap_ci([0.1, 0.2, -0.05, 0.3], n_resamples=50, ci_alpha=0.05)
        self.assertIsInstance(ok_b, dict)
        gc = {"pass1": 0.6, "runaway_rate": 0.02, "veto_failure": 0.0, "p95_tokens": 500}
        gb = {"pass1": 0.5, "runaway_rate": 0.1, "veto_failure": 0.0, "p95_tokens": 900}
        for bad_cfg in (None, [], True):
            gd = eval_mod.gate_decision(gc, gb, bad_cfg)
            self.assertIsInstance(gd, dict)
            self.assertFalse(gd["pass"])
            sp = eval_mod.select_prompt({}, bad_cfg)
            self.assertEqual(sp["selected"], "empty")
        ssp = eval_mod.select_system_prompt({}, ["bad"])
        self.assertEqual(ssp["selected"], "empty")
        self.assertIsInstance(eval_mod.select_system_prompt({}), dict)
    def test_r32_utf8_bom_sources_parse_cleanly_and_bad_jsonl_raises_poolerror(self):
        import hashlib as _hl
        rows = [{"id": f"bom-{i}", "prompt": f"unique security prompt text number {i} cwe", "stratum": "A"} for i in range(3)]
        raw_arr = b"\xef\xbb\xbf" + json.dumps(rows).encode("utf-8")
        p_arr = Path(self.d) / "bom_arr.json"
        p_arr.write_bytes(raw_arr)
        it_arr, sha_arr = pool_mod.load_source_file(p_arr)
        self.assertEqual(len(it_arr), 3)
        self.assertEqual(sha_arr, _hl.sha256(raw_arr).hexdigest())
        raw_jl = b"\xef\xbb\xbf" + ("\n".join(json.dumps(r) for r in rows) + "\n").encode("utf-8")
        p_jl = Path(self.d) / "bom_jl.jsonl"
        p_jl.write_bytes(raw_jl)
        it_jl, sha_jl = pool_mod.load_source_file(p_jl)
        self.assertEqual(len(it_jl), 3)
        self.assertEqual(sha_jl, _hl.sha256(raw_jl).hexdigest())
        bad_p = Path(self.d) / "bad.jsonl"
        bad_p.write_text('{"id": "ok-1", "prompt": "valid prompt text here"}\n{not valid json line\n', encoding="utf-8")
        with self.assertRaises(pool_mod.PoolError):
            pool_mod.load_source_file(bad_p)
        self.assertTrue(issubclass(pool_mod.PoolError, Exception))

























class TestDev160Eval(unittest.TestCase):
    def setUp(self):
        self.cfg = eval_mod.load_config()

    def test_compute_metrics_and_runaway(self):
        recs = [{"passed": True, "tokens": 100, "answer": "a"},
                {"passed": False, "tokens": 8192, "answer": "b", "veto": True},
                {"passed": False, "tokens": 50, "answer": "  "},
                {"passed": True, "tokens": 9000, "answer": "ok"}]
        m = eval_mod.compute_metrics(recs, self.cfg)
        self.assertAlmostEqual(m["pass1"], 0.5)
        self.assertAlmostEqual(m["runaway_rate"], 0.75)
        self.assertAlmostEqual(m["veto_failure"], 0.25)
        self.assertEqual(m["median_tokens"], 4146.0)
        self.assertEqual(m["p95_tokens"], 9000)

    def test_mcnemar_exact_binary_only(self):
        with self.assertRaises(ValueError):
            eval_mod.mcnemar_exact_pvalue([0.25], [0.0])
        with self.assertRaises(ValueError):
            eval_mod.mcnemar_exact_pvalue([0.25])
        with self.assertRaises(ValueError):
            eval_mod.mcnemar_exact_pvalue([1, 0, 0.75], [0, 1, 0])
        p_one = eval_mod.mcnemar_exact_pvalue([1] * 20, [0] * 20, alternative="one_sided")
        p_two = eval_mod.mcnemar_exact_pvalue([1] * 20, [0] * 20, alternative="two_sided")
        self.assertAlmostEqual(p_one, 0.5 ** 20, places=18)
        self.assertAlmostEqual(p_two, 2 * 0.5 ** 20, places=18)
        p_both = eval_mod.mcnemar_exact_pvalue([1] * 10, [0] * 10, alternative="two-sided")
        self.assertGreater(p_both, p_one)
        # b=2 candidate wins, c=5 base wins (candidate worse): improvement ('one_sided'/'greater') tail P(X>=2) = 120/128; regression ('less') tail P(X<=2) = 29/128 (distinct)
        self.assertAlmostEqual(eval_mod.mcnemar_exact_pvalue([1, 1, 0, 0, 0, 0, 0],
                                                            [0, 0, 1, 1, 1, 1, 1],
                                                            alternative="one_sided"), 120 / 128)
        self.assertAlmostEqual(eval_mod.mcnemar_exact_pvalue([1, 1, 0, 0, 0, 0, 0],
                                                            [0, 0, 1, 1, 1, 1, 1],
                                                            alternative="less"), 29 / 128)

    def test_avg4_bootstrap_and_permutation(self):
        rolls = [[{"passed": i % 4 != 0, "tokens": 100, "answer": "x"} for _ in range(4)] for i in range(160)]
        a4 = eval_mod.avg_at_k(rolls, self.cfg)
        self.assertEqual(a4["n_rollouts"], 640)
        self.assertAlmostEqual(a4["mean_pass1"], 0.75)
        self.assertEqual(self.cfg["bootstrap"]["n_resamples"], 10000)

        deltas = [0.25] * 120 + [0.5] * 40
        b1 = eval_mod.paired_bootstrap_ci(deltas, n_resamples=2000, seed=7)
        b2 = eval_mod.paired_bootstrap_ci(deltas, n_resamples=2000, seed=7)
        self.assertEqual(b1, b2)
        mean_d = b1.get("mean_delta", b1.get("mean"))
        lo = b1.get("lo", b1["ci"][0])
        self.assertAlmostEqual(mean_d, 0.3125)
        self.assertGreater(lo, 0.0)

        p_strong = eval_mod.paired_permutation_pvalue(deltas, n_permutations=2000, seed=7)
        p_zero = eval_mod.paired_permutation_pvalue([0.25] * 50 + [-0.25] * 50, n_permutations=2000, seed=7)
        self.assertLess(p_strong, 0.05)
        self.assertEqual(p_zero, 1.0)
        p_zero_gt = eval_mod.paired_permutation_pvalue([0.25] * 50 + [-0.25] * 50, n_permutations=2000, seed=7, alternative="greater")
        self.assertTrue(0.2 < p_zero_gt < 0.8, p_zero_gt)
        self.assertEqual(p_strong, eval_mod.paired_permutation_pvalue(deltas, n_permutations=2000, seed=7))

    def test_promotion_gate_stat_branches_and_runaway_bounds(self):
        base = {"pass": [0] * 160, "runaway_rate": 0.10, "avg4_pass1": 0.30}
        cand_bin = {"pass": [1] * 40 + [0] * 120, "runaway_rate": 0.04, "avg4_pass1": 0.25}
        pg_bin = eval_mod.promotion_gate(cand_bin, base, self.cfg)
        self.assertTrue(pg_bin["pass"], pg_bin["reasons"])
        self.assertLess(pg_bin["mcnemar"]["one_sided"], 0.05)

        # continuous avg@4 fractional item means -> bootstrap/permutation, never McNemar on fractions
        cand_avg = {"item_scores": [0.5] * 100 + [0.75] * 60, "runaway_rate": 0.03}
        base_avg = {"item_scores": [0.25] * 100 + [0.25] * 60, "runaway_rate": 0.10}
        pg_avg = eval_mod.promotion_gate(cand_avg, base_avg, self.cfg)
        self.assertTrue(pg_avg["pass"], pg_avg["reasons"])
        self.assertIsNone(pg_avg.get("mcnemar"))

        # fractional values inside pass list must NOT be fed to McNemar or crash
        cand_frac_pass = {"pass": [0.25] * 160, "runaway_rate": 0.03}
        pg_fp = eval_mod.promotion_gate(cand_frac_pass, {"pass": [0.0] * 160, "runaway_rate": 0.10}, self.cfg)
        self.assertIsNone(pg_fp.get("mcnemar"), pg_fp)
        self.assertTrue(pg_fp["pass"], pg_fp["reasons"])

        # runaway relative reduction <50% fails even with statistical win
        self.assertFalse(eval_mod.promotion_gate(cand_bin, dict(base, runaway_rate=0.07), self.cfg)["pass"])
        # observed runaway >6% (e.g. 12/160=7.5%) fails; 9/160 = 5.625% passes abs bound
        self.assertFalse(eval_mod.promotion_gate(dict(cand_bin, runaway_rate=0.075),
                                                dict(base, runaway_rate=0.2), self.cfg)["pass"])
        self.assertTrue(eval_mod.promotion_gate(dict(cand_bin, runaway_rate=9 / 160),
                                               dict(base, runaway_rate=0.2), self.cfg)["pass"])
        self.assertFalse(eval_mod.absolute_2pct_on_624(3, 160))
        self.assertTrue(eval_mod.absolute_2pct_on_624(12, 624))
        self.assertFalse(eval_mod.absolute_2pct_on_624(13, 624))

    def test_gate_decision_and_missing_metrics_never_raise(self):
        g_missing = eval_mod.gate_decision({}, {}, self.cfg)
        self.assertFalse(g_missing["pass"])
        self.assertTrue(g_missing["reasons"])
        p_missing = eval_mod.promotion_gate({}, {}, self.cfg)
        self.assertFalse(p_missing["pass"])
        self.assertTrue(p_missing["reasons"])
        cand = {"pass1": 0.6, "runaway_rate": 0.02, "veto_failure": 0.0, "p95_tokens": 500}
        base = {"pass1": 0.5, "runaway_rate": 0.1, "veto_failure": 0.01, "p95_tokens": 900}
        self.assertTrue(eval_mod.gate_decision(cand, base, self.cfg)["pass"])
        self.assertFalse(eval_mod.gate_decision(dict(cand, veto_failure=0.5), base, self.cfg)["pass"])

    def test_calibration_checker_tolerances(self):
        base = {s: 0.5 for s in "ABCDEFGH"}
        self.assertTrue(eval_mod.calibration_check({s: 0.54 for s in "ABCDEFGH"}, base, self.cfg)["pass"])
        self.assertFalse(eval_mod.calibration_check({s: 0.60 for s in "ABCDEFGH"}, base, self.cfg)["pass"])
        # stratum delta exactly 10pp passes, >10pp fails even if mean still within 5pp
        s10 = dict(base, A=0.60)
        s11 = dict(base, A=0.61)
        self.assertTrue(eval_mod.calibration_check(s10, base, self.cfg)["pass"])
        r11 = eval_mod.calibration_check(s11, base, self.cfg)
        self.assertFalse(r11["pass"])
        self.assertTrue(r11["miscalibration_report"])
        self.assertFalse(r11["strata"]["A"]["ok"])

    def test_three_decode_tracks_and_ngram_loop(self):
        three = " ".join(["w1", "w2", "w3", "w4", "w5", "w6", "w7", "w8"] * 3)
        four = " ".join(["w1", "w2", "w3", "w4", "w5", "w6", "w7", "w8"] * 4)
        self.assertFalse(eval_mod.ngram_loop(three, 8, 4))
        self.assertTrue(eval_mod.ngram_loop(four, 8, 4))
        rt = [{"passed": True, "tokens": 4096, "answer": "x", "text": four},
              {"passed": False, "tokens": 8192, "answer": "", "text": three}]
        out = eval_mod.all_tracks({"routine_unbudgeted": rt, "promotion_unbudgeted": rt,
                                   "user_budget_2048": rt}, self.cfg)
        r = out["routine_unbudgeted"]
        self.assertEqual(r["track"], "routine_unbudgeted")
        self.assertEqual(r["gt4k_rate"], 0.5)  # >4k strict: 4096 excluded, 8192 included
        self.assertEqual(r["gte8k_hit_rate"], 0.5)
        self.assertEqual(r["empty_final_rate"], 0.5)
        self.assertEqual(r["ngram_loop_rate"], 0.5)
        self.assertEqual(out["promotion_unbudgeted"]["track"], "promotion_unbudgeted")
        self.assertEqual(out["promotion_unbudgeted"]["max_tokens"], 16384)
        self.assertEqual(out["user_budget_2048"]["track"], "user_budget_2048")
        self.assertEqual(out["user_budget_2048"]["reasoning_budget"], 2048)

    def test_selection_comparison_budget_12_persistent(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = str(Path(tmp) / "counter.json")
            b = eval_mod.ComparisonBudget(self.cfg, path=path)
            self.assertEqual(b.max, 12)
            self.assertTrue(all(b.allow("stage-x") for _ in range(12)))
            self.assertFalse(b.allow("stage-x"))
            self.assertTrue(b.allow("stage-y"))
            b2 = eval_mod.ComparisonBudget(self.cfg, path=path)
            self.assertFalse(b2.allow("stage-x"))
            pg = eval_mod.promotion_gate({"pass": [1] * 20, "runaway_rate": 0.01},
                                         {"pass": [0] * 20, "runaway_rate": 0.1},
                                         self.cfg, budget=b2, stage_tag="stage-x")
            self.assertFalse(pg["pass"])
            self.assertIn("budget", " ".join(pg["reasons"]).lower())

    def test_select_system_prompt_margin_and_tiebreak(self):
        sc_win = {"empty": {"avg4": 0.50, "p95_tokens": 900},
                  "h4_hel_prim": {"avg4": 0.55, "p95_tokens": 400},
                  "h5_c5prompt": {"avg4": 0.52, "p95_tokens": 700}}
        cand_texts = {"h4_hel_prim": "H4 TEXT", "h5_c5prompt": "H5 TEXT"}
        r_win = eval_mod.select_system_prompt(sc_win, self.cfg, cand_texts)
        self.assertEqual(r_win["selected"], "h4_hel_prim")
        r_small = eval_mod.select_system_prompt(dict(sc_win, h4_hel_prim={"avg4": 0.529}), self.cfg, cand_texts)
        self.assertEqual(r_small["selected"], "empty")
        r_float = eval_mod.select_system_prompt({"empty": 0.5, "h4_hel_prim": 0.528, "h5_c5prompt": 0.4},
                                                self.cfg, cand_texts)
        self.assertEqual(r_float["selected"], "empty")
        # tie on top score between non-empty candidates -> runner-up equal -> margin 0 -> empty
        r_tie = eval_mod.select_system_prompt({"empty": 0.5, "h4_hel_prim": 0.6, "h5_c5prompt": 0.6},
                                              self.cfg, cand_texts)
        self.assertEqual(r_tie["selected"], "empty")

    def test_no_module_level_test_functions(self):
        self.assertFalse([n for n, f in inspect.getmembers(sys.modules[__name__], inspect.isfunction)
                          if n.startswith("test_")])
    def test_t6_mcnemar_direction_and_regression_never_promoted(self):
        # Exact gate reproduction: candidate pass=[0]*160 vs base=[1]*160 with good runaway must FAIL (no regression promotion)
        res = eval_mod.promotion_gate({"pass": [0] * 160, "runaway_rate": 0.05},
                                      {"pass": [1] * 160, "runaway_rate": 0.20}, self.cfg)
        self.assertFalse(res["pass"], res["reasons"])
        pg = eval_mod.mcnemar_exact_pvalue([1] * 20, [0] * 20, alternative="greater")
        pl = eval_mod.mcnemar_exact_pvalue([1] * 20, [0] * 20, alternative="less")
        self.assertLess(pg, 0.001)
        self.assertGreater(pl, 0.99)
        self.assertNotEqual(round(pg, 8), round(pl, 8))
        # Permutation alternatives distinct and direction-correct
        pg_perm = eval_mod.paired_permutation_pvalue([1.0] * 20, n_permutations=2000, seed=3, alternative="greater")
        pl_perm = eval_mod.paired_permutation_pvalue([1.0] * 20, n_permutations=2000, seed=3, alternative="less")
        self.assertLess(pg_perm, 0.05)
        self.assertGreater(pl_perm, 0.95)

    def test_t6_nonroutine_track_runaway_includes_empty_final(self):
        recs = [{"passed": False, "tokens": 10, "answer": "   "}]
        for tr in ("promotion_unbudgeted", "user_budget_2048"):
            m = eval_mod.track_metrics(recs, tr, self.cfg)
            self.assertEqual(m["runaway_rate"], 1.0, tr)

    def test_t6_template_firewall_missing_and_syntax_sources_fail_closed(self):
        with self.assertRaises(ValueError):
            pool_mod.extract_generator_templates(["/definitely/missing/template_src_12345.py"])
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            bad = Path(td) / "bad_syntax.py"
            bad.write_text("def broken(:\n  pass\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                pool_mod.extract_generator_templates([str(bad)])
            with self.assertRaises(ValueError):
                pool_mod.check_template_firewall([{"id": "x", "prompt": "some prompt here"}], [str(bad)])

    def test_t6_shipped_selftests_pass_and_notes_match_nonnull_config(self):
        import subprocess as sp, sys as _s
        root_d = Path(eval_mod.__file__).resolve().parent.parent
        r1 = sp.run([_s.executable, "-m", "ops.dev160_eval", "--selftest"], cwd=str(root_d), capture_output=True, text=True, timeout=90)
        self.assertEqual(r1.returncode, 0, (r1.stdout + r1.stderr)[-600:])
        r2 = sp.run([_s.executable, "-m", "ops.dev160_pool", "--selftest"], cwd=str(root_d), capture_output=True, text=True, timeout=90)
        self.assertEqual(r2.returncode, 0, (r2.stdout + r2.stderr)[-600:])
        cfg = eval_mod.load_config()
        self.assertIsInstance(cfg["system_prompt_candidates"]["h4_hel_prim"], str)
        self.assertIsInstance(cfg["system_prompt_candidates"]["h5_c5prompt"], str)
        self.assertNotIn("are null", cfg.get("_notes", ""))

    def test_t6_comparison_budget_shared_memory_and_atomic_concurrent_file(self):
        import threading
        # No-path fallback shares module _MEM_COUNTER across separate instances (use unique tag so prior runs cannot interfere)
        cfg_mem = dict(self.cfg, comparison_counter_path=None)
        tag = f"shared_mem_tag_{id(self)}"
        self.addCleanup(eval_mod._MEM_COUNTER.pop, tag, None)
        a = eval_mod.ComparisonBudget(cfg_mem)
        b = eval_mod.ComparisonBudget(cfg_mem)
        oks_a = [a.allow(tag) for _ in range(12)]
        oks_b = [b.allow(tag) for _ in range(12)]
        self.assertEqual(sum(1 for x in oks_a + oks_b if x), 12, (oks_a, oks_b))
        self.assertFalse(a.allow(tag) or b.allow(tag))

        # Concurrent multi-instance file-backed cap check: 8 threads x separate instances must produce EXACTLY max=12 True calls
        with tempfile.TemporaryDirectory() as tmp:
            p = str(Path(tmp) / "conc_counter.json")
            budgets = [eval_mod.ComparisonBudget(self.cfg, path=p) for _ in range(8)]
            results = []
            rlock = threading.Lock()
            def worker(bi):
                local_allows = 0
                for _ in range(10):
                    if budgets[bi].allow("conc") and local_allows < 99:
                        local_allows += 1
                with rlock:
                    results.append(local_allows)
            ths = [threading.Thread(target=worker, args=(i,)) for i in range(8)]
            for t in ths: t.start()
            for t in ths: t.join(timeout=30)
            total_true = sum(results)
            self.assertEqual(total_true, 12, f"race exceeded cap: total_true={total_true} per-thread={results}")
            saved = json.loads(Path(p).read_text(encoding="utf-8"))
            self.assertEqual(saved["conc"], 12)
    def test_r2_binary_promotion_requires_significant_mcnemar_only(self):
        from unittest import mock as _m_unused
        pg = eval_mod.promotion_gate({"pass": [1], "runaway_rate": 0.0}, {"pass": [0], "runaway_rate": 0.1}, self.cfg)
        self.assertFalse(pg["pass"], pg["reasons"])

    def test_r2_posix_lock_branch_honors_config_timeout_without_blocking(self):
        import types, time as _t, os as _os
        from unittest import mock as _mock
        import time
        def _always_blocked(fd, flags):
            raise OSError("EWOULDBLOCK simulated holder")
        fake_fcntl = types.ModuleType("fcntl")
        fake_fcntl.LOCK_EX = 2
        fake_fcntl.LOCK_NB = 4
        fake_fcntl.LOCK_UN = 8
        fake_fcntl.flock = _always_blocked
        cfg_fast = dict(self.cfg, comparison_lock_timeout_s=0.15, comparison_lock_poll_s=0.02)
        with tempfile.TemporaryDirectory() as tmp:
            b = eval_mod.ComparisonBudget(cfg_fast, path=str(Path(tmp) / "cnt.json"))
            t0 = _t.monotonic()
            with _mock.patch.object(_os, "name", "posix"), _mock.patch.dict("sys.modules", {"fcntl": fake_fcntl}):
                with self.assertRaises(TimeoutError):
                    b.allow("locked_stage")
            self.assertLess(_t.monotonic() - t0, 3.0)
    def test_r3_single_candidate_selector_never_fabricates_runner_up(self):
        r = eval_mod.select_prompt({"h4_hel_prim": {"avg4": 0.50}}, self.cfg, {"h4_hel_prim": "H4"})
        self.assertEqual(r["selected"], "empty")
        self.assertEqual(r["margin_pp"], 0.0)
        rw = eval_mod.select_system_prompt({"h5_c5prompt": 0.9}, self.cfg)
        self.assertEqual(rw["selected"], "empty")

    def test_r3_malformed_promotion_calls_do_not_consume_budget(self):
        with tempfile.TemporaryDirectory() as td:
            cp = str(Path(td) / "budget.json")
            b = eval_mod.ComparisonBudget(self.cfg, path=cp)
            for _ in range(12):
                res = eval_mod.promotion_gate({}, {}, self.cfg, budget=b, stage_tag="guard")
                self.assertFalse(res["pass"])
            for _ in range(12):
                res2 = eval_mod.promotion_gate({"runaway_rate": 0.05}, {"runaway_rate": 0.1}, self.cfg, budget=b, stage_tag="guard")
                self.assertFalse(res2["pass"])
            pg = eval_mod.promotion_gate({"pass": [1] * 40 + [0] * 120, "runaway_rate": 0.01},
                                         {"pass": [0] * 40 + [1] * 5 + [0] * 115, "runaway_rate": 0.10},
                                         self.cfg, budget=b, stage_tag="guard")
            self.assertNotIn("budget exceeded", " ".join(pg["reasons"]).lower())
    def test_r4_negative_or_nonfinite_runaway_rates_rejected_in_both_gates(self):
        for bad in (-0.01, -0.1, 1.5, "bad", float("nan"), float("inf"), True):
            c = {"pass": [1] * 20, "runaway_rate": bad}
            b = {"pass": [0] * 20, "runaway_rate": 0.1}
            self.assertFalse(eval_mod.promotion_gate(c, b, self.cfg)["pass"], f"promotion_gate accepted bad runaway {bad}")
            gd = eval_mod.gate_decision({"pass1": 0.8, "runaway_rate": bad, "veto_failure": 0.0, "p95_tokens": 100},
                                        {"pass1": 0.5, "runaway_rate": 0.1, "veto_failure": 0.0, "p95_tokens": 200}, self.cfg)
            self.assertFalse(gd["pass"], f"gate_decision accepted bad runaway {bad}")
        # Base negative runaway also rejected
        self.assertFalse(eval_mod.promotion_gate({"pass": [1] * 20, "runaway_rate": 0.01},
                                                 {"pass": [0] * 20, "runaway_rate": -0.2}, self.cfg)["pass"])

    def test_r4_malformed_paired_elements_and_bad_runaway_never_charge_budget(self):
        with tempfile.TemporaryDirectory() as td:
            b = eval_mod.ComparisonBudget(self.cfg, path=str(Path(td) / "cnt.json"))
            # Exact review trigger: ['bad'] vs [0] paired list (equal length nonempty) must NOT consume budget or raise past charge
            for _ in range(12):
                r1 = eval_mod.promotion_gate({"pass": ["bad"], "runaway_rate": 0.01}, {"pass": [0], "runaway_rate": 0.1},
                                             self.cfg, budget=b, stage_tag="pc_guard")
                self.assertFalse(r1["pass"])
                # Numeric paired lists + nonnumeric runaway_rate='bad' -> rejected by domain guard BEFORE charge
                r2 = eval_mod.promotion_gate({"pass": [1] * 20, "runaway_rate": "bad"},
                                             {"pass": [0] * 20, "runaway_rate": 0.1}, self.cfg, budget=b, stage_tag="pc_guard")
                self.assertFalse(r2["pass"])
            # Subsequent valid significant call with same budget/stage tag succeeds and is not budget-exceeded
            pg = eval_mod.promotion_gate({"pass": [1] * 40 + [0] * 120, "runaway_rate": 0.01},
                                         {"pass": [0] * 40 + [1] * 5 + [0] * 115, "runaway_rate": 0.10},
                                         self.cfg, budget=b, stage_tag="pc_guard")
            self.assertTrue(pg["pass"], pg["reasons"])
    def test_r5_mcnemar_large_n_logspace_no_overflow(self):
        r = eval_mod.mcnemar_exact(1000, 1000)
        self.assertAlmostEqual(r["two_sided"], 1.0, places=6)
        self.assertTrue(0.45 < r["p_cand_greater"] < 0.55, r["p_cand_greater"])
        r2 = eval_mod.mcnemar_exact(1200, 800)
        self.assertLess(r2["two_sided"], 0.001)
        self.assertLess(r2["p_cand_greater"], 0.001)
        self.assertGreater(r2["p_cand_less"], 0.999)

    def test_r5_out_of_domain_non_runaway_metrics_rejected_everywhere(self):
        for bad_c in ({"pass1": 1.5, "veto_failure": -0.1, "p95_tokens": 100},
                      {"pass1": "0.8", "veto_failure": 0.0, "p95_tokens": 100},
                      {"pass1": 0.8, "veto_failure": 0.0, "p95_tokens": "bad"},
                      {"pass1": 0.8, "veto_failure": 0.0, "p95_tokens": -5}):
            bc = dict(bad_c, runaway_rate=0.01)
            bb = {"pass1": 0.5, "veto_failure": 0.0, "p95_tokens": 900, "runaway_rate": 0.1}
            self.assertFalse(eval_mod.gate_decision(bc, bb, self.cfg)["pass"])
        self.assertFalse(eval_mod.calibration_check({s: 2.0 for s in "ABCDEFGH"}, {s: 2.0 for s in "ABCDEFGH"}, self.cfg)["pass"])
        self.assertFalse(eval_mod.calibration_check({}, {}, self.cfg)["pass"])
        with tempfile.TemporaryDirectory() as td:
            b = eval_mod.ComparisonBudget(self.cfg, path=str(Path(td) / "b.json"))
            for _ in range(12):
                pr = eval_mod.promotion_gate({"item_scores": [2.0] * 20, "runaway_rate": 0.01},
                                             {"item_scores": [0.0] * 20, "runaway_rate": 0.1},
                                             self.cfg, budget=b, stage_tag="dom")
                self.assertFalse(pr["pass"])
            pg_ok = eval_mod.promotion_gate({"pass": [1] * 40 + [0] * 120, "runaway_rate": 0.01},
                                            {"pass": [0] * 40 + [1] * 5 + [0] * 115, "runaway_rate": 0.10},
                                            self.cfg, budget=b, stage_tag="dom")
            self.assertNotIn("budget exceeded", " ".join(pg_ok["reasons"]).lower())
        self.assertFalse(eval_mod.promotion_gate({"avg4_pass1": "bad", "runaway_rate": 0.01},
                                                 {"avg4_pass1": 0.2, "runaway_rate": 0.1}, self.cfg)["pass"])
        self.assertFalse(eval_mod.promotion_gate({"avg4_pass1": 1.5, "runaway_rate": 0.01},
                                                 {"avg4_pass1": 0.2, "runaway_rate": 0.1}, self.cfg)["pass"])
        sp = eval_mod.select_prompt({"empty": 0.5, "h4_hel_prim": 2.0}, self.cfg, {"h4_hel_prim": "H4"})
        self.assertEqual(sp["selected"], "empty")
        sp2 = eval_mod.select_system_prompt({"empty": 0.5, "h4_hel_prim": 2.0}, self.cfg)
        self.assertEqual(sp2["selected"], "empty")
    def test_r6_empty_compute_metrics_cannot_pass_gate_decision(self):
        cand = eval_mod.compute_metrics([], self.cfg)
        base = eval_mod.compute_metrics([{"passed": False, "tokens": 1, "answer": "x"}], self.cfg)
        r = eval_mod.gate_decision(cand, base, self.cfg)
        self.assertFalse(r["pass"])

    def test_r6_bool_and_string_scores_rejected_before_float_coercion(self):
        for bad_v in (True, False, {"avg4": True, "p95_tokens": False}, {"avg4": "0.9"}):
            r = eval_mod.select_system_prompt({"empty": 0.5, "h4_hel_prim": bad_v, "h5_c5prompt": 0.4}, self.cfg)
            self.assertNotEqual(r["selected"], "h4_hel_prim", f"{bad_v} was selected via coercion")
        r1 = eval_mod.select_prompt({"empty": 0.5, "h4_hel_prim": True, "h5_c5prompt": 0.0}, self.cfg)
        self.assertEqual(r1["selected"], "empty")

    def test_r6_calibration_missing_dev_or_partial_strata_refused(self):
        self.assertFalse(eval_mod.calibration_check({}, {s: 0.0 for s in "ABCDEFGH"}, self.cfg)["pass"])
        self.assertFalse(eval_mod.calibration_check({"A": 0.5}, {"A": 0.5, "B": 0.0}, self.cfg)["pass"])
        self.assertTrue(eval_mod.calibration_check({s: 0.0 for s in "ABCDEFGH"}, {s: 0.0 for s in "ABCDEFGH"}, self.cfg)["pass"])

    def test_r6_resampling_counts_rejected_before_budget_charge(self):
        with tempfile.TemporaryDirectory() as td:
            b = eval_mod.ComparisonBudget(self.cfg, path=str(Path(td) / "cnt.json"))
            cb = {"pass": [1] * 20 + [0] * 140, "runaway_rate": 0.01}
            bb = {"pass": [0] * 160, "runaway_rate": 0.1}
            for bad_b in (0, -5):
                for _ in range(12):
                    r = eval_mod.promotion_gate(cb, bb, self.cfg, budget=b, stage_tag="rs", n_resamples=bad_b)
                    self.assertFalse(r["pass"])
            cfg_bad_p = dict(self.cfg, promotion=dict(self.cfg["promotion"], permutation_n=-1))
            for _ in range(12):
                r2 = eval_mod.promotion_gate(cb, bb, cfg_bad_p, budget=b, stage_tag="rs")
                self.assertFalse(r2["pass"])
            ok = eval_mod.promotion_gate(cb, bb, self.cfg, budget=b, stage_tag="rs", n_resamples=200)
            self.assertNotIn("budget exceeded", " ".join(ok["reasons"]).lower())
        with self.assertRaises(ValueError):
            eval_mod.paired_bootstrap_ci([0.1, 0.2], n_resamples=0)
        with self.assertRaises(ValueError):
            eval_mod.paired_permutation_pvalue([0.1, 0.2], n_permutations=-1)

    def test_r6_corrupt_negative_or_non_dict_budget_counter_fails_closed(self):
        with tempfile.TemporaryDirectory() as td:
            cp = Path(td) / "cnt.json"
            b = eval_mod.ComparisonBudget(self.cfg, path=str(cp))
            cp.write_text(json.dumps({"stage": -100}), encoding="utf-8")
            for _ in range(15):
                with self.assertRaises(ValueError):
                    b.allow("stage")
            cp.write_text(json.dumps([1, 2]), encoding="utf-8")
            with self.assertRaises(ValueError):
                b.allow("stage")

    def test_r6_paired_mcnemar_and_absolute_2pct_boundaries(self):
        with self.assertRaises(ValueError):
            eval_mod.paired_mcnemar([1] * 20, [0] * 100)
        g = eval_mod.paired_mcnemar((x for x in [0, 1]), (x for x in [1, 0]))
        self.assertEqual((g["b"], g["c"]), (1, 1))
        self.assertFalse(eval_mod.absolute_2pct_on_624(-1, 624))
        self.assertFalse(eval_mod.absolute_2pct_on_624(True, 624))
        self.assertTrue(eval_mod.absolute_2pct_on_624(12, 624))
    def test_r7_bad_promotion_threshold_configs_never_charge_budget_or_raise(self):
        cb = {"pass": [1] * 40 + [0] * 120, "runaway_rate": 0.01}
        bb = {"pass": [0] * 40 + [1] * 5 + [0] * 115, "runaway_rate": 0.1}
        with tempfile.TemporaryDirectory() as td:
            b = eval_mod.ComparisonBudget(self.cfg, path=str(Path(td) / "c.json"))
            for key in ("avg4_delta_pp", "bootstrap_ci_lower_gt", "permutation_alpha", "runaway_rel_reduction", "dev_runaway_max_rate", "mcnemar_alpha"):
                for _ in range(12):
                    cfg_b = dict(self.cfg, promotion=dict(self.cfg["promotion"], **{key: "bad"}))
                    r = eval_mod.promotion_gate(cb, bb, cfg_b, budget=b, stage_tag="cfg_guard")
                    self.assertFalse(r["pass"])
            ok = eval_mod.promotion_gate(cb, bb, self.cfg, budget=b, stage_tag="cfg_guard", n_resamples=200)
            self.assertTrue(ok["pass"], ok["reasons"])

    def test_r7_nan_inf_resample_counts_and_empty_permutation_and_huge_int(self):
        cb = {"pass": [1] * 40 + [0] * 120, "runaway_rate": 0.01}
        bb = {"pass": [0] * 40 + [1] * 5 + [0] * 115, "runaway_rate": 0.1}
        with tempfile.TemporaryDirectory() as td:
            b = eval_mod.ComparisonBudget(self.cfg, path=str(Path(td) / "c2.json"))
            for _ in range(12):
                for bad_n in (float("nan"), float("inf"), float("-inf")):
                    self.assertFalse(eval_mod.promotion_gate(cb, bb, self.cfg, budget=b, stage_tag="nf", n_resamples=bad_n)["pass"])
                    cfg_p = dict(self.cfg, promotion=dict(self.cfg["promotion"], permutation_n=bad_n))
                    self.assertFalse(eval_mod.promotion_gate(cb, bb, cfg_p, budget=b, stage_tag="nf")["pass"])
            ok = eval_mod.promotion_gate(cb, bb, self.cfg, budget=b, stage_tag="nf", n_resamples=200)
            self.assertTrue(ok["pass"], ok["reasons"])
        for bad_n in (0, -1, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                eval_mod.paired_permutation_pvalue([], n_permutations=bad_n)
            with self.assertRaises(ValueError):
                eval_mod.paired_permutation_pvalue([0.1, -0.2], n_permutations=bad_n)
            with self.assertRaises(ValueError):
                eval_mod.paired_bootstrap_ci([0.1], n_resamples=bad_n)
        self.assertEqual(eval_mod.paired_permutation_pvalue([], n_permutations=10), 1.0)
        self.assertFalse(eval_mod.absolute_2pct_on_624(10 ** 1000, 624))
        self.assertFalse(eval_mod.absolute_2pct_on_624(float("nan"), 624))
        self.assertTrue(eval_mod.absolute_2pct_on_624(12, 624))
    def test_r8_alpha_domain_validated_and_no_budget_charge(self):
        # Exact review trigger: mcnemar_alpha=2.0 on one discordant pair must not pass (p=0.5 < 2.0 invalid)
        cfg2 = dict(self.cfg, promotion=dict(self.cfg["promotion"], mcnemar_alpha=2.0))
        r_trig = eval_mod.promotion_gate({"pass": [1], "runaway_rate": 0.0}, {"pass": [0], "runaway_rate": 0.1}, cfg2)
        self.assertFalse(r_trig["pass"])
        # Direct bootstrap ci_alpha=2.0 raises ValueError (never inverted CI), NaN/Inf raise, empty deltas also validate
        with self.assertRaises(ValueError):
            eval_mod.paired_bootstrap_ci([1.0, 0.0, 0.0, 0.0], n_resamples=100, seed=0, ci_alpha=2.0)
        for bad_a in (0.0, -0.1, 1.0, 2.0, float("nan"), float("inf"), "bad", True):
            with self.assertRaises(ValueError):
                eval_mod.paired_bootstrap_ci([], n_resamples=10, ci_alpha=bad_a)
        b_ok = eval_mod.paired_bootstrap_ci([0.1, 0.2, -0.05], n_resamples=200, seed=1, ci_alpha=0.05)
        self.assertGreater(b_ok["hi_pp"] - b_ok["lo_pp"], 0.0)
        self.assertLess(b_ok["lo_pp"], b_ok["hi_pp"])
        # Budget non-consumption for bad mcnemar_alpha, permutation_alpha, and bootstrap ci_alpha
        cb = {"pass": [1] * 40 + [0] * 120, "runaway_rate": 0.01}
        bb = {"pass": [0] * 40 + [1] * 5 + [0] * 115, "runaway_rate": 0.1}
        with tempfile.TemporaryDirectory() as td:
            bud = eval_mod.ComparisonBudget(self.cfg, path=str(Path(td) / "ba.json"))
            for _ in range(12):
                for mut in (dict(self.cfg, promotion=dict(self.cfg["promotion"], mcnemar_alpha=2.0)),
                            dict(self.cfg, promotion=dict(self.cfg["promotion"], permutation_alpha=2.0)),
                            dict(self.cfg, bootstrap=dict(self.cfg.get("bootstrap") or {}, ci_alpha=2.0))):
                    self.assertFalse(eval_mod.promotion_gate(cb, bb, mut, budget=bud, stage_tag="al")["pass"])
            ok = eval_mod.promotion_gate(cb, bb, self.cfg, budget=bud, stage_tag="al", n_resamples=200)
            self.assertNotIn("budget exceeded", " ".join(ok["reasons"]).lower())

    def test_r8_permutation_alternative_validated_before_empty_return(self):
        with self.assertRaises(ValueError):
            eval_mod.paired_permutation_pvalue([], n_permutations=10, alternative="greather")
        with self.assertRaises(ValueError):
            eval_mod.paired_permutation_pvalue([0.1], n_permutations=10, alternative="greather")
        self.assertEqual(eval_mod.paired_permutation_pvalue([], n_permutations=10, alternative="greater"), 1.0)

    def test_r8_docstring_matches_lgamma_algorithm(self):
        self.assertIn("lgamma", eval_mod.__doc__)
        self.assertNotIn("math.comb", eval_mod.__doc__)
        pmf_mid = eval_mod._binom_pmf(2000, 1000)
        self.assertTrue(0.0 < pmf_mid < 0.05, pmf_mid)
    def test_r9_permutation_and_bootstrap_nonfinite_deltas_rejected(self):
        for vals_fn in (eval_mod.paired_bootstrap_ci, eval_mod.paired_permutation_pvalue):
            for bad_v in (float("nan"), float("inf"), float("-inf"), "bad"):
                with self.assertRaises(ValueError):
                    vals_fn([0.1, bad_v], n_resamples=10) if vals_fn is eval_mod.paired_bootstrap_ci else vals_fn([0.1, bad_v], n_permutations=100, alternative="greater")
        r_good = eval_mod.paired_permutation_pvalue([0.2, 0.3], n_permutations=100, seed=0, alternative="greater")
        r_less_good = eval_mod.paired_permutation_pvalue([0.2, 0.3], n_permutations=100, seed=0, alternative="less")
        self.assertLess(r_good, r_less_good)

    def test_r9_score_dict_without_score_key_excluded_not_zero(self):
        r = eval_mod.select_system_prompt({"h4_hel_prim": {"avg4": 0.60}, "h5_c5prompt": {}}, self.cfg)
        self.assertEqual(r["selected"], "empty", r)
        r2 = eval_mod.select_prompt({"h4_hel_prim": {"avg4": 0.60}, "h5_c5prompt": {"p95_tokens": 100}},
                                    self.cfg, {"h4_hel_prim": "H4", "h5_c5prompt": "H5"})
        self.assertEqual(r2["selected"], "empty", r2)
        # Direct _score_of raises ValueError on missing score key
        with self.assertRaises(ValueError):
            eval_mod._score_of({})

    def test_r9_comparison_budget_relative_config_path_anchored_to_root_not_cwd(self):
        import os
        rel_name = "artifacts/test_rel_budget.json"
        cfg_rel = dict(self.cfg, comparison_counter_path=rel_name)
        with tempfile.TemporaryDirectory() as tmp_root, tempfile.TemporaryDirectory() as td_other:
            patched_root = Path(tmp_root)
            old_root = eval_mod.ROOT
            self.addCleanup(setattr, eval_mod, "ROOT", old_root)
            eval_mod.ROOT = patched_root
            expected_p = (patched_root / rel_name).resolve()
            old_cwd = os.getcwd()
            try:
                os.chdir(td_other)
                b_from_other = eval_mod.ComparisonBudget(cfg_rel)
            finally:
                os.chdir(old_cwd)
            b_root = eval_mod.ComparisonBudget(cfg_rel)
            self.assertEqual(b_from_other.path, expected_p)
            self.assertEqual(b_root.path, expected_p)
            self.assertTrue(b_root.allow("same_stage"))
            self.assertTrue(b_from_other.allow("same_stage"))
            stored = json.loads(expected_p.read_text(encoding="utf-8"))
            self.assertEqual(stored["same_stage"], 2)
    def test_r10_threshold_semantic_domains_block_regression_promotion(self):
        # Reviewer route 1: -25pp continuous regression passed when improvement bounds set to -30
        c1 = {"item_scores": [0.25] * 20, "runaway_rate": 0.05}
        b1 = {"item_scores": [0.5] * 20, "runaway_rate": 0.2}
        # Reviewer route 2: runaway doubling 0.1->0.2 passed when reduction=-1.0 and abs max=2.0
        c2 = {"pass": [1] * 20, "runaway_rate": 0.2}
        b2 = {"pass": [0] * 20, "runaway_rate": 0.1}
        with tempfile.TemporaryDirectory() as td:
            bud = eval_mod.ComparisonBudget(self.cfg, path=str(Path(td) / "cb.json"))
            for _ in range(12):
                cfg1 = dict(self.cfg, promotion=dict(self.cfg["promotion"], avg4_delta_pp=-30.0, bootstrap_ci_lower_gt=-30.0))
                cfg2 = dict(self.cfg, promotion=dict(self.cfg["promotion"], runaway_rel_reduction=-1.0, dev_runaway_max_rate=2.0))
                self.assertFalse(eval_mod.promotion_gate(c1, b1, cfg1, budget=bud, stage_tag="sem")["pass"])
                self.assertFalse(eval_mod.promotion_gate(c2, b2, cfg2, budget=bud, stage_tag="sem")["pass"])
            ok = eval_mod.promotion_gate({"pass": [1] * 40 + [0] * 120, "runaway_rate": 0.01},
                                         {"pass": [0] * 40 + [1] * 5 + [0] * 115, "runaway_rate": 0.1},
                                         self.cfg, budget=bud, stage_tag="sem", n_resamples=200)
            self.assertTrue(ok["pass"], ok["reasons"])

    def test_r10_nan_inf_negative_lock_timeout_and_poll_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            p = str(Path(td) / "lock_cnt.json")
            for bad_t in (float("nan"), float("inf"), -1.0, "bad"):
                with self.assertRaises(ValueError):
                    eval_mod.ComparisonBudget(dict(self.cfg, comparison_lock_timeout_s=bad_t), path=p)
            for bad_poll in (float("nan"), float("inf"), 0.0, -0.05):
                with self.assertRaises(ValueError):
                    eval_mod.ComparisonBudget(dict(self.cfg, comparison_lock_poll_s=bad_poll), path=p)
            b_ok = eval_mod.ComparisonBudget(dict(self.cfg, comparison_lock_timeout_s=0.0, comparison_lock_poll_s=0.01), path=p)
            self.assertTrue(b_ok.allow("zero_timeout_single_try"))
    def test_r11_permutation_small_scale_exact_tail_no_absolute_slack(self):
        # Exact reviewer triggers from gate_20261227-062316.md: fixed 1e-12 slack previously collapsed all three to 1.0
        self.assertEqual(eval_mod.paired_permutation_pvalue([1e-13], n_permutations=1, seed=0, alternative="greater"), 0.5)
        self.assertEqual(eval_mod.paired_permutation_pvalue([-1e-13], n_permutations=1, seed=0, alternative="less"), 0.5)
        self.assertEqual(eval_mod.paired_permutation_pvalue([1e-13, 1e-13], n_permutations=1, seed=1, alternative="two_sided"), 0.5)

    def test_r11_score_of_directly_rejects_bool_and_string_inputs(self):
        for raw_bad in (True, False, {"avg4": True}, {"avg4": False}, {"avg4": "0.9"}, {"p95_tokens": False}, {}):
            with self.assertRaises(ValueError):
                eval_mod._score_of(raw_bad)
    def test_r12_bool_promotion_thresholds_rejected_no_budget_charge(self):
        # Exact RED-verified reviewer trigger: runaway 0.5 vs 1.0 with dev_runaway_max_rate=True previously returned pass=True
        cfg_true = dict(self.cfg, promotion=dict(self.cfg["promotion"], dev_runaway_max_rate=True))
        self.assertFalse(eval_mod.promotion_gate({"pass": [1] * 40 + [0] * 120, "runaway_rate": 0.5},
                                                 {"pass": [0] * 40 + [1] * 5 + [0] * 115, "runaway_rate": 1.0}, cfg_true)["pass"])
        cb = {"pass": [1] * 40 + [0] * 120, "runaway_rate": 0.01}
        bb = {"pass": [0] * 40 + [1] * 5 + [0] * 115, "runaway_rate": 0.1}
        with tempfile.TemporaryDirectory() as td:
            bud = eval_mod.ComparisonBudget(self.cfg, path=str(Path(td) / "bt.json"))
            for key in ("mcnemar_alpha", "avg4_delta_pp", "bootstrap_ci_lower_gt", "permutation_alpha", "runaway_rel_reduction", "dev_runaway_max_rate"):
                for bv in (True, False):
                    for _ in range(12):
                        c_b = dict(self.cfg, promotion=dict(self.cfg["promotion"], **{key: bv}))
                        self.assertFalse(eval_mod.promotion_gate(cb, bb, c_b, budget=bud, stage_tag="bt")["pass"])
            ok = eval_mod.promotion_gate(cb, bb, self.cfg, budget=bud, stage_tag="bt", n_resamples=200)
            self.assertTrue(ok["pass"], ok["reasons"])

    def test_r12_lock_sleep_capped_and_no_post_deadline_acquisition_win_and_posix(self):
        import sys as _sys
        from types import SimpleNamespace as _NS
        from unittest import mock as _mock
        for branch_os in ("nt", "posix"):
            with tempfile.TemporaryDirectory() as td:
                cp = str(Path(td) / "c.json")
                b = eval_mod.ComparisonBudget(dict(self.cfg, comparison_lock_timeout_s=0.03, comparison_lock_poll_s=5.0), path=cp)
                calls = {"n": 0}
                def fake_lock(*a, **kw):
                    calls["n"] += 1
                    if calls["n"] == 1:
                        raise OSError("simulated contention")
                    # If loop wrongly sleeps 5s or ignores deadline it reaches here and acquires late:
                    return 0
                fake_ms = _NS(LK_NBLCK=1, locking=fake_lock)
                fake_fc = _NS(LOCK_EX=2, LOCK_NB=4, flock=lambda fd, fl: fake_lock())
                lf = _NS(fileno=lambda: 123, seek=lambda p: None)
                with _mock.patch.dict(_sys.modules, {"msvcrt": fake_ms, "fcntl": fake_fc}):
                    with _mock.patch.object(eval_mod.os, "name", branch_os):
                        t0 = time.monotonic()
                        with self.assertRaises(TimeoutError):
                            b._acquire_os_lock(lf)
                        dt = time.monotonic() - t0
                # Must time out near 0.03s (well under 1s, never 5s poll) and NEVER make a 2nd acquisition attempt after deadline
                self.assertLess(dt, 1.0, f"{branch_os} lock loop slept {dt:.3f}s past 0.03s timeout")
                self.assertEqual(calls["n"], 1, f"{branch_os} acquired or re-attempted after deadline (calls={calls['n']})")
    def test_r13_negative_margin_and_infinite_tolerances_fail_closed(self):
        tied = {"empty": {"avg4": 0.5, "p95_tokens": 500}, "h4_hel_prim": {"avg4": 0.5, "p95_tokens": 100}}
        for bad_m in (-1, float("-inf"), float("inf"), float("nan"), False, True, "bad"):
            cfg_b = dict(self.cfg, selection_margin_pp=bad_m)
            r = eval_mod.select_prompt(tied, cfg_b, {"h4_hel_prim": "H4"})
            self.assertEqual(r["selected"], "empty", f"margin {bad_m} selected {r['selected']}")
            r2 = eval_mod.select_system_prompt({"empty": 0.5, "h4_hel_prim": 0.5}, cfg_b)
            self.assertEqual(r2["selected"], "empty")
        # Reviewer exact gate tolerance trigger: all four tolerances inf with strictly worse candidate and n=10 both sides
        cb = {"pass1": 0.4, "runaway_rate": 0.2, "veto_failure": 0.2, "p95_tokens": 999, "n": 10}
        bb = {"pass1": 0.6, "runaway_rate": 0.01, "veto_failure": 0.0, "p95_tokens": 100, "n": 10}
        cfg_ginf = dict(self.cfg, gate={k: float("inf") for k in ("pass1_tolerance", "runaway_tolerance", "veto_tolerance", "p95_tokens_tolerance")})
        self.assertFalse(eval_mod.gate_decision(cb, bb, cfg_ginf)["pass"])
        cfg_gbool = dict(self.cfg, gate={"pass1_tolerance": True})
        self.assertFalse(eval_mod.gate_decision(cb, bb, cfg_gbool)["pass"])
        # Calibration infinite tolerances must not certify 0.0 vs 1.0 divergence
        cfg_cinf = dict(self.cfg, calibration=dict(self.cfg["calibration"], per_stratum_tol_pp=float("inf"), overall_tol_pp=float("inf")))
        self.assertFalse(eval_mod.calibration_check({s: 0.0 for s in "ABCDEFGH"}, {s: 1.0 for s in "ABCDEFGH"}, cfg_cinf)["pass"])
        cfg_cbool = dict(self.cfg, calibration=dict(self.cfg["calibration"], per_stratum_tol_pp=False))
        self.assertFalse(eval_mod.calibration_check({s: 0.5 for s in "ABCDEFGH"}, {s: 0.5 for s in "ABCDEFGH"}, cfg_cbool)["pass"])
    def test_r14_absolute_2pct_fractional_counts_rejected(self):
        for bad_c in (1.5, 0.5, 12.5, 12.0, float("nan"), float("inf"), True, -1):
            self.assertFalse(eval_mod.absolute_2pct_on_624(bad_c, 624), f"{bad_c} wrongly certified")
        self.assertTrue(eval_mod.absolute_2pct_on_624(12, 624))
        self.assertFalse(eval_mod.absolute_2pct_on_624(13, 624))
    def test_r15_paired_mcnemar_rejects_fractional_bool_and_string_values(self):
        for bad_a, bad_b in (([0.25] * 20, [0.0] * 20), (["yes"] * 5, [""] * 5), ([True, False], [False, True]), ([2] * 5, [0] * 5)):
            with self.assertRaises(ValueError):
                eval_mod.paired_mcnemar(bad_a, bad_b)
        ok = eval_mod.paired_mcnemar([1] * 20, [0] * 20)
        self.assertEqual((ok["b"], ok["c"]), (20, 0))
        self.assertFalse(eval_mod.promotion_gate({"pass": [True] * 40, "runaway_rate": 0.01}, {"pass": [False] * 40, "runaway_rate": 0.1}, self.cfg)["pass"])
    def test_r18_passed_strict_bool_and_answer_empty_consistency(self):
        self.assertEqual(eval_mod.compute_metrics([{"passed": "false", "tokens": 1, "answer": "x"}], self.cfg)["pass1"], 0.0)
        self.assertEqual(eval_mod.compute_metrics([{"passed": 1, "tokens": 1, "answer": "x"}], self.cfg)["pass1"], 0.0)
        self.assertEqual(eval_mod.compute_metrics([{"passed": True, "tokens": 1, "answer": "x"}], self.cfg)["pass1"], 1.0)
        import inspect as _ins
        sig_p = list(_ins.signature(eval_mod.avg_at_k).parameters)
        assert len(sig_p) >= 1
        # Falsy non-string answer must classify identically across compute_metrics and track_metrics for both tracks
        for bad_ans in (0, [], {}, None, False, "   "):
            rec = [{"passed": True, "tokens": 1, "answer": bad_ans}]
            r_cm = eval_mod.compute_metrics(rec, self.cfg)["runaway_rate"]
            r_tr_np = eval_mod.track_metrics(rec, "promotion_unbudgeted", self.cfg)["runaway_rate"]
            r_tr_ro = eval_mod.track_metrics(rec, "routine_unbudgeted", self.cfg)["empty_final_rate"]
            self.assertEqual(r_cm, r_tr_np)
            self.assertEqual(r_cm, r_tr_ro)
            self.assertEqual(r_cm, 1.0)
        ok_rec = [{"passed": True, "tokens": 1, "answer": "0"}]
        self.assertEqual(eval_mod.compute_metrics(ok_rec, self.cfg)["runaway_rate"], 0.0)
    def test_r19_veto_strict_boolean_only(self):
        m_true = eval_mod.compute_metrics([{"passed": True, "tokens": 1, "answer": "x", "veto": True}], self.cfg)
        for bad_v in ("false", "true", 1, [1], {"a": 1}, False):
            m = eval_mod.compute_metrics([{"passed": True, "tokens": 1, "answer": "x", "veto": bad_v}], self.cfg)
            self.assertEqual(m["veto_failure"], 0.0, f"veto {bad_v} counted as veto")
        self.assertEqual(m_true["veto_failure"], 1.0)



















if __name__ == "__main__":
    unittest.main()
