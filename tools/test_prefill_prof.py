"""Pure-function tests for tools/prefill_prof.py (no engine, no GPU).

    python3 -m unittest tools.test_prefill_prof
"""
import importlib.util
import unittest
from pathlib import Path

SPEC = importlib.util.spec_from_file_location("prefill_prof", Path(__file__).with_name("prefill_prof.py"))
pp = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(pp)


class ParseProfileLine(unittest.TestCase):
    def test_total_and_category_lines(self):
        total = pp.parse_profile_line(
            "basalt prefill-prof: prefill-prof total flush=periodic calls=2 layers=104 total_us=300 per_layer_us=2")
        self.assertEqual(total, {"kind": "total", "flush": "periodic", "calls": 2, "layers": 104,
                                 "total_us": 300, "per_layer_us": 2})
        cat = pp.parse_profile_line("prefill-prof qgkv us=100 calls=2 per_layer_us=0 pct=33.3")
        self.assertEqual(cat["kind"], "qgkv")
        self.assertEqual(cat["us"], 100)
        self.assertAlmostEqual(cat["pct"], 33.3)
        gap = pp.parse_profile_line("prefill-prof gap us=125 per_layer_us=1 pct=41.7")
        self.assertEqual(gap["kind"], "gap")

    def test_rows_bucket_keeps_every_category(self):
        parsed = pp.parse_profile_line(
            "prefill-prof rows rows=4096 calls=1 layers=52 total_us=200 per_layer_us=3 "
            "cat_us=qgkv:100,attn_quark_stage:40,attn_quark_inline:0,attn_staged_f16:0,attn_f16:0,"
            "o_proj:20,gate_up:0,down:10,norm_quant:20,gate_up_fused:0,other:5")
        self.assertEqual(parsed["rows"], 4096)
        self.assertEqual(parsed["cat_us"]["qgkv"], 100)
        self.assertEqual(parsed["cat_us"]["attn_quark_stage"], 40)
        self.assertEqual(len(parsed["cat_us"]), 11)

    def test_non_profile_lines_are_ignored(self):
        self.assertIsNone(pp.parse_profile_line("basalt museglimmer: beside-diag chunk rows=4096"))
        self.assertIsNone(pp.parse_profile_line("prefill-prof rows rows=bad"))


class ChunkRowsAndBucketSelection(unittest.TestCase):
    def test_chunk_rows_hold_back_the_last_token_and_cap_at_4096(self):
        self.assertEqual(pp.prompt_chunk_rows(2048), 2047)
        self.assertEqual(pp.prompt_chunk_rows(3072), 3071)
        self.assertEqual(pp.prompt_chunk_rows(4096), 4095)
        self.assertEqual(pp.prompt_chunk_rows(8192), 4096)
        self.assertEqual(pp.prompt_chunk_rows(61440), 4096)
        self.assertEqual(pp.prompt_chunk_rows(200000), 4096)

    def _snap(self, rows):
        return {"kind": "rows", "rows": rows, "calls": 1, "layers": 52,
                "total_us": 100 * rows, "per_layer_us": 1, "cat_us": {"qgkv": 1}}

    def test_bucket_matches_chunk_rows_not_prompt_length(self):
        snaps = [self._snap(4096), self._snap(4095), self._snap(2047)]
        self.assertEqual(pp.select_rows_bucket(snaps, 2048)["rows"], 2047)
        self.assertEqual(pp.select_rows_bucket(snaps, 4096)["rows"], 4095)
        self.assertEqual(pp.select_rows_bucket(snaps, 8192)["rows"], 4096)

    def test_bucket_falls_back_to_last_rows_snapshot(self):
        self.assertIsNone(pp.select_rows_bucket([], 2048))
        self.assertEqual(pp.select_rows_bucket([{"kind": "total"}, self._snap(1234)], 2048)["rows"], 1234)

    def test_real_log_line_selects_bucket(self):
        log = ("basalt prefill-prof: prefill-prof rows rows=2047 calls=1 layers=52 total_us=12345 "
               "per_layer_us=237 cat_us=qgkv:100,attn_quark_stage:40,attn_quark_inline:0,attn_staged_f16:0,"
               "attn_f16:0,o_proj:20,gate_up:0,down:10,norm_quant:20,gate_up_fused:0,other:5")
        bucket = pp.select_rows_bucket(pp.parse_snapshots(log), 2048)
        self.assertIsNotNone(bucket)
        self.assertEqual(bucket["rows"], 2047)
        self.assertEqual(bucket["cat_us"]["qgkv"], 100)


class ParseSnapshots(unittest.TestCase):
    def test_periodic_then_final_in_order(self):
        log = "\n".join([
            "basalt prefill-prof: prefill-prof total flush=periodic calls=1 layers=52 total_us=200 per_layer_us=3",
            "basalt prefill-prof: prefill-prof total flush=final calls=1 layers=52 total_us=200 per_layer_us=3",
            "unrelated",
        ])
        snapshots = pp.parse_snapshots(log)
        self.assertEqual([s["flush"] for s in snapshots], ["periodic", "final"])


class SmiAndStats(unittest.TestCase):
    def test_nvidia_smi_row(self):
        s = pp.parse_nvidia_smi("2026/12/30 12:00:00.000, 0, NVIDIA GeForce RTX 5090, 412.5, 2625, 13801, 71, 98, 575.00")
        self.assertEqual(s["power_w"], 412.5)
        self.assertEqual(s["sm_mhz"], 2625)
        self.assertEqual(s["power_limit_w"], 575.0)
        self.assertIsNone(pp.parse_nvidia_smi("too, short"))
        self.assertIsNone(pp.parse_nvidia_smi("2026, 0, card, not-a-number, 1, 2, 3, 4, 5"))

    def test_summaries(self):
        summary = pp.summarize_samples([
            {"power_w": 400.0, "sm_mhz": 2600, "mem_mhz": 13801, "temp_c": 70.0},
            {"power_w": 420.0, "sm_mhz": 2625, "mem_mhz": 13801, "temp_c": 72.0},
        ])
        self.assertEqual(summary["n"], 2)
        self.assertEqual(summary["power_w"]["mean"], 410.0)
        self.assertEqual(summary["sm_mhz"]["max"], 2625)
        self.assertEqual(pp.summarize_samples([])["n"], 0)
        self.assertEqual(pp.stats([30.0, 10.0, 20.0]), {"n": 3, "median": 20.0, "min": 10.0, "max": 30.0})
        self.assertIsNone(pp.stats([])["median"])

    def test_token_ids_are_deterministic_and_in_range(self):
        self.assertEqual(pp.token_ids(4), [1000, 1037, 1074, 1111])
        self.assertTrue(all(1000 <= i < 2000 for i in pp.token_ids(4096)))


if __name__ == "__main__":
    unittest.main()
