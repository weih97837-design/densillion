"""The engine's CALIB line: the disk tier's calibration, read by the server into `engine.calibration` and never
taken for a reply. The line is the one the start prints (src/program/serve/disk_tier_calibration.cpp) and `basalt
calibrate` prints on its own."""
import contextlib
import io
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

from serve.engine.process import ProcessEngine, calibration_facts

# the lines as the engine prints them: a first start with nothing known of the prefill yet, the same scope completed by a read
START = ("CALIB outcome=disk_only reason=none disk_measured=1 prefill_measured=0 restore_overhead_measured=0 fallback=0 bypassed_cache=1 "
         "disk_latency_ms=0.312 disk_gbps=2.056 prefill_tok_s=0 prefill_source=none restore_overhead_ms=0.000 crossover=insufficient "
         "max_context=8192 probe_bytes=268435456 latency_samples=32 passes=2 key=780e2928eee864bf")
READ = ("CALIB outcome=calibrated reason=none disk_measured=1 prefill_measured=1 restore_overhead_measured=0 fallback=0 bypassed_cache=1 "
        "disk_latency_ms=0.312 disk_gbps=2.056 prefill_tok_s=18340 prefill_source=read restore_overhead_ms=0.000 crossover=228 "
        "max_context=8192 probe_bytes=268435456 latency_samples=32 passes=2 key=780e2928eee864bf")
FALLBACK = ("CALIB outcome=fallback reason=not_device_read disk_measured=0 prefill_measured=0 restore_overhead_measured=0 fallback=1 "
            "bypassed_cache=0 disk_latency_ms=0.000 disk_gbps=1.500 prefill_tok_s=0 prefill_source=none restore_overhead_ms=0.000 "
            "crossover=insufficient max_context=8192 probe_bytes=0 latency_samples=0 passes=0 key=d3d341a2935dcd2f")


class Facts(unittest.TestCase):
    def test_a_first_start(self):
        facts = calibration_facts(START)
        self.assertEqual(facts["outcome"], "disk_only")
        self.assertEqual(facts["reason"], "none")
        self.assertEqual((facts["disk_measured"], facts["prefill_measured"], facts["fallback"], facts["bypassed_cache"]), (1, 0, 0, 1))
        self.assertEqual((facts["disk_latency_ms"], facts["disk_gbps"]), (0.312, 2.056))
        self.assertEqual(facts["prefill_tok_s"], 0)
        self.assertEqual(facts["crossover"], "insufficient")
        self.assertEqual((facts["max_context"], facts["probe_bytes"], facts["latency_samples"], facts["passes"]), (8192, 268435456, 32, 2))
        self.assertEqual(facts["key"], "780e2928eee864bf")

    def test_a_completed_line(self):
        facts = calibration_facts(READ)
        self.assertEqual((facts["outcome"], facts["prefill_source"], facts["crossover"], facts["prefill_tok_s"]),
                         ("calibrated", "read", 228, 18340))

    def test_a_fallback_says_so_in_every_figure(self):
        """A fallback carries the fallback's one rate under fallback=1 and nothing measured: a reader never takes it for a calibration."""
        facts = calibration_facts(FALLBACK)
        self.assertEqual((facts["outcome"], facts["reason"], facts["fallback"], facts["disk_measured"]), ("fallback", "not_device_read", 1, 0))
        self.assertEqual((facts["crossover"], facts["probe_bytes"], facts["bypassed_cache"]), ("insufficient", 0, 0))

    def test_the_words_stay_words_and_a_key_is_never_a_number(self):
        facts = calibration_facts("CALIB crossover=none key=12e456 reason=none")
        self.assertEqual(facts, {"crossover": "none", "key": "12e456", "reason": "none"})


FAKE = r'''
import sys
print("INFO engine=fake context=4096", flush=True)
print("READY 4096 stop", flush=True)
for raw in sys.stdin:
    if raw.startswith("READ"):
        print(sys.argv[-1], flush=True)
    elif raw.startswith("GEN"):
        print("DONE 1 300 12.0 5.0 length 0 0 0 0 0 0 0 0.0 300 0 1 12.0", flush=True)
    elif raw.startswith("QUIT"):
        break
'''


class Routing(unittest.TestCase):
    def start(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        script = Path(d.name) / "fake_engine.py"
        script.write_text(FAKE, encoding="utf-8")
        real = subprocess.Popen
        with contextlib.redirect_stdout(io.StringIO()), mock.patch.object(
                subprocess, "Popen", lambda cmd, **kw: real([sys.executable, str(script), *cmd[1:], READ], **kw)):
            engine = ProcessEngine("basalt", [], log=str(Path(d.name) / "engine.log"))
        self.addCleanup(engine.close)
        return engine

    def test_the_line_feeds_the_figures_and_never_the_replies(self):
        engine = self.start()
        self.assertEqual(engine.calibration, {})
        engine.proc.stdin.write("READ\nGEN\n")
        engine.proc.stdin.flush()
        reply = engine.lines.get(timeout=10)
        self.assertTrue(reply.startswith("DONE "), reply)   # the CALIB line is not a reply
        for _ in range(100):
            if engine.calibration.get("crossover") == 228:
                break
            time.sleep(0.05)
        self.assertEqual(engine.calibration["crossover"], 228)
        self.assertEqual(engine.calibration["outcome"], "calibrated")


if __name__ == "__main__":
    unittest.main()
