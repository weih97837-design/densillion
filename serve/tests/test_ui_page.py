"""The ui page: what ui-views.js reads of /metrics is what the server sends, and the conversation cache's tiers draw
from it - each tier's occupancy beside its cap (GiB and a percentage), the engine's own resolved sizes standing over
a silent config."""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from serve.engine.mock import MockEngine  # noqa: E402
from serve.frontend import ChatTemplate  # noqa: E402
from serve.service import Service  # noqa: E402
from serve.util.text import ByteTokenizer  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
WEB = ROOT / "serve" / "web"
TEMPLATE = ROOT / "serve" / "chat_template.jinja"
NODE = shutil.which("node")

# a silent config (the tiers' sizes seeded 0) beside the engine's own resolved ones: the default tiers of a format
# that starts them (32 GiB of page-locked RAM, a 128 GiB disk tier), half of the disk tier held
CONV = {"parked": 3, "bytes": 16106127360, "retained": 1073741824, "evictions": 1, "dropped": 0, "refused": 0,
        "restored": 5, "restored_ms": 12.5, "cache_mib": 0, "cache_slots": 4, "disk_mib": 0,
        "disk_files": 42, "disk_bytes": 69793218560, "disk_counted": 68719476736, "disk_budget": 137438953472,
        "disk_read_bytes": 0, "disk_written_bytes": 0, "disk_streamed_bytes": 0, "disk_evicted": 0,
        "disk_dropped": 0, "disk_refused_budget": 0, "disk_refused_queue": 0, "disk_refused_volume": 0}
INFO = {"conversation_cache_mib": 32768,     # the INFO line's resolved RAM tier
        "ram_experts_mib": 0, "ram_kv_mib": 0, "ram_ngram_mib": 0}   # the RAM split the system card reads


def metrics_of(conversation=None, info=None):
    tok = ByteTokenizer()
    engine = MockEngine(tok, "Hi.")
    engine.conversation = dict(CONV if conversation is None else conversation)
    engine.info = dict(INFO if info is None else info)
    return Service(engine, tok, ChatTemplate.from_file(TEMPLATE)).metrics()


class UiPageContract(unittest.TestCase):
    """What ui-views.js reads of /metrics is what the server sends."""

    def test_the_conversation_and_engine_fields(self):
        views = (WEB / "ui-views.js").read_text(encoding="utf-8")
        m = metrics_of()
        self.assertEqual(set(re.findall(r"\bconv\.([a-z_]+)", views)) - set(m["conversation"]), set())
        self.assertEqual(set(re.findall(r"\beng\.([a-z_]+)", views)) - set(m["engine"]), set())

    def test_the_tiers_read_the_conversation_not_the_hardware(self):
        """`hardware.disk_cache` was a field no server ever sent; the tiers read `conversation` now, and the phantom
        stays gone."""
        self.assertNotIn("disk_cache", (WEB / "ui-views.js").read_text(encoding="utf-8"))


# ui.js in node over a stub DOM, as the page loads it (logs.js first), then ui-views.js unwrapped; the Overview draw
# is captured through UI.html and the panels are called directly
HARNESS = r"""
const fs = require("fs"), vm = require("vm");
const el = () => new Proxy(function () {}, {
  get: (t, k) => k === "classList" ? { toggle() {}, add() {}, remove() {} } : ["style", "dataset"].includes(k) ? {}
    : k === "querySelectorAll" ? () => [] : typeof k === "symbol" ? undefined : el(),
  set: () => true, apply: () => el() });
const ctx = { document: { querySelector: () => el(), getElementById: () => el(), addEventListener() {},
                          createElement: () => el(), querySelectorAll: () => [], body: el(), hidden: false,
                          visibilityState: "visible" },
  sessionStorage: { getItem: () => null, setItem() {} }, localStorage: { getItem: () => null, setItem() {} },
  location: { hash: "", host: "127.0.0.1:8080", pathname: "/" }, navigator: { language: "en" },
  fetch: () => new Promise(() => {}), setTimeout() {}, clearTimeout() {}, requestAnimationFrame() {},
  ResizeObserver: class { observe() {} }, matchMedia: () => ({ matches: false }), performance: { now: () => 0 },
  devicePixelRatio: 1, addEventListener() {}, console,
  AbortController: class { constructor() { this.signal = { aborted: false }; } abort() { this.signal.aborted = true; } } };
ctx.window = ctx;
const read = p => fs.readFileSync(p, "utf8").replace(/\r\n/g, "\n");
vm.runInNewContext(read(process.argv[2]) + "\n" + read(process.argv[3]), ctx);    // logs.js, ui.js: the page's real helpers
vm.runInNewContext(`
  UI.view = (name, v) => { globalThis.__views[name] = v; };   // capture the views, not register them
  UI.html = (el, h) => { globalThis.__html = h; };
  globalThis.__views = {}; globalThis.__html = null;`, ctx);
vm.runInNewContext(read(process.argv[4]).replace(/^\(\(\) => \{\n/, "").replace(/\n\}\)\(\);\s*$/, "\n"), ctx);
const input = JSON.parse(fs.readFileSync(0, "utf8"));
ctx.__views.overview.draw(input);                    // the Overview's cards, captured through UI.html
process.stdout.write(JSON.stringify({
  overview: ctx.__html,
  memory: ctx.memoryPanel(input),
  hardware: ctx.hardwareHtml(input),
}));
"""


@unittest.skipUnless(NODE, "needs node")
class UiTiers(unittest.TestCase):
    """The page's own drawing: both tiers of the conversation cache, said with their caps."""

    def draw(self, m):
        with tempfile.NamedTemporaryFile("w", suffix=".js", delete=False) as f:
            f.write(HARNESS)
        self.addCleanup(os.unlink, f.name)
        r = subprocess.run([NODE, f.name, str(WEB / "logs.js"), str(WEB / "ui.js"), str(WEB / "ui-views.js")],
                           input=json.dumps(m), capture_output=True, text=True, encoding="utf-8", timeout=30)
        self.assertEqual(r.returncode, 0, r.stderr)
        return json.loads(r.stdout)

    def test_the_overview_says_what_each_tier_holds_of_its_cap(self):
        out = self.draw(metrics_of())
        self.assertIn("3 parked · 15.0 of 32.0 GiB · 47%", out["overview"])      # bytes against the resolved 32 GiB
        self.assertIn("64.0 of 128.0 GiB · 50% · 42 files", out["overview"])     # disk_counted against its budget
        self.assertNotIn("No conversation cache", out["overview"])

    def test_the_hardware_view_says_the_ssd_tier(self):
        out = self.draw(metrics_of())
        self.assertIn("SSD conversation cache", out["hardware"])
        self.assertIn("64.0 of 128.0 GiB used · 50%", out["hardware"])
        self.assertNotIn("No disk cache reported", out["hardware"])

    def test_a_quiet_off_tier_is_said_off(self):
        quiet = {**dict.fromkeys(CONV, 0), "disk_files": 0}
        out = self.draw(metrics_of(conversation=quiet))
        self.assertIn('<span class="v-td">off</span>', out["overview"])
        self.assertIn('<div class="v-note">off</div>', out["hardware"])
