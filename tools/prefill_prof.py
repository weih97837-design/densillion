#!/usr/bin/env python3
"""Proposal 9 prefill profiling run for a 5090: pure prefill, one engine per chunk size.

    python3 tools/prefill_prof.py ENGINE MODEL.basalt [--rows 2048,3072,4096,8192,61440,200000]
        [--reps 3] [--out prefill-prof.json] [-- ENGINE ARGS...]

Starts the engine with `BASALT_PREFILL_PROF=1` (dedicated timed events in PromptPath::forward,
default off), sends token-id prompts of exactly the requested length with `max_new=1`, and
records each request's `prompt_ms` from the engine's DONE/BDONE line. A separate thread polls
`nvidia-smi` for SM/mem clocks and power while the engine runs; the engine itself samples no
clocks, so a missing `nvidia-smi` degrades to "unavailable" instead of failing the run.

The chunk size is the engine's fixed 4096 rows (PromptPath::kChunk), and the serve layer holds
the prompt's last token for the first decode window, so a prompt of `rows` tokens reaches the
prompt path as `rows - 1` rows: 2048 is one 2047-row chunk, 4096 is one 4095-row chunk, 8192 is
4096+4095, and so on. The per-rows buckets in the `prefill-prof rows` snapshot are therefore
keyed by chunk rows, not by prompt length. The report keeps, per size, the last snapshot's
bucket for its first chunk size (all forwards of that size, warm-up included) and the
per-request prompt_ms statistics. Cold and hot runs are separate invocations; compare ABBA as in
optimize-2 section 3.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import statistics
import subprocess
import sys
import threading
import time
from pathlib import Path

CHUNK_ROWS = 4096  # PromptPath::kChunk (src/models/museglimmer/model.hpp)


def prompt_chunk_rows(rows: int) -> int:
    """Rows of the first PromptPath chunk for a prompt of `rows` tokens (last token held back)."""
    return min(CHUNK_ROWS, rows - 1) if rows >= 2 else rows


def select_rows_bucket(snapshots: list[dict], rows: int) -> dict | None:
    """The rows bucket for a `rows`-token prompt: its first chunk size first, then the
    prompt-minus-one / prompt spellings, then the last rows bucket seen at all."""
    for wanted in (prompt_chunk_rows(rows), rows - 1 if rows >= 2 else rows, rows):
        for snap in reversed(snapshots):
            if snap.get("kind") == "rows" and snap.get("rows") == wanted:
                return snap
    return next((s for s in reversed(snapshots) if s.get("kind") == "rows"), None)

PROFILE_RE = re.compile(r"prefill-prof\s+(total|gap|rows|[a-z_]+)\s+(.*)$")
KV_RE = re.compile(r"(\w+)=([^\s,]+)")
CAT_US_RE = re.compile(r"([a-z0-9_]+):(\d+)")


def parse_profile_line(line: str) -> dict | None:
    """One `prefill-prof ...` snapshot line (the log tag may precede it) into a dict, or None."""
    m = PROFILE_RE.search(line)
    if not m:
        return None
    kind, rest = m.group(1), m.group(2)
    out: dict = {"kind": kind}
    if kind == "rows":
        m2 = re.match(r"rows=(\d+)\s+calls=(\d+)\s+layers=(\d+)\s+total_us=(\d+)\s+per_layer_us=(\d+)\s+cat_us=(.*)$", rest)
        if not m2:
            return None
        out.update(rows=int(m2.group(1)), calls=int(m2.group(2)), layers=int(m2.group(3)),
                   total_us=int(m2.group(4)), per_layer_us=int(m2.group(5)),
                   cat_us={name: int(v) for name, v in CAT_US_RE.findall(m2.group(6))})
        return out
    for key, value in KV_RE.findall(rest):
        if key in ("us", "calls", "layers", "total_us", "per_layer_us"):
            out[key] = int(value)
        elif key == "pct":
            out[key] = float(value)
        else:
            out[key] = value
    return out


def parse_snapshots(log_text: str) -> list[dict]:
    """All parsed profile lines of an engine log, in order (periodic snapshots, then the final)."""
    return [p for line in log_text.splitlines() if (p := parse_profile_line(line))]


def parse_nvidia_smi(line: str) -> dict | None:
    """One `nvidia-smi --query-gpu=... --format=csv,noheader,nounits` row."""
    fields = [f.strip() for f in line.split(",")]
    if len(fields) < 7:
        return None
    try:
        return {"ts": fields[0], "index": int(fields[1]), "name": fields[2],
                "power_w": float(fields[3]), "sm_mhz": int(fields[4]), "mem_mhz": int(fields[5]),
                "temp_c": float(fields[6]), "util_gpu_pct": float(fields[7]) if len(fields) > 7 else None,
                "power_limit_w": float(fields[8]) if len(fields) > 8 else None}
    except ValueError:
        return None


def summarize_samples(samples: list[dict]) -> dict:
    if not samples:
        return {"n": 0, "power_w": None, "sm_mhz": None, "mem_mhz": None, "temp_c": None}
    def agg(key):
        vals = [s[key] for s in samples if isinstance(s.get(key), (int, float))]
        return {"mean": statistics.fmean(vals), "min": min(vals), "max": max(vals)} if vals else None
    return {"n": len(samples), "power_w": agg("power_w"), "sm_mhz": agg("sm_mhz"),
            "mem_mhz": agg("mem_mhz"), "temp_c": agg("temp_c")}


def stats(values: list[float]) -> dict:
    if not values:
        return {"n": 0, "median": None, "min": None, "max": None}
    return {"n": len(values), "median": statistics.median(values), "min": min(values), "max": max(values)}


def token_ids(n: int) -> list[int]:
    """Deterministic filler ids below any plausible vocabulary (the scan is about rows, not text)."""
    return [1000 + (i * 37) % 1000 for i in range(n)]


class SmiSampler(threading.Thread):
    def __init__(self, interval: float = 0.25):
        super().__init__(daemon=True)
        self.interval = interval
        self.samples: list[dict] = []
        self._stop = threading.Event()

    def run(self) -> None:
        cmd = ["nvidia-smi", "--query-gpu=timestamp,index,name,power.draw,clocks.sm,clocks.mem,"
               "temperature.gpu,utilization.gpu,power.limit", "--format=csv,noheader,nounits"]
        while not self._stop.is_set():
            try:
                out = subprocess.run(cmd, capture_output=True, text=True, timeout=5)
                for line in out.stdout.splitlines():
                    if (s := parse_nvidia_smi(line)):
                        self.samples.append(s)
            except (OSError, subprocess.SubprocessError):
                pass
            self._stop.wait(self.interval)

    def stop(self) -> None:
        self._stop.set()


class Engine:
    def __init__(self, cmd: list[str], log_path: Path):
        self.log = open(log_path, "w", encoding="utf-8")
        env = dict(os.environ, BASALT_PREFILL_PROF="1", BASALT_PREFILL_PROF_EVERY="1")
        self.p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                  stderr=self.log, env=env)
        while True:
            raw = self.p.stdout.readline()
            if not raw:
                raise RuntimeError(f"engine exited before READY:\n{log_path.read_text()[-2000:]}")
            if raw.startswith(b"READY"):
                break

    def request(self, n: int) -> dict:
        ids = ",".join(str(i) for i in token_ids(n))
        self.p.stdin.write(f"GEN 1 temperature=0 {ids}\n".encode())
        self.p.stdin.flush()
        prompt_ms = None
        while True:
            raw = self.p.stdout.readline()
            if not raw:
                raise RuntimeError("engine exited during a request")
            f = raw.decode("utf-8", errors="replace").split()
            if not f:
                continue
            if f[0] == "ERR":
                raise RuntimeError(" ".join(f))
            if f[0] == "PP" and len(f) >= 4:
                prompt_ms = float(f[3])
            elif f[0] == "DONE" and len(f) >= 4:
                return {"prompt": int(f[2]), "prompt_ms": float(f[3]), "decode_ms": float(f[4])}
            elif f[0] == "BDONE" and len(f) >= 5:
                return {"prompt": n, "prompt_ms": prompt_ms if prompt_ms is not None else 0.0,
                        "decode_ms": float(f[4])}

    def __enter__(self) -> "Engine":
        return self

    def __exit__(self, *exc) -> None:
        self.stop()

    def stop(self) -> None:
        try:
            self.p.stdin.write(b"QUIT\n")
            self.p.stdin.flush()
            self.p.wait(timeout=120)
        except Exception:
            self.p.kill()
        finally:
            self.log.close()


def run_size(engine: str, model: str, rows: int, reps: int, extra: list[str], work: Path) -> dict:
    cmd = [engine, "--model", model]
    if not any(a == "--max-context" for a in extra):
        cmd += ["--max-context", str(rows + 1024)]
    cmd += extra
    log_path = work / f"engine-{rows}.log"
    sampler = SmiSampler()
    sampler.start()
    times: list[float] = []
    try:
        with Engine(cmd, log_path) as eng:  # type: ignore[attr-defined]
            for _ in range(reps):
                times.append(eng.request(rows)["prompt_ms"])
    finally:
        sampler.stop()
        sampler.join(timeout=10)
    snapshots = parse_snapshots(log_path.read_text(encoding="utf-8", errors="replace"))
    rows_bucket = select_rows_bucket(snapshots, rows)
    return {"rows": rows, "reps": reps, "prompt_ms": stats(times), "prompt_ms_all": times,
            "rows_bucket": rows_bucket, "gpu": summarize_samples(sampler.samples),
            "engine_log": str(log_path)}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("engine")
    ap.add_argument("model")
    ap.add_argument("--rows", default="2048,3072,4096,8192,61440,200000",
                    help="comma-separated prompt lengths (one chunk of that size when <= 4096)")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--out", default="prefill-prof.json")
    args, extra = ap.parse_known_args()
    if extra and extra[0] == "--":
        extra = extra[1:]
    if args.reps < 1:
        ap.error("--reps must be at least 1")
    rows = []
    for part in args.rows.split(","):
        if not part.strip().isdigit() or int(part) <= 0:
            ap.error(f"bad --rows entry: {part!r}")
        rows.append(int(part))
    work = Path(args.out).with_suffix(".work")
    work.mkdir(parents=True, exist_ok=True)
    report = {"tool": "tools/prefill_prof.py", "engine": args.engine, "model": args.model,
              "env": {"BASALT_PREFILL_PROF": "1", "BASALT_PREFILL_PROF_EVERY": "1"},
              "sizes": []}
    for r in rows:
        print(f"prefill-prof: {r} tokens x{args.reps}", flush=True)
        report["sizes"].append(run_size(args.engine, args.model, r, args.reps, extra, work))
    Path(args.out).write_text(json.dumps(report, indent=2), encoding="utf-8")
    for s in report["sizes"]:
        bucket, gpu = s["rows_bucket"], s["gpu"]
        print(f"rows={s['rows']} prompt_ms median={s['prompt_ms']['median']} "
              f"bucket_total_us={bucket['total_us'] if bucket else None} "
              f"per_layer_us={bucket['per_layer_us'] if bucket else None} "
              f"gpu_power_mean_w={gpu['power_w']['mean'] if gpu['power_w'] else None}")
    print(f"report: {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
