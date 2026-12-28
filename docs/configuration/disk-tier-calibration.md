# The disk tier's calibration

With the conversation cache on disk (`--conversation-cache-disk-mib`), a parked conversation is worth reading back only when that is quicker than reading its tokens again. Whether it is depends on the cache directory's disk and on the model, so the engine prices both itself: at the start it measures the disk, with the first long prompt read it has the model's rate, and it keeps the figures for the next start.

## What is measured

- **The disk**, once per model, parked-cell format (`--kv`), cache directory and build: a probe file of incompressible bytes, at most 256 MiB and never more than the tier's own budget or the volume's spare room beyond 8 GiB, written into `<cache dir>/calibration/` and read back as a restore reads an image (small reads for the fixed part of a read, 4 MiB pieces with 8 readers in flight for the rate). The reads bypass the OS file cache; a volume whose reads cannot (a RAM disk, some network shares) is refused rather than priced from RAM. One pass runs before the timed ones, so the disk is not still busy with the probe's own write. The file is removed on every path, a killed engine's included. The whole probe is bounded (3 s; a slow disk gets a smaller file, not a longer wait).
- **The prefill rate**: the net read time of the first prompt read of at least 256 tokens. A later read replaces it only when it is quicker, so a read under load never lowers the figure.
- **The restore overhead**: a restore from disk minus the time its file read took, averaged over the restores so far.

The cost model compares `tokens / prefill rate` with `fixed read + image bytes / disk rate + restore overhead`, over the image's bytes at every length (the model's cells, the rings of its live state and one checkpoint, its ids and the store's headers), and gives the smallest length from which every longer image is worth the disk.

## The record

The figures are kept in `<cache dir>/calibration/<key>.cal`, one record per scope (model words, format, directory, settings), written whole through a rename and read back at the next start. A record of another scope is not reused; a record that is not a measurement is not kept. Two starts of one scope do not measure at once: the second waits briefly for the first's record, and says `fallback` with `reason=locked` when none comes.

## The `CALIB` line

The engine prints one line at the start, and another when a read or a restore moves the length; `basalt calibrate` prints the same line. The server keeps the last one as `engine.calibration`.

```
CALIB outcome=<calibrated|reused|disk_only|fallback> reason=<none|locked|no_room|not_device_read|probe_failed|timed_out>
      disk_measured=<0|1> prefill_measured=<0|1> restore_overhead_measured=<0|1> fallback=<0|1> bypassed_cache=<0|1>
      disk_latency_ms=<x> disk_gbps=<x> prefill_tok_s=<n> prefill_source=<none|read|given> restore_overhead_ms=<x>
      crossover=<n|none|insufficient> max_context=<n> probe_bytes=<n> latency_samples=<n> passes=<n> key=<hex>
```

| outcome | meaning |
|---|---|
| `calibrated` | Both rates measured; `crossover` is the length from which an image is worth the disk, or `none` when no length up to the context is. |
| `reused` | This start took its scope's record. |
| `disk_only` | The disk is measured, the prefill rate not yet: `crossover=insufficient` until the first long read. |
| `fallback` | Nothing measured; `reason` says why, `fallback=1`, and `disk_gbps` is the fallback's 1.5 GB/s, which the engine's value eviction uses only as its own fallback. |

`crossover=insufficient` always means a rate was not measured; it is never a number that stands in for one.

## `basalt calibrate`

`basalt calibrate --dir DIR` runs the calibration on a cache directory on its own, with no model and no GPU: the acceptance run of a machine before a release. `--probe-mib N` bounds the probe; `--prefill-tok-s X` with `--bytes-per-token B` (and `--fixed-bytes F`) price a linear image and give the `crossover`. The exit code is 0 for a measurement, 3 for a fallback, 2 for a usage error. A second run reuses the record (`outcome=reused`).
