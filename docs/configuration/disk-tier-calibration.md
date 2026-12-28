# The disk tier's calibration

With the conversation cache on disk (`--conversation-cache-disk-mib`), a parked conversation is worth reading back only when that is quicker than reading its tokens again. Whether it is depends on the directory's disk and on the model, so the engine prices both itself at the first start and keeps the figures for the next ones.

## Only the directory in use

The calibration measures the directory the disk tier actually uses: the `conversation-cache-dir` of the config entry or the engine's `--conversation-cache-dir`, as the operating system resolves it (a relative one against the engine's working directory, spaces kept). No other disk is measured, and when the tier is off or the directory cannot be opened nothing is measured at all. The record is that directory's: another path, or another volume behind the same path (where the platform names the volume: its GUID name on Windows, the file system id on Linux), is another record. A record older than seven days has its disk measured again, so a volume replaced behind one path and one name is corrected within a week at most.

## What is measured

- **The disk**, once per model, parked-cell format (`--kv`), directory, settings and build: a probe file of incompressible bytes written into `<cache dir>/calibration/`, read back through the disk tier's own reads (unbuffered positional reads, the tier's 4 MiB pieces with its 8 readers in file order), and removed on every path, a killed engine's included. The reads bypass the OS file cache; a volume whose reads cannot (a RAM disk, some network shares) is refused rather than priced from RAM. One pass runs before the timed ones, so the disk is not still busy with the probe's own write. The last read takes the same bytes hot through the OS file cache and is kept apart as the contrast (`page_cache_gbps`): it prices nothing. At most 256 MiB, never more than the tier's own budget or the volume's spare room beyond 8 GiB, bounded to 3 s; a slow disk gets a smaller file, not a longer wait.
- **The prefill rate**, once per model: with `--conversation-cache-prefill-probe N` (default 2048; 0 turns it off) a start that has no figure yet reads N synthetic tokens at position 0 through the session's own prefill entry, timed, and undoes the read (the workspaces, the cells, the rings, the graphs and the history go back to a fresh session's). Nothing of it is checkpointed, parked or matched against a prompt, and no request's time is ever taken for the model's rate. The read stays inside the context and the KV pool's room; a pool that will not back it is `prefill_no_room`, and the next start tries again.
- **The restore overhead**: a real restore from disk minus the time its file read took, averaged over the restores so far. The restore's file read itself is the observed read-back (`observed_read_gbps`), reported beside the probe's figure; it prices nothing.

The cost model compares `tokens / prefill rate` with `fixed read + image bytes / disk rate + restore overhead`, over the image's bytes at every length (the model's cells, the rings of its live state and one checkpoint, its ids and the store's own bytes), and gives the smallest length from which every longer image is worth the disk.

## The record

The figures are kept in `<cache dir>/calibration/<key>.cal`, one per scope, written whole through a rename and read back at the next start. A record of another scope is not reused; a record that is not a measurement is not kept. Two starts of one scope do not measure at once: the second waits briefly for the first's record, and says `fallback` with `reason=locked` when none comes.

## The `CALIB` line

The engine prints one line at the start (after the model's probe, or at once when the disk itself could not be measured) and again when a restore moves the length; `basalt calibrate` prints the same line. The server keeps the last one as `engine.calibration`. The log line beside it carries the reads as they were measured: every timed pass's bytes and microseconds, the shortest, median and longest piece and small read, and the time of day.

```
CALIB outcome=<calibrated|reused|disk_only|fallback> reason=<...> disk_measured=<0|1> prefill_measured=<0|1> restore_overhead_measured=<0|1>
      fallback=<0|1> bypassed_cache=<0|1> disk_latency_ms=<x> disk_gbps=<x> prefill_tok_s=<n> prefill_source=<none|probe|given>
      restore_overhead_ms=<x> crossover=<n|none|insufficient> max_context=<n> probe_bytes=<n> latency_samples=<n> passes=<n>
      page_cache_gbps=<x> observed_read_gbps=<x> observed_reads=<n> key=<hex>
```

| outcome | meaning |
|---|---|
| `calibrated` | Both rates measured; `crossover` is the length from which an image is worth the disk, or `none` when no length up to the context is. |
| `reused` | This start took its scope's record. |
| `disk_only` | The disk is measured and the model's figure is missing: `reason` is `prefill_disabled`, `prefill_no_room`, `prefill_refused` or `prefill_failed`, and `crossover=insufficient` until a start's probe measures it. |
| `fallback` | Nothing measured; `reason` says why, `fallback=1`, and `disk_gbps` is the fallback's 1.5 GB/s, which the engine's value eviction uses only as its own fallback. |

`crossover=insufficient` always means a rate was not measured; it is never a number that stands in for one.

## `basalt calibrate`

`basalt calibrate --dir DIR` runs the disk's calibration on a cache directory on its own, with no model and no GPU: the acceptance run of a machine before a release. `--probe-mib N` bounds the probe; `--prefill-tok-s X` with `--bytes-per-token B` (and `--fixed-bytes F`) price a linear image and give the `crossover`. The exit code is 0 for a measurement, 3 for a fallback, 2 for a usage error. A second run reuses the record (`outcome=reused`).
