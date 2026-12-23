# Densillion v0.10.0

This Windows x64 release targets NVIDIA Blackwell (sm_120). It includes Qwen4-35B-A3B and Muse Glimmer 1.5.

- Muse Glimmer 1.5 keeps FP16 as its default. Select native K3V2 for global attention with `--kv quark` or
  `"kv": "quark"`. It uses compressed blocks for prefill and decode, including batch decode.
- Glimmer can store sealed KV blocks in pinned RAM with `--kv-ram`. `--kv-ram-cache N` controls the number of
  recent sealed blocks cached in VRAM per layer.
- Glimmer conversation snapshots carry a new format identifier. Restoring an incompatible snapshot or an unavailable
  prefix triggers a fresh prefill.
- Qwen4 retains its default QuarkKV format and its RAM block cache. Legacy `--kv-resident` streaming remains
  unavailable with QuarkKV. Both models use one GPU for this format.
- The Windows package uses the release flag set with `DENSILLION_KV_TEST=OFF`.

The RTX 5090 concurrency and context matrix and full pack-level Glimmer quality measurements are pending. The
Qwen benchmarks in the README retain their original engine versions and test conditions.
