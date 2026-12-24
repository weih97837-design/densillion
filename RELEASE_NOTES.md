# v0.11.1-pre1

Windows preview of v0.11.1. Based on the v0.10.5 line, it brings Basalt v0.11.0's Glimmer and kernel improvements.

- **QuarkKV decode attention.** The decode cache lookup is shared between keys and values, and decode attention tile copies overlap their conversion.
- **NVFP4 batch SwiGLU.** BF16 activation loads are reused across gate and up in 16-row windows, and gate/up tiles are paired through 64-row windows.
- **FP4 prefill.** Adjacent FP4 weight fragments are loaded together.
- **Windows memory.** Pinned RAM keeps VirtualLock headroom in the working-set minimum, and the Windows stall report names private commit and total page faults.
- **KV pool pressure.** An admission the pool cannot back trims a read that gave way (BYIELD) to the cells it has read, and a read that gave way becomes an idle conversation when nothing runs (upstream #4064). The mixed profile keeps decode's priority: a waiting slot does not trigger preemption.
- **Mixed profile.** `densillion_glimmer_mixed.json` now uses `no-kv-ram`. On an RTX 5090 at 300 W with the 30B pack, RAM-backed QuarkKV made mixed prefill HTTP 39% slower and generation after a 65K-token prefill fell from 123-155 to about 24 tok/s; VRAM-backed QuarkKV avoids both.

## Local verification

RTX 5070 Ti at 255 W, 32-layer Glimmer fixture with DFlash2.

- The unit and parity tests pass: `kv_pool_test`, `pool_floor_room_test`, `engine_session_test`, `program_header_tests`, `museglimmer_attn_rowshare_parity`, `window_gemm_parity`, `fp4_dense_tma_test`.
- Twelve concurrent completions (256 tokens each) through the Windows server with the mixed profile defaults reached about 460-490 tok/s aggregate.
- The pruned fixture's draft acceptance is 41% at a 1024-token prefill, 28% at 2048, and collapses at 4096 regardless of `--kv-ram`; a full 30B pack needs more than the 16 GiB of a 5070 Ti for its dense weights.

The release includes a Windows x64 ZIP and a Git source tag for self-builds.
