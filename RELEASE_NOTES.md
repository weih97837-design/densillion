# v1.0.0

Densillion v1.0.0 brings the Basalt v0.11.0 Glimmer and kernel improvements to the v0.10.5 line, with the solo draft policy retuned from measurements.

## Measured gains vs v0.10.5 (RTX 5090, 402.5 W, same 30B pack and settings)

| Metric | v0.10.5 | v1.0.0 | Change |
| --- | ---: | ---: | ---: |
| 12 concurrent decode requests, aggregate | 940.2 tok/s | **997.7 tok/s** | **+6.1%** |
| Slowest stream two-second low | 61.5 tok/s | 65.0 tok/s | +5.7% |
| Worst stream P95 gap | 42.29 ms | 39.94 ms | -5.6% |
| Mixed 5 decode + 65,536-token prefill, decode aggregate | 459.3 tok/s | **472.9 tok/s** | **+3.0%** |
| 65,536-token prefill HTTP time | 16.750 s | **16.302 s** | **-2.7%** |

The runs used the same model file and config, three rounds of pure decode and six rounds of mixed load per version, no errors or stalls.

## What changed

- **QuarkKV decode attention**: the decode cache lookup is shared between keys and values, decode attention tile copies overlap their conversion, and query fragment packing overlaps the first cache tile.
- **NVFP4 batch SwiGLU**: BF16 activation loads are reused across gate and up in 16-row windows, and gate/up tiles are paired through 64-row windows.
- **FP4 prefill**: adjacent FP4 weight fragments are loaded together.
- **DFlash2 drafter**: the drafter block feeds its packed BF16 activations directly to the next product; its scratch is smaller. Within a multi-slot draft pass, each session's stream is ordered device-side with an event instead of a host wait on every slot (12 slots: up to 11 host waits a round removed).
- **Solo draft policy**: for QuarkKV, tree drafting is kept under 1,024 tokens of context and the trimmed linear draft window (sized by the cost-aware policy) is used from 1,024 up (`glimmer_quark_linear_draft_from=1024`, also the new default). On a 32-layer fixture at 255 W, a 3.2K-token natural prompt ran 10% faster and a 2.9K-token repeated prompt 69% faster; on a 198K-token prompt on an RTX 5090, 34% faster (98.5 vs 73.4 tok/s). At 490 tokens the tree stays 6.8% faster.
- **Windows memory**: pinned RAM keeps VirtualLock headroom in the working-set minimum, and the Windows stall report names private commit and total page faults.
- **KV pool pressure**: an admission the pool cannot back trims a read that gave way (BYIELD) to the cells it has read, and a read that gave way becomes an idle conversation when nothing runs (upstream #4064). The mixed profile keeps decode's priority: a waiting slot does not trigger preemption.
- **Mixed profile**: `densillion_glimmer_mixed.json` uses `no-kv-ram`. On an RTX 5090, RAM-backed QuarkKV made mixed prefill HTTP 39% slower and generation after a 65K-token prefill fell from 123-155 to about 24 tok/s.

## Local verification (RTX 5070 Ti, 255 W, 32-layer Glimmer fixture)

- Unit and parity tests pass: `kv_pool_test`, `pool_floor_room_test`, `engine_session_test`, `program_header_tests`, `museglimmer_attn_rowshare_parity`, `window_gemm_parity`, `fp4_dense_tma_test`.
- Twelve concurrent completions (256 tokens each) through the Windows server: baseline builds 460-491 tok/s; with the drafter activation change and event-based ordering the median was 492 tok/s, within the run-to-run spread.
- The pruned fixture's draft acceptance is 41% at a 1024-token prefill, 28% at 2048, and collapses at 4096 regardless of `--kv-ram`; a full 30B pack needs more than the 16 GiB of a 5070 Ti for its dense weights.

The release includes a Windows x64 ZIP and a Git source tag for self-builds.
