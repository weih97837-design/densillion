# v1.1.0

Densillion v1.1.0 brings large-chunk IQ3/GGUF prompting and a stream-level L2 persisting window to the Muse Glimmer 1.5 30B (IQ3_S_RCO + QuarkKV) line; both are measured on the local RTX 5070 Ti 16 GiB.

## Measured gains (RTX 5070 Ti 16 GiB, IQ3_S_RCO full 52 layers + QuarkKV, `--no-kv-ram`, 1024 MiB VRAM reserve)

| Workload | Prefill (aggregate) | Prefill gain | Decode (aggregate) | Decode gain |
| --- | ---: | ---: | ---: | ---: |
| 12×90K prompt + 4096 generated | 3,909 → **4,426 tok/s** | **+13.2%** | 149.75 → **163.78 tok/s** | **+9.4%** |
| 4×200K prompt + 4096 generated | 4,158 → **4,203 tok/s** | +1.1% | 60.44 → **61.90 tok/s** | **+2.4%** |
| Single 32K cold prefill | 424.6 → **1,284.8 tok/s** | **3.03×** | — | — |

All primary runs finished with 0 errors and 0 preempted. Confirmation passes of the final v1.1.0 binary landed at 154.6–157.8 tok/s decode on 12×90K (with 0–4 scheduler preemptions) and 60.6–61.0 tok/s on 4×200K with 0 preemptions; GPU stayed at ~255 W / 65 °C with no thermal throttle. One 4×200K pass recorded 56.95 tok/s while unrelated processes contended for the machine; its clean rerun returned 60.60 tok/s. All clean passes remain above the v1.0.0 baseline (149.75 and 60.44 tok/s).

## What changed

- **IQ3/GGUF kChunk PromptPath** (`c79d92ce0`): 2048-token chunks with 64-row MMQ tiles replace the old 16-row window for GGUF prompts, plus a `PromptPath` accessor and `draft_commit_from`. Single 32K prefill rose 3.03×; independent-copy verification confirmed both official baselines.
- **Perence-style stream L2 persisting window** (`183645a23`, default on): pins `min(L2×5/8, 60 MiB)` of the hot FP16 SWA ring on the decode stream via `cudaStreamAttributeAccessPolicyWindow` (Persisting / Streaming, hitRatio=1) without draining concurrent streams. `prefill_chunk` unpins via RAII so prompt GEMMs get the full L2, then restores. Disable with `--exp glimmer_l2_pin=0`.
- **Tiered prefix snapshots** (`86f25480d`, opt-in): `--exp glimmer_checkpoint_every=8192` adds 64-aligned interval checkpoints (≤8K every 512, ≤32K every 1024, >32K every 8192). On a 27K-token document with a branching second question, the second question re-read 27,011 → 899 tokens (−96%). Default off: enabling it by default slowed the 12×90K baseline by 7.2%, so it is kept as an explicit opt-in.

## Rejected by local measurement (not included)

- `kMaxChunks=128` split-KV: 4×200K decode halved (61.90 → 30.93 tok/s) and 12×90K fell to 156.94 tok/s.
- `glimmer_prefill_chunk_cap=1024`: 12×90K decode 162.03 vs 163.78 tok/s.
- Default tiered snapshots: 12×90K decode 152.84 vs 163.78 tok/s.

## 5090 verification (final build)

Interleaved 3-round A/B on RTX 5090 with the official 52-layer 30B NVFP4 pack, 12 concurrent × 8192 ctx × 256 tok (`BENCH12_SPEC=16`, no `drafts_off_from_slots`), executed by the 5090 agent via Synapse:

| Arm | Median aggregate tok/s | vs ctrl |
| --- | ---: | ---: |
| `ctrl` | 974.35 | — |
| `draft_block_adapt=1` | **1066.58** | **+9.47%** (+9.3~10.3% across all 3 rounds) |
| `draft_graph=1` | 979.16 | +0.49% (noise) |

All 9 runs: 0 errors, 3072 tokens (256 × 12), `finish=length`, `acc=100%`, `dl=4.9` unchanged, generated text byte-identical to ctrl, no thermal throttle (36.1–53.7 °C, SW/HW Thermal Slowdown 0 us). **`draft_block_adapt` is now default on; `draft_graph` stays default 0.** Full report: `Z:\Densillion测试\v1.1.0-drafter-ab-20261226\Result.md`.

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
