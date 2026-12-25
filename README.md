<h1 align="center"><img src="assets/densillion-logo.png" alt="Densillion" width="520"></h1>

Densillion runs **Muse Glimmer 1.5 30B** and **Qwen4-35B-A3B** locally on Windows x64 with an NVIDIA Blackwell GPU.
The server includes browser chat and monitoring, plus OpenAI- and Anthropic-compatible APIs.

## v1.1.0

**[Download v1.1.0 for Windows x64](https://github.com/weih97837-design/densillion/releases/download/v1.1.0/densillion-v1.1.0-windows-x64.zip)** ·
[Release notes and source](https://github.com/weih97837-design/densillion/releases/tag/v1.1.0)

On an RTX 5070 Ti 16 GiB with Muse Glimmer 1.5 30B (IQ3_S_RCO full 52 layers + QuarkKV, `--no-kv-ram`),
large-chunk IQ3/GGUF prompting plus a stream-level L2 persisting window raised single 32K cold prefill
from **424.6 to 1,284.8 tok/s (3.03×)**, 12×90K + 4096 aggregate prefill from **3,909 to 4,426 tok/s**
and decode from **149.75 to 163.78 tok/s (+9.4%)**, and 4×200K + 4096 decode from **60.44 to 61.90 tok/s**,
all with 0 errors and 0 preempted. Tiered prefix snapshots are available as an opt-in
(`--exp glimmer_checkpoint_every=8192`) for branching questions on long documents.
On an RTX 5090 with the official 52-layer 30B NVFP4 pack, `draft_block_adapt` raised
12-way concurrent decode from **974.35 to 1066.58 tok/s (+9.47%)** with unchanged draft acceptance
and byte-identical output, and is now default on; `draft_graph` (+0.49%, noise) stays opt-in.

## v1.0.0

**[Download v1.0.0 for Windows x64](https://github.com/weih97837-design/densillion/releases/download/v1.0.0/densillion-v1.0.0-windows-x64.zip)** ·
[Release notes and source](https://github.com/weih97837-design/densillion/releases/tag/v1.0.0)

On an RTX 5090 (402.5 W, 30B pack, same settings), twelve concurrent decode requests reached a median
**997.7 tok/s** against 940.2 tok/s on v0.10.5 (**+6.1%**); the mixed 5-decode + 65K-prefill workload
reached **472.9 tok/s** against 459.3 (+3.0%) and the 65,536-token prefill took **16.30 s** against 16.75 s
(-2.7%). The speedup comes from the Basalt v0.11.0 ports: QuarkKV decode attention shares its cache
lookup and overlaps tile conversion, NVFP4 batch SwiGLU reuses activation loads and pairs tiles through
64-row windows, FP4 prefill loads adjacent weight fragments together, Windows keeps VirtualLock headroom
and names private commit and page faults in its stall report.

Single-request (solo) decode now leaves tree drafting for the trimmed linear draft window above
1,024 tokens of context: on an RTX 5070 Ti with a 32-layer fixture, 3.2K tokens of natural text ran
**10% faster** and 2.9K tokens of repeated text **69% faster**; on an RTX 5090 at a 198K-token prompt,
**34% faster** (98.5 vs 73.4 tok/s). Below 1,024 tokens the tree draft stays (6.8% faster at 490 tokens).
The DFlash2 drafter block now feeds its packed BF16 activations directly to the next product, and KV pool
admissions trim a read that gave way when the pool is short.

## v0.11.1-pre1 Windows preview

**[Download v0.11.1-pre1 for Windows x64](https://github.com/weih97837-design/densillion/releases/download/v0.11.1-pre1/densillion-v0.11.1-pre1-windows-x64.zip)** ·
[Release notes and source](https://github.com/weih97837-design/densillion/releases/tag/v0.11.1-pre1)

This preview brings Basalt v0.11.0's Glimmer and kernel improvements: QuarkKV decode attention shares
its cache lookup and overlaps tile conversion, NVFP4 batch SwiGLU reuses activation loads and pairs tiles
through 64-row windows, FP4 prefill loads adjacent weight fragments together, Windows keeps VirtualLock
headroom and names private commit and page faults in its stall report, and KV pool admissions trim a
read that gave way when the pool is short. The mixed profile now uses `no-kv-ram`: on an RTX 5090
RAM-backed QuarkKV made mixed prefill 39% slower and generation after a 65K prefill about 24 tok/s.

## Glimmer short prefill and checkpoint fixes in v0.10.5

Glimmer stages VRAM-backed QuarkKV for short text chunks from a 4,096-token prefix onward. New checkpoints
preserve the FP16 tail so a conversation can resume after the live cache rolls past the checkpoint.
On an RTX 5070 Ti at 255 W with a 32-layer Glimmer fixture, reading 105 new tokens after a cached 42,663-token
prefix took **35 ms**, down from **675–682 ms**. A rewind test reused **7,503 tokens** and read **10 new tokens**
in **16–17 ms**. Previously saved checkpoints can require a fresh prefill after upgrading.

## Glimmer short prompt additions in v0.10.4

Glimmer uses the staged attention path for short text chunks after a long VRAM-backed QuarkKV prefix when
there is room for the temporary GPU workspace. On an RTX 5070 Ti at 255 W with a 32-layer Glimmer fixture,
reading 45–46 new tokens after a cached 204K prefix took **89–95 ms**, down from about **3.11 s**.
The fix is automatic for the affected prompt chunks.

## Glimmer long-context fixes in v0.10.3

Native QuarkKV can keep the staged prefill path through 256K context by borrowing GPU memory above 131,072 tokens.
DFlash2 tree verification shares the common QuarkKV prefix across rows. The local RTX 5070 Ti development test
used a 32-layer Glimmer fixture at 255 W. A 139,264-token input took 28.6 seconds to prefill, down from 94.3 seconds.
QuarkKV decode improved from 27.5 to 46.2 tok/s at 32,768 tokens and from 18.0 to 33.4 tok/s at 61,440 tokens.
Both decode tests produced the same 128 token IDs before and after the change.

## Glimmer 1.5 30B benchmarks on RTX 5090

With v0.10.2, five decode requests finished in **16.79–16.83 seconds** during a 65,682-token cold prefill,
down from **19.97–23.08 seconds** on v0.10.1-pre1. P95 gaps between streamed output events fell from
**262.3–307.3 ms** to **60.0–60.8 ms** across the five streams. The engine spent **16.11–16.13 seconds**
reading the prompt during mixed load, up from **10.27–10.32 seconds**.

| Metric | v0.10.1-pre1 | v0.10.2 |
| --- | ---: | ---: |
| Mixed load, aggregate decode throughput | 332.9–384.9 tok/s | **456.5–457.5 tok/s** |
| Mixed load, reported mean decode per slot during prefill | 30.95–31.51 tok/s | **101.91–103.56 tok/s** |
| Mixed load, longest streamed output gap | 349.7–385.1 ms | **158.0–192.0 ms** |
| Mixed load, HTTP time to first token for the prefill request | 10.54–10.66 s | 16.25–16.26 s |
| Five-request decode-only throughput, streaming | 769.4–847.7 tok/s | **869.4–884.5 tok/s** |
| Standalone cold prefill, VRAM-backed QuarkKV, engine time | 8.389 s | 8.398 s |

The Windows runs used the same full Muse Glimmer 1.5 30B NVFP4 pack with DFlash2 (`spec=16`),
12 configured slots, and a limit of 262,144 tokens per slot. Each mixed run produced 7,680 decode tokens across
five requests. The long prompt reused zero tokens and returned the expected answer in both v0.10.2 runs.
The RTX 5090 power limit was unrecorded.

The mixed-load comparison includes a storage change. v0.10.1-pre1 stored sealed QuarkKV blocks in pinned RAM with
256 hot blocks per layer. The v0.10.2 deployment kept them in VRAM and enabled adaptive pacing. These figures compare
the two tested configurations. The per-slot figures are means over the prefill interval.

In a separate v0.10.2 decode-only test with 512 output tokens per request, median aggregate throughput was
651, 930, 812, 1,036, and 1,201 tok/s for 1, 2, 4, 8, and 12 concurrent requests, respectively. All 12 requests
completed. This concurrency test used short requests.

## Supported models

| Model | Model package | GPU and system memory | Default KV cache |
| --- | --- | --- | --- |
| **Muse Glimmer 1.5 30B** | [NVFP4 Basalt pack](https://huggingface.co/jesdga/Muse-Glimmer-1.5-Basalt) | The dense model needs enough VRAM for its weights and runtime memory. | FP16. Add `--kv quark` for native QuarkKV. |
| **Qwen4-35B-A3B** | [NVFP4 Basalt pack](https://huggingface.co/jesdga/Qwen4-35B-A3B-Basalt) | Routed experts that exceed GPU capacity can use system RAM. The model also needs SSD space for the pack. | QuarkKV. Compressed blocks use pinned system RAM when available. |

## Install on Windows

1. Use Windows 10 version 1903 or later on x64, one NVIDIA Blackwell GPU with compute capability 12.0, and a CUDA 13-compatible NVIDIA driver. Make the CUDA 13 cuBLAS libraries available on `PATH` or beside `densillion.exe`.
2. Unzip the Windows release. Install [uv](https://docs.astral.sh/uv/getting-started/installation/) and run the following in the extracted folder to set up Python and create the model directory. The server uses Python 3.12 through 3.14. uv can install a compatible interpreter.

   ```powershell
   uv sync --locked
   New-Item -ItemType Directory -Force models
   ```

3. Download the model you want to serve into the new `models` folder. The ZIP contains the server and tools. Model weights come from the separate downloads below.

### Start Muse Glimmer 1.5

Save [Muse-Glimmer-1.5-30B-NVFP4.basalt](https://huggingface.co/jesdga/Muse-Glimmer-1.5-Basalt/blob/main/Muse-Glimmer-1.5-30B-NVFP4.basalt) under `models` and run the command below.

```powershell
.\bin\densillion.exe serve .\models\Muse-Glimmer-1.5-30B-NVFP4.basalt --max-context 8192 --max-running 1
```

This starts one slot with an 8,192-token context and the default FP16 KV cache. Add `--kv quark` to compress older global-attention KV blocks. Add `--vision dynamic` to enable image inputs when using a pack with a vision projector.

For mixed workloads, the archive includes [`densillion_glimmer_mixed.json`](densillion_glimmer_mixed.json) with DFlash2,
RAM-backed QuarkKV, adaptive pacing, and 12 slots up to 256K each. The RTX 5090 benchmark above used the
VRAM-backed configuration described there.

```powershell
.\bin\densillion.exe serve --config .\densillion_glimmer_mixed.json
```

### Start Qwen4-35B-A3B

Save [Qwen4-35B-A3B-NVFP4.basalt](https://huggingface.co/jesdga/Qwen4-35B-A3B-Basalt/blob/main/Qwen4-35B-A3B-NVFP4.basalt) under `models` and run the command below.

```powershell
.\bin\densillion.exe serve .\models\Qwen4-35B-A3B-NVFP4.basalt --max-context 8192 --max-running 1
```

Qwen4 starts with QuarkKV. Increase `--max-context` or `--max-running` as memory allows. Each running slot can use the configured context length, so raising both can substantially increase memory use.

## Use the server

Open [the local dashboard](http://127.0.0.1:8080/) for chat, active slots, request history, hardware and logs. The server listens on `127.0.0.1:8080` by default.

| Client or task | Address or route |
| --- | --- |
| OpenAI-compatible client base URL | `http://127.0.0.1:8080/v1` |
| Anthropic-compatible client base URL | `http://127.0.0.1:8080` |
| List available model IDs | `GET /v1/models` |
| Chat Completions | `POST /v1/chat/completions` |
| Messages | `POST /v1/messages` |
| Server status and metrics | `GET /health` and `GET /metrics` |

To save launch options, put them in `densillion_config.json` and start with `.\bin\densillion.exe serve --config densillion_config.json`. Model paths in the file are relative to the file's directory. [Configuration reference](https://github.com/weih97837-design/densillion/blob/v0.10.5/manual/configuration.md)

## QuarkKV and memory

QuarkKV compresses the attention cache as conversations grow. KV format and storage depend on the loaded model.

- **Muse Glimmer 1.5** also accepts FP8, INT8 and NVFP4 KV. With QuarkKV, older global-attention keys and values use K3V2 blocks. The first 128 tokens, recent tokens and sliding-window layers stay in FP16. Sealed blocks stay in VRAM by default. To move them into pinned system RAM with a GPU cache of 256 recent sealed blocks per layer, use `--kv quark --kv-ram --kv-ram-cache 256`. The weights and FP16 KV still need GPU memory.
- **Qwen4-35B-A3B** uses QuarkKV in the release build. When enough system RAM is available, compressed blocks are stored in pinned RAM with a GPU block cache. Add `--no-kv-ram` to keep them in VRAM.
- **Both models** support batch decoding. QuarkKV uses one GPU. The conversation cache can park state in RAM or on SSD for reuse across requests and restarts.

See the [KV and conversation cache guide](https://github.com/weih97837-design/densillion/blob/v0.10.5/manual/cache.md) for memory budgets and storage behaviour. Earlier throughput and long-context results cover Qwen4 on the versions and hardware listed with those measurements. [Historical Qwen4 results](https://github.com/weih97837-design/densillion/blob/5c7f4c2d85c14e74a614bd99449972ff8e0a7141/README.md#quarkkv-against-an-nvfp4-kv-cache-measured-with-v083)

## Documentation for v0.10.5

| Topic | Guide |
| --- | --- |
| Muse Glimmer 1.5 | [Model pack, KV modes and RAM cache](https://github.com/weih97837-design/densillion/blob/v0.10.5/manual/museglimmer.md) |
| Qwen4-35B-A3B | [Model pack, long context, drafting and media](https://github.com/weih97837-design/densillion/blob/v0.10.5/manual/qwen4.md) |
| Server options | [Model aliases, slots, vision and network settings](https://github.com/weih97837-design/densillion/blob/v0.10.5/manual/configuration.md) |
| Build from source | [v0.10.5 source tree](https://github.com/weih97837-design/densillion/tree/v0.10.5) · [Build instructions](https://github.com/weih97837-design/densillion/blob/v0.10.5/manual/building.md) |

## License and credits

Densillion is based on Basalt and is distributed under the [MIT license](LICENSE). It incorporates code from Strata,
Infernix, ggml and llama.cpp, and NInfer. [Third-party notices](THIRD_PARTY_LICENSES)

The model packs have separate licenses on their model cards. [Muse Glimmer 1.5](https://huggingface.co/jesdga/Muse-Glimmer-1.5-Basalt) ·
[Qwen4-35B-A3B](https://huggingface.co/jesdga/Qwen4-35B-A3B-Basalt)
