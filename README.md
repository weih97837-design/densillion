<h1 align="center"><img src="assets/densillion-logo.png" alt="Densillion" width="520"></h1>

Densillion runs **Muse Glimmer 1.5 30B** and **Qwen4-35B-A3B** locally on Windows x64 with an NVIDIA Blackwell GPU.
The server includes browser chat and monitoring, plus OpenAI- and Anthropic-compatible APIs.

**[Download v0.10.2 for Windows x64](https://github.com/weih97837-design/densillion/releases/download/v0.10.2/densillion-v0.10.2-windows-x64.zip)** ·
[Release notes and source](https://github.com/weih97837-design/densillion/releases/tag/v0.10.2)

## Glimmer mixed-load profile

v0.10.2 includes [`densillion_glimmer_mixed.json`](https://github.com/weih97837-design/densillion/blob/v0.10.2/densillion_glimmer_mixed.json) for single-GPU Muse Glimmer 1.5 with DFlash2 and
RAM-backed QuarkKV. It configures 12 slots with a 262,144-token limit per slot. With the model in the archive's
`models` directory, start it with the bundled configuration.

```powershell
.\bin\densillion.exe serve --config .\densillion_glimmer_mixed.json
```

On the RTX 5070 Ti development fixture at 255 W, the slowest of five concurrent decode streams averaged
73.2–73.7 tok/s and delivered at least 63 tok/s in the measured two-second windows. The 65,682-token cold prompt
took 55.7–57.2 seconds to read. This used a 32-layer Glimmer fixture with DFlash2 and roughly 9K cached tokens
per decode stream. Full-model throughput and 12 simultaneously near-full slots remain to be measured on RTX 5090.

## Glimmer prefill fix in v0.10.1

The release reduces per-position attention masking and stages eligible compressed KV rows in shared FP16 scratch for
QuarkKV, INT8, NVFP4 and FP8. Staged 32-key tiles use Basalt's 12-warp attention kernel.

### Production RTX 5090 validation

The production Windows test of the same fixes in v0.10.1-pre1 used Muse Glimmer 1.5 30B NVFP4 with DFlash2, one RTX
5090, and 12 slots at up to 262,144 tokens per slot. The 65,682-token prompts below were cold reads with zero reused
tokens. Reported throughput is from the engine's prompt-read timing.

| Test | v0.10.0 reference | v0.10.1-pre1 validation |
| --- | ---: | ---: |
| Cold prefill alone, INT8 KV | | 7.94 s (8,276 tok/s) |
| Cold prefill alone, QuarkKV in VRAM | | 8.39 s (7,830 tok/s) |
| Cold prefill alone, QuarkKV in pinned RAM | | 8.73 s (7,525 tok/s) |
| Cold prefill beside five decode requests, QuarkKV in pinned RAM | 296.60 s (221 tok/s) | 10.27–10.32 s (6,362–6,396 tok/s) |
| Five decode requests alongside prefill, 7,680 generated tokens | about 310 s | 19.97–23.08 s |
| Five decode requests alone, 7,680 generated tokens | 8.89 s | 9.12–9.88 s |

Both cold mixed runs returned the expected long-context answer. During prefill, active decode slots averaged about
31 tok/s each. Per-stream P95 output-event gaps were 262–307 ms, with a longest observed gap of 385 ms.
The mixed runs used the same pack and QuarkKV settings. Conversation cache limits differed between the old reference
and the validation configuration, and both validation runs reported zero reused prompt tokens.

## Supported models in v0.10.1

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

To save launch options, put them in `densillion_config.json` and start with `.\bin\densillion.exe serve --config densillion_config.json`. Model paths in the file are relative to the file's directory. [Configuration reference](https://github.com/weih97837-design/densillion/blob/v0.10.1/manual/configuration.md)

## QuarkKV and memory

QuarkKV compresses the attention cache as conversations grow. KV format and storage depend on the loaded model.

- **Muse Glimmer 1.5** also accepts FP8, INT8 and NVFP4 KV. With QuarkKV, older global-attention keys and values use K3V2 blocks. The first 128 tokens, recent tokens and sliding-window layers stay in FP16. Sealed blocks stay in VRAM by default. To move them into pinned system RAM with a GPU cache of 256 recent sealed blocks per layer, use `--kv quark --kv-ram --kv-ram-cache 256`. The weights and FP16 KV still need GPU memory.
- **Qwen4-35B-A3B** uses QuarkKV in the release build. When enough system RAM is available, compressed blocks are stored in pinned RAM with a GPU block cache. Add `--no-kv-ram` to keep them in VRAM.
- **Both models** support batch decoding. QuarkKV uses one GPU. The conversation cache can park state in RAM or on SSD for reuse across requests and restarts.

See the [KV and conversation cache guide](https://github.com/weih97837-design/densillion/blob/v0.10.1/manual/cache.md) for memory budgets and storage behaviour. Earlier throughput and long-context results cover Qwen4 on the versions and hardware listed with those measurements. [Historical Qwen4 results](https://github.com/weih97837-design/densillion/blob/5c7f4c2d85c14e74a614bd99449972ff8e0a7141/README.md#quarkkv-against-an-nvfp4-kv-cache-measured-with-v083)

## Documentation for v0.10.1

| Topic | Guide |
| --- | --- |
| Muse Glimmer 1.5 | [Model pack, KV modes and RAM cache](https://github.com/weih97837-design/densillion/blob/v0.10.1/manual/museglimmer.md) |
| Qwen4-35B-A3B | [Model pack, long context, drafting and media](https://github.com/weih97837-design/densillion/blob/v0.10.1/manual/qwen4.md) |
| Server options | [Model aliases, slots, vision and network settings](https://github.com/weih97837-design/densillion/blob/v0.10.1/manual/configuration.md) |
| Build from source | [v0.10.1 source tree](https://github.com/weih97837-design/densillion/tree/v0.10.1) · [Build instructions](https://github.com/weih97837-design/densillion/blob/v0.10.1/manual/building.md) |

## License and credits

Densillion is based on Basalt and is distributed under the [MIT license](LICENSE). It incorporates code from Strata,
Infernix, ggml and llama.cpp, and NInfer. [Third-party notices](THIRD_PARTY_LICENSES)

The model packs have separate licenses on their model cards. [Muse Glimmer 1.5](https://huggingface.co/jesdga/Muse-Glimmer-1.5-Basalt) ·
[Qwen4-35B-A3B](https://huggingface.co/jesdga/Qwen4-35B-A3B-Basalt)
