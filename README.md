<h1 align="center"><img src="assets/densillion-logo.png" alt="Densillion" width="520"></h1>

<p align="center"><b>Densillion v0.10.0 — Native QuarkKV Backend for NVIDIA Blackwell</b></p>

Densillion serves Qwen4-35B-A3B and Muse Glimmer 1.5 on Windows x64 with an NVIDIA Blackwell GPU (compute capability 12.0).
The server provides OpenAI- and Anthropic-compatible APIs and a web UI for requests, slots, hardware and logs.

| Model | Default KV | Native QuarkKV | RAM offload for QuarkKV | Batch decode |
|---|---|---|---|---|
| [Qwen4-35B-A3B](manual/qwen4.md) | `quark` | Yes | Pinned RAM with a VRAM block cache by default, subject to available RAM | Yes |
| [Muse Glimmer 1.5](manual/museglimmer.md) | `fp16` | Opt in with `--kv quark`. The global layers use K3V2 and the sliding-window layers keep FP16. | Opt in with `--kv-ram`. The most recent sealed blocks are cached in VRAM. | Yes |

Both models require one GPU for QuarkKV. Legacy `--kv-resident` streaming is unavailable with `quark`. Glimmer's
other release formats remain `fp16`, `fp8`, `int8` and `nvfp4`. The RTX 5090 validation matrix and Glimmer
quality measurements are pending. The benchmark sections below describe the Qwen runs on the versions listed there.

Download the [.basalt Glimmer pack](https://huggingface.co/jesdga/Muse-Glimmer-1.5-Basalt) or the
[Qwen4 pack](https://huggingface.co/jesdga/Qwen4-35B-A3B-Basalt). Use the pack path in the [server config](manual/configuration.md)
or pass it directly from the unpacked Windows distribution.

```powershell
.\bin\densillion.exe serve .\models\Muse-Glimmer-1.5-30B-NVFP4.basalt --kv quark --max-context 8192 --max-running 1
```

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/quarkkv-logo-dark.png">
    <img src="assets/quarkkv-logo.png" alt="QuarkKV" width="380">
  </picture>
</p>

## QuarkKV against an NVFP4 KV cache (measured with v0.8.3)

Both columns are formats of the **KV cache**; the model weights are NVFP4 either way. Measured on an RTX 5090 with
40,000-token documents, one English and one Chinese, with v0.8.3; what changed since is below the table.

| | NVFP4 KV | QuarkKV |
|---|---:|---:|
| Bits per stored value, scales included | 4.5 | keys 3.3, values 2.3 |
| VRAM per token of context | 6.4 KB | **4.5 KB** (30% less) |
| Prompt reading | 19,300 tokens/s | **20,000 tokens/s** (4% faster) |
| Decoding | **about 5% faster** | |
| Same next token as the reference, continuing the text (English / Chinese) | 94.6% / 90.4% | **95.3% / 91.4%** |
| The same, on passages repeated from far back (English / Chinese) | 99.6% / 99.6% | 99.7% / 99.5% |
| KL divergence from the reference, continuing the text (English / Chinese) | 0.024 / 0.037 | **0.019 / 0.032** |
| The same, on passages repeated from far back (English / Chinese) | **0.0034 / 0.0078** | 0.0035 / 0.0097 |

The reference is the engine on QuarkKV's own path with nothing compressed, every key and value in FP16. A lower KL
divergence is closer to it. About 4,000 positions are scored in each case. QuarkKV is closer on continuing the text; on
repeated passages NVFP4 is as close or closer, within what these measurements can tell apart. QuarkKV's main gain is
the memory. The NVFP4 column also carries
whatever differs between its kernels and the reference's. Qwen4 release builds offer QuarkKV. The NVFP4 column and the
reference were measured with a test build.

Since then:

- **v0.8.4**: the indexer's keys are FP8, so the KV and its keys take about 4.2 KB a token. Quality on the same
  documents is within noise of v0.8.3.
- **v0.8.5**: the compressed blocks are in system RAM by default (below). VRAM keeps about 1.2 KB a token (the
  indexer's keys and the position tables) and a cache of the most used blocks. The output is the same.

### Finding facts in documents of up to about 980K tokens

A retrieval test against FP16 and NVFP4 KV caches, on an RTX 5090 with the v0.8.4 engine (a test build, since a
release offers QuarkKV only), one slot with 1,048,576 tokens of context. Each document is a Chinese work log with the
facts hidden among thousands of records of the same form. It asks 31 questions: direct lookups, values changed or
reverted later, three-step lookups, lists, 32-character strings to copy, and facts that are not in the document. There
are three documents per length, so 93 questions.

| Correct answers, of 93 | FP16 KV | NVFP4 KV | QuarkKV |
|---|---:|---:|---:|
| 120K tokens | 90 | 89 | 90 |
| 250K tokens | 87 | 88 | 87 |
| 500K tokens | 89 | 89 | 88 |
| 980K tokens | 75 | 77 | 73 |
| Peak VRAM of the run | 31.0 GiB | 29.3 GiB | **26.7 GiB** |
| Prompt reading at 980K | **58.7 s** | 70.2 s | 67.2 s |

The differences between the three are too small for this test to tell apart. All three lose answers at 980K, FP16
included, mostly on the three-step lookups and on the facts that are not there, where the model often makes up a code
instead of saying it found none. With FP16, only about half of the experts that the other two runs hold in VRAM still
fit there. These runs had the model's thinking off.

### Reasoning over long documents

Does reasoning get worse as the document grows? Measured with v0.8.5-r3 on QuarkKV, thinking on. Each question needs
several steps: adding up stock movements, ordering events dated against each other, applying a rule with an exception
and an amendment, following a value through a chain of changes. The same questions and clues are put into documents of
three lengths, so only the filler differs. There are 50 questions per length, ten per document, asked one after another
in one conversation.

| | 8K tokens | 250K tokens | 980K tokens |
|---|---:|---:|---:|
| Correct answers, of 50 | 48 | 50 | 48 |

No loss shows at this level of difficulty. The questions are close to the ceiling already at 8K, so this says nothing
about harder reasoning.

### Eight long conversations at once

Eight conversations of about 250K tokens each, decoding together, with v0.8.5-r3 on an RTX 5090. The prompts are read
first, so the speeds below are of decoding alone, the median of three rounds:

| QuarkKV's blocks | Decode, all eight | The KV's VRAM ceiling |
|---|---:|---:|
| In VRAM (`--no-kv-ram`) | **963 tokens/s** | 9.0 GiB |
| In system RAM, 1,024-block cache (the default) | 848 tokens/s (12% slower) | **2.9 GiB** |
| In system RAM, 4,096-block cache (`--kv-ram-cache 4096`) | 876 tokens/s (9% slower) | 5.4 GiB |

With the default cache, 75% of the blocks the model asked for were already in VRAM, from 59% to 84% by layer. In this
test the model rewrites its document in order, so it keeps reaching blocks it has not used lately, which is hard on a
cache.

## What it does

- **QuarkKV compressed KV cache.** Keys are stored at 3 bits a value and values at 2, about 4.5 KB a token against 6.4 KB
  for NVFP4: about 30% less memory for the same context. In our tests it found eight labels hidden across a prompt of
  500,000 tokens, and answered a set of 20 questions as v0.8.1 did.
- **QuarkKV in system RAM.** The compressed blocks are kept in pinned system RAM and read over PCIe, with a cache of
  each conversation's most used blocks in VRAM. On an RTX 5090 with eight 256K-token slots, the KV's VRAM ceiling went
  from 9.0 GiB to 2.9 GiB, with the same output. It cost 1% to 5% of speed in conversations of up to 180K tokens, and
  12% with eight of about 250K each (above). `--no-kv-ram` keeps the blocks in VRAM.
- **Batch decode on a compressed KV.** Up to eight requests decode together in shared batch windows. Each request gets
  the same tokens it would get alone.
- **Prompt reads that leave decoding running.** A new long prompt is read in chunks (2,048 tokens by default), and
  the requests already decoding run between the chunks, so they pause for one chunk at most instead of the whole
  prompt.
- **A conversation cache on three tiers.** A conversation stays in VRAM while it runs, moves to RAM when the GPU needs
  room, and goes to the SSD when the server stops. After a restart, the next turn of a 30K-token conversation is read
  back from the SSD in well under 100 ms instead of being read again.
- **Coming back to a conversation.** Switching back to an earlier conversation reuses its cache, even after other
  conversations ran in between.

## Speed

Measured on an RTX 5090 with QuarkKV in system RAM (v0.8.5's default), 40K tokens of context:

| | |
|---|---:|
| Prompt reading | about 21,000 tokens/s |
| Decode, one request | about 410 tokens/s |

With the blocks in VRAM (`--no-kv-ram`) decoding is 3% to 5% faster; with long conversations the difference is larger
([eight of about 250K tokens](#eight-long-conversations-at-once)).

## Requirements

- Windows 10 1903 or later, x64.
- An NVIDIA Blackwell GPU (compute capability 12.0) and a driver for CUDA 13.
- Python 3.12 to 3.14 (`uv sync` fetches one if the machine has none).
- Enough system RAM for the experts that do not fit in VRAM, and for QuarkKV's blocks: about 3.6 KB per token of
  `max-context`, for each slot, held from the start (8 slots of 262,144 tokens: about 7.6 GB). Without room for that and
  as much again free, the blocks stay in VRAM.
- The engine also keeps in RAM a second copy of some experts the GPU holds, to lend their VRAM to prompt reading and
  the KV: at most half of the experts' size (8 GiB for this model), on top of the experts that do not fit in VRAM.

## Quick start

1. Download `densillion-<version>-windows-x64.zip` from the [releases](https://github.com/weih97837-design/densillion/releases)
   and unpack it.
2. Make the server's Python environment in the unpacked folder with [uv](https://docs.astral.sh/uv/getting-started/installation/)
   (`.venv` with the packages `uv.lock` pins):

   ```powershell
   uv sync
   ```

3. Download the [Qwen4-35B-A3B model pack](https://huggingface.co/jesdga/Qwen4-35B-A3B-Basalt) with NVFP4 weights (the routed
   experts in NVFP4) into a `models` folder.
4. Write `densillion_config.json`, with `model` set to the pack file you downloaded:

   ```json
   {
     "version": 2,
     "models": [{
       "alias": "qwen4-35b-a3b",
       "model": "models/<the model pack file>",
       "gpu": "0",
       "kv": "quark",
       "max-context": 262144,
       "max-running": 8
     }],
     "engine": {
       "conversation-cache-mib": 2048,
       "conversation-cache-disk-mib": 20000,
       "conversation-cache-dir": "cache"
     },
     "server": { "port": 8080 }
   }
   ```

   Coming from v0.8.1: `"kv": "c2b"` (and `nvfp4` or any other format) is no longer accepted. Change it to `"quark"` or
   remove the line. Conversations that C2B saved to disk are read again once.

5. Start the server:

   ```powershell
   bin\densillion.exe serve --config densillion_config.json
   ```

The server listens on 127.0.0.1. Open `http://127.0.0.1:8080` for the web page (monitoring and a simple chat), or
point any OpenAI- or Anthropic-compatible client at it.

### Slots and context length

The KV cache grows with the total context over all slots (`max-running` × `max-context`), so pick the two to suit your
work, your card and your RAM: the compressed blocks take system RAM, and VRAM keeps a cache of them and the indexer's
keys. `max-context` goes up to 1,048,576, the model's native context.

### Settings worth knowing

| Setting | What it does |
|---|---|
| `kv` | The KV cache format. A release has one, `quark` (QuarkKV): write it or leave `kv` out. |
| `max-context` | The longest conversation a slot holds, in tokens. |
| `max-running` | How many requests decode at once (the slots). |
| `no-kv-ram` | `true` keeps QuarkKV's compressed blocks in VRAM, as before v0.8.5: faster by a few percent, much more VRAM. |
| `kv-ram-cache` | Blocks of 16 tokens a layer and conversation cached in VRAM (default 1024, about 60 MB a conversation). |
| `kv-ram-grow` | **Experimental.** `true` lets that cache grow with a conversation, by a quarter of its blocks. Not measured yet. |
| `conversation-cache-mib` | RAM for conversations that left the GPU. |
| `conversation-cache-disk-mib`, `conversation-cache-dir` | SSD space and folder for conversations kept across restarts. `0` turns the SSD tier off. |

## Manual

- [Running the server](manual/running.md)
- [Configuration](manual/configuration.md)
- [Qwen4-35B-A3B](manual/qwen4.md)
- [Muse Glimmer 1.5](manual/museglimmer.md)
- [The KV cache and the conversation cache](manual/cache.md)
- [Building from source](manual/building.md)

## Building from source

See [building](manual/building.md). The Windows x64 package builds Qwen4 (`qwen4exp`) and Glimmer (`museglimmer`)
with `DENSILLION_KV_TEST=OFF`. The code keeps the upstream Basalt namespaces and source layout.

## Credits

Densillion is a fork of an MIT-licensed project; the original copyright notice is kept in [LICENSE](LICENSE). It also
adapts code from [Strata](https://github.com/Niko1221/Strata) (MIT), [Infernix](https://github.com/Wallawalla47/Infernix)
(Apache-2.0), [ggml and llama.cpp](https://github.com/ggml-org/llama.cpp) (MIT) and
[NInfer](https://github.com/Neroued/ninfer) (Apache-2.0); their licences are in [THIRD_PARTY_LICENSES](THIRD_PARTY_LICENSES).
The model is [Qwen](https://huggingface.co/Qwen)'s Qwen4-35B-A3B, under the licence on its card.

## License

MIT, see [LICENSE](LICENSE).
