# Configuration file

Densillion reads one JSON file. Start the server with:

```powershell
bin\densillion.exe serve --config densillion_config.json
```

The server listens on `127.0.0.1`. The web page is at `http://127.0.0.1:<port>/`.

## Layout

The file is one JSON object with three parts:

- `version`: set it to `2`.
- `models`: a list of model entries. Each entry has a `model` path and optional settings.
- `engine`: settings that apply to every model that takes them.
- `server`: settings shared by the whole server.

Model paths are relative to the file. Keys are flag names without dashes. Switches are `true`. A repeatable option takes a list.

Precedence: command line, then config file, then defaults. A wrong block or an unknown name stops the start.

## Server settings

| Setting | Type, values | Default | What it does |
|---|---|---|---|
| `host` | address | `127.0.0.1` | Listen address. `0.0.0.0` serves the network; never without `api-key`. |
| `port` | integer | `8080` | TCP port. |
| `open` | switch | off | Open the web page when ready. |
| `debug` | switch | off | One log line per request, and the raw model text. |
| `request-lines` | switch | off | Echo the per-request summary on stdout. |
| `max-payload-mib` | MiB | `256` | Largest request body the server reads; a bigger one gets a 413. |
| `session-headers` | comma-separated header names | none | HTTP headers read first for a request's session id. |

## Model entry settings

| Setting | Type, values | Default | What it does |
|---|---|---|---|
| `model` | path | required | The `.basalt` file: weights, tokenizer, chat template, drafter, vision projector and default sampling. |
| `alias` | string | name in the file | The model name the API reports. |
| `gpu` | `"0"` | GPU 0 alone | The card, numbered as `nvidia-smi`. |
| `max-running` | 1..64 | 1 | The most requests that run at once. More slots reserve more memory. |
| `vision` | `off`, `dynamic`, `cpu`, GPU number | `off` | Image input. Needs a model with a vision projector. |
| `idle-unload` | seconds | off | Unload after this long idle. Frees VRAM for other programs. |
| `min-free-vram-mib` | integer | off | Load an unloaded model only when this much VRAM is free; else 503. |
| `fit-max-tokens` | switch | off | Clamp `max_tokens` to the remaining context instead of a 400. |
| `grammar` | switch (`--no-grammar`) | on | Hold tool calls and JSON formats to their schema inside the engine. |

## Engine context and KV

| Setting | Type, values | Default | What it does |
|---|---|---|---|
| `max-context` | tokens | 8192 | Longest context. Every slot reaches it. The KV cache grows with it. |
| `kv` | `quark` | `quark` | KV storage: QuarkKV. |
| `no-kv-ram` | switch | off | Keep QuarkKV's compressed blocks in VRAM instead of system RAM. |
| `kv-ram-cache` | blocks | 1024 | Blocks of 16 tokens a layer and conversation cached in VRAM when the blocks are in RAM. |
| `kv-ram-grow` | switch | off | **Experimental.** The cache grows by a quarter of a conversation's blocks. |

A release has one format, QuarkKV (`quark`): trellis-coded, 3 bits a value for the keys and 2 for the values, about
4.2 KB per token, in system RAM by default ([the KV cache](cache.md#quarkkv-in-system-ram)). KV is backed on demand as
conversations grow. `c2b` and the other formats of earlier versions are not
accepted.

QuarkKV does not work with `kv-resident` (KV streaming) or with a layer split.

## Several requests at once

| Setting | Type, values | Default | What it does |
|---|---|---|---|
| `prefill-between` | tokens, a multiple of 256 | 2048 (`0` = off) | While other slots decode, a new prompt is read in chunks of N tokens with their decode windows between, so no decoder waits longer than one chunk. |
| `prefill-between-share` | 0.05 to 4 | 0.5 | How long the decode windows between two chunks run, as a share of a chunk's time. |

Slots decode together in shared batch windows; each row gives the same tokens it would alone.

## Memory and experts

| Setting | Type, values | Default | What it does |
|---|---|---|---|
| `vram-reserve-mib` | MiB, at least 256 | 700 | VRAM kept free on the main card for graphs, scratch and the head. |
| `expert-cache` | `auto` or a count | `auto` | Expert blobs kept in VRAM. `auto` takes what fits after weights, session and reserve. |
| `ram-reserve-mib` | MiB | 2048 | RAM left free for the rest of the system. |
| `ple-io` | `direct`, `ram` | `direct` | `direct`: rows are read from the SSD in 4 KiB reads. `ram`: the whole table is locked in RAM at start. |
| `ple-row-cache` | rows | 1048576 (`0` = off) | Bounded cache of fetched n-gram rows, 90 bytes each. |
| `ple-inflight` | integer, at least 1 | 256 | Outstanding SSD reads of the n-gram table with `ple-io direct`. |

## Conversation cache

| Setting | Type, values | Default | What it does |
|---|---|---|---|
| `conversation-cache-mib` | MiB | 0 (off) | RAM budget for parked conversations. |
| `conversation-cache-slots` | integer | 4 | Most parked conversations. |
| `conversation-cache-min-free-mib` | MiB | 2560 | Physical RAM kept free when parking. |
| `conversation-cache-min-tokens` | tokens | 0 | Park only conversations of at least this many tokens. |
| `conversation-cache-eviction` | `lru` or `value` | `lru` | Which parked conversation leaves the RAM cache first under pressure. |
| `conversation-cache-thin-checkpoints` | `true`, `false` | `false` | A parked conversation with less K/V than checkpoint state keeps only the system prompt's and the deepest checkpoint. |
| `conversation-cache-disk-mib` | MiB | 0 (off) | Disk budget for parked conversations. |
| `conversation-cache-dir` | directory | model cache folder | Another folder for the disk tier. |

## Drafting

| Setting | Type, values | Default | What it does |
|---|---|---|---|
| `drafter` | `dflash2`, `mtp` | `dflash2` on one card | Which drafter drafts. `dflash2` does not run with a layer split. |
| `spec` | integer | 8 | Verify windows of at most N tokens. `0` or `1` turns it off. |

## A tested configuration

This configuration was tested on an RTX 5090:

```json
{
  "version": 2,
  "models": [
    {
      "alias": "qwen4-35b-a3b",
      "model": "models/<pack file>.basalt",
      "gpu": "0",
      "kv": "quark",
      "max-context": 262144,
      "max-running": 8,
      "vision": "off",
      "drafter": "dflash2"
    }
  ],
  "engine": {
    "conversation-cache-mib": 2048,
    "conversation-cache-slots": 16,
    "conversation-cache-min-free-mib": 12288,
    "conversation-cache-min-tokens": 1024,
    "conversation-cache-disk-mib": 20000,
    "conversation-cache-dir": "cache",
    "ple-io": "ram"
  },
  "server": {
    "host": "127.0.0.1",
    "port": 8080
  }
}
```

With this configuration on an RTX 5090: a 40K-token prompt reads at about 20,000 tok/s, and a single request decodes at about 450 tok/s.