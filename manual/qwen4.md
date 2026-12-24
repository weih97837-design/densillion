# Qwen4-35B-A3B

Qwen4-35B-A3B with QuarkKV needs one NVIDIA Blackwell GPU. This page covers the model pack, the context, the drafters, images and video, and the settings that matter for this model.

## The pack

The pack is a single `.basalt` file. Get it from the [Qwen4-35B-A3B model pack](https://huggingface.co/jesdga/Qwen4-35B-A3B-Basalt) and put it in the `models` folder. It is built from the official BF16 checkpoint together with RadixArk's DFlash 2 drafter.

What the file holds:

- Routed experts in NVFP4. Their scales are weighted and rounded with error feedback against the inputs each expert actually sees.
- Dense projections as int8 rows, one FP32 scale each.
- The output head of the decode windows as an int8 copy of the same kind.
- Hyper-connections as FP8 rows (E4M3), one BF16 scale each.
- The n-gram table (PLE) as IQ4_NL. This is most of the file. It is read from the SSD, or from RAM when `ple-io` is `ram`.
- The vision tower, the MTP drafter with its draft vocabulary, and the DFlash 2 drafter.

When the pack is built, `--ple-q nvfp4` writes the n-gram table as NVFP4 instead: ggml blocks of 64, 72 bytes a row against Q8_0's 136. That is about half the table's size on the SSD and in RAM. `--ple-q iq4_nl` is the same size.

## Architecture

40 layers: 30 gated delta-net layers and 10 QSA sparse attention layers with an indexer. Hidden size 2,048. 16 attention heads over 2 KV heads of 256. 4 hyper-connection streams of rank 256. A per-layer n-gram embedding (PLE) on the second layer. 256 routed experts per layer, top-8, plus one shared expert. Partial rotary on a quarter of each head, with interleaved M-RoPE. Native context 1,048,576 tokens.

## Context and KV cache

`max-context` defaults to 8,192 and goes up to 1,048,576. The tested config below uses 262,144.

The KV cache grows with the total context over all slots (`max-running` × `max-context`), so pick the two to suit your work and your card.

The K/V cache is QuarkKV (`"kv": "quark"`, or leave `kv` out), about 4.5 KB a token. It is the only Qwen4 format in a release build. KV is backed on demand as conversations grow, so you do not pay for all of it up front.

QuarkKV's RAM block cache is distinct from legacy `--kv-resident` streaming. A positive `--kv-resident` is refused
with QuarkKV. Use `--no-kv-ram` to keep compressed blocks in VRAM.

## Drafting

Drafting is on by default. `spec` defaults to 8, and `spec` 0 turns it off. Greedy output is bitwise the same with drafting on or off.

Two drafters ship in the pack:

- `dflash2`, the default on one GPU. It reads five target layers, each as the next layer's block input, and drafts a causal block of 7 tokens in one pass. Its selector picks the path through the target head's top 16 candidates. It keeps nearly every draft on structured output, over 7 tokens a window, and is a little slower on prose.
- `mtp`, the multi-token-prediction drafter.

The drafter is given a draft vocabulary (`data/draft-vocab/qwen4-mtp.txt`, the `mtp/draft_vocab` section). Its draft steps score those tokens' head rows, plus the conversation's own tokens that the list lacks, instead of the whole 248,320-row head. A pack converted without that vocabulary drafts over the whole head and is slower. So is a pack whose head is int8 rows (`head_i8`, the published pack), because that head has no second copy.

## Several requests at once

`max-running` sets the slots. The slots decode together in shared batch
windows instead of taking turns, and every row gives the same tokens it would alone. When a new request arrives while
others decode, its prompt is read in chunks of 8,192 tokens with the other slots' decode
windows run between the chunks, so a decoding request waits at most one chunk instead of the whole prompt.

## Images and video

Vision is off by default. Set the model's `vision` to `dynamic` to turn it on. The encoder borrows expert-cache slots for the size of the image it reads, so it holds no VRAM between images.

- An image takes up to 16,384 merged tokens, and at least 64. The processor's `longest_edge` is 16,777,216 pixels.
- A video takes up to 12,288 merged tokens over all of its frames by default, sampled at 2 frames a second. `video-max-tokens` sets another budget, up to 262,144.
- Qwen's long-video setting (`longest_edge` 469,762,048, about 224k video tokens) is `video-max-tokens` 229376, with a context large enough to hold it.

## Settings that matter

| Setting | Default | What it does here |
| --- | --- | --- |
| `kv` | `quark` | QuarkKV, as above. |
| `max-context` | 8,192 | Up to 1,048,576. |
| `max-running` | 1 | The most requests that run at once, 1 to 64. Every slot's cells and state come from the KV pool. Requests beyond the slots queue and are admitted as the pool has room. |
| `drafter` | `dflash2` | `dflash2` or `mtp`. |
| `spec` | 8 | Draft length. `0` turns drafting off. |
| `vision` | `off` | `dynamic` for images and video. |
| `video-max-tokens` | 12,288 | Up to 262,144. |
| `ple-io` | `direct` | `direct` reads the n-gram table's rows from the SSD and takes no RAM of its own. `ram` locks the table in RAM at start and reads its rows faster. A rotational disk needs `ram`. |

## Memory on one GPU

- On a 32 GB card every expert is resident.
- On a 16 GB card the experts that do not fit stay in RAM in the shared expert tier, with adaptive swaps placing the ones a conversation uses. Drafting, images, video, tools and parallel slots all run there.
- The n-gram table goes to RAM at start when the machine's RAM is at least twice the model file, so no window waits on SSD reads. Otherwise, or with `ple-io` set to `direct`, its rows are read from the SSD as they are needed.
- Keep enough RAM for the experts that do not fit in VRAM.

Decode windows run the routed experts with 16-bit activations. Prompt reads of 1,024 tokens or more run them as FP4 products.

## Measured speed

On an RTX 5090:

- A 40K-token prompt reads at about 20,000 tok/s.
- A single request decodes at about 450 tok/s.

## Chat

The pack names its chat protocol (`tokenizer.chat_protocol = qwen4`). The server renders conversations with Qwen's own encoder rather than a compatibility Jinja template. Tool schemas, tool results in their own role, and the reasoning effort (`xhigh`, `high`, `low`, `off`) go in the system turn.

The prompt is tokenized segment by segment. Message text is data, so a control tag written inside it stays text, and no token spans two segments. Replies are read by token id: only `</think>`, `<tool_call>` and `</tool_call>` end the thinking or open and close a call. Generation stops on both `<|im_end|>` and `<|endoftext|>`.

Sampling defaults come from the checkpoint's `generation_config.json`: temperature 1.0, top-p 0.95, top-k 20. Request fields win.

## Example configuration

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

Start the server with:

```powershell
bin\densillion.exe serve --config densillion_config.json
```

It listens on 127.0.0.1. See [configuration](configuration.md) for the full list of keys.

## Watching it run

Open `http://127.0.0.1:8080/`. The page has the sections Overview, Slots, Hardware, Requests, Logs and Chat. Hardware shows the GPU, CPU, RAM, disk reads, and the SSD conversation cache: bytes used against the disk budget, the file count, and the free room on the volume. `/api-monitor` opens it at Requests.

## A note on the CUDA log

Batched serving loads every CUDA kernel at start (`CUDA_MODULE_LOADING=EAGER`) unless you set `CUDA_MODULE_LOADING` yourself. This costs about 300 MiB of VRAM. The CUDA log then lists many "cannot be found in library" lines for cuBLAS kernels that have no sm_120 build. They are harmless.