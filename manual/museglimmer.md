# Muse Glimmer 1.5

Download the [Muse Glimmer 1.5 NVFP4 pack](https://huggingface.co/jesdga/Muse-Glimmer-1.5-Basalt) and place it in the
`models` folder. This dense 30B model keeps its weights on the GPU. Use one NVIDIA Blackwell GPU for QuarkKV.
The pack provides text, image and video input and can include the DFlash 2 drafter.

```powershell
.\bin\densillion.exe serve .\models\Muse-Glimmer-1.5-30B-NVFP4.basalt --kv quark --max-context 8192 --max-running 1
```

Open http://127.0.0.1:8080/ or send an OpenAI- or Anthropic-compatible request. For several simultaneous requests,
raise `--max-running` as VRAM allows. `--max-context` defaults to 8192 and must fit the pack and the GPU's memory.

FP16 is the default KV format. Choose FP8, INT8, NVFP4 or QuarkKV with `--kv fp8`, `--kv int8`, `--kv nvfp4` or
`--kv quark`. QuarkKV seals older global-attention keys and values into K3V2 blocks. The first 128 tokens, recent
tokens and sliding-window layers stay in FP16.

Add `--kv-ram --kv-ram-cache 256` to keep sealed blocks in pinned RAM and cache the most recent 256 sealed blocks
per layer on the GPU. RAM storage still requires room for the weights and the FP16 KV on the card. If the pinned
allocation fails, lower the context or use `--no-kv-ram`.

See the [configuration example](configuration.md#engine-context-and-kv) for JSON settings and
[the conversation cache](cache.md#the-conversation-cache) for parking and restart behavior.
