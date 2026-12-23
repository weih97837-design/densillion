# Densillion v0.10.3

This release fixes two long-context slowdowns in native QuarkKV for Muse Glimmer 1.5.

- Prefill can stage compressed keys and values through 262,144 tokens in one shared workspace. Prompts no longer
  switch to per-tile unpacking as soon as they pass 131,072 tokens.
- DFlash2 tree verification unpacks the common global-attention prefix once for a group of query rows. Each branch
  reads its own ancestor cells. The 12-slot mixed-load profile shipped in v0.10.2 is included.

## Local verification

Tests used an RTX 5070 Ti at 255 W, a 32-layer Glimmer fixture with DFlash2, and VRAM-backed QuarkKV.
The decode runs generated 128 tokens at each context length.

| Workload | v0.10.2 | v0.10.3 |
| --- | ---: | ---: |
| 139,264-token input, engine prefill | 94.29 s | **28.43 s** |
| Decode with 32,768 input tokens | 27.5 tok/s | **46.2 tok/s** |
| Decode with 61,440 input tokens | 18.0 tok/s | **33.4 tok/s** |

The QuarkKV decode runs produced identical token IDs before and after the change. On the same inputs, FP16 gave
51.4 and 42.9 tok/s with a 65,536-token limit to fit the development card. The longer staging workspace adds
128 MiB per loaded Glimmer 1.5 30B model at a 256K context limit. The release includes a Windows x64 ZIP and the
source tag for self-builds. Linux performance on RTX PRO 6000 remains to be measured.
