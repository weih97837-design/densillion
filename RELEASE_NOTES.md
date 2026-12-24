# Densillion v0.10.4

Muse Glimmer 1.5 now stages VRAM-backed QuarkKV for short prompt chunks after at least 131,072 cached tokens.
These chunks use the same temporary workspace as long prefill when enough VRAM is available.
The fix applies automatically and keeps the existing 262,144-token context limit.

## Local verification

Tests used an RTX 5070 Ti at 255 W, a 32-layer Glimmer fixture with DFlash2, and VRAM-backed native QuarkKV.
The server was configured for 12 slots of up to 262,144 tokens each.

| Engine prompt read | v0.10.3 | v0.10.4 candidate |
| --- | ---: | ---: |
| 45 new tokens after 204,483 cached tokens | 3,110 ms | **89 ms** |
| 46 new tokens after 204,482 cached tokens | 3,113 ms | **95 ms** |
| Standalone 65,682-token cold prompt | 9.73 s | 9.74 s |

The release includes a Windows x64 ZIP and a Git source tag for self-builds.
