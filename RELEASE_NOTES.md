# v0.10.5

- Muse Glimmer stages VRAM-backed QuarkKV for short text chunks from a 4,096-token prefix onward.
- New QuarkKV checkpoints save the FP16 tail so they can resume after the live FP16 ring has overwritten it. Previously saved checkpoints can require a fresh prefill after upgrading.

## Local verification

The tests used an RTX 5070 Ti at 255 W, a 32-layer Glimmer fixture with DFlash2, and native VRAM-backed QuarkKV. The server was configured for 12 slots of up to 262,144 tokens each.

| Workload | v0.10.4 | v0.10.5 candidate |
| --- | ---: | ---: |
| Net prefill for 105 new tokens after a 42,663-token cached prefix | 675–682 ms | **35 ms** |
| Net prefill after a rewind to a checkpoint near 7,504 tokens | 798–808 ms, 7,513 tokens read | **16–17 ms, 10 tokens read** |

The short continuation outputs matched. The rewind output matched the v0.10.4 result when the old version could still reuse the checkpoint. All five targeted local regressions passed.

The release includes a Windows x64 ZIP and a Git source tag for self-builds.
