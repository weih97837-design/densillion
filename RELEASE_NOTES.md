# Densillion v0.10.2

Densillion v0.10.2 is available for Windows x64 and NVIDIA Blackwell (sm_120). The archive includes
`densillion_glimmer_mixed.json` for Muse Glimmer 1.5 with DFlash2 and native QuarkKV in pinned RAM.
Save the model pack under `models`, then run the following from the extracted directory.

```powershell
.\bin\densillion.exe serve --config .\densillion_glimmer_mixed.json
```

- Glimmer CUDA streams prioritize decode and DFlash2 while a prompt is read alongside active requests.
- The mixed-load profile configures 12 slots at 262,144 tokens per slot, 1,024 hot QuarkKV blocks, and adaptive
  decode pacing. Prefill uses a budget of 512 tokens until position 32,768, then 256.
- Native QuarkKV decode shares packed K3V2 code extraction across adjacent values. DFlash2 can use linear
  verification for a single long decode using the bundled profile.

Two RTX 5070 Ti runs at 255 W used a 32-layer Glimmer fixture, original DFlash2 weights, and five decode streams
with about 9K cached tokens each. While a cold 65,682-token prompt was read, the slowest stream averaged
73.2–73.7 tok/s and the lowest measured two-second rate was 63.0 tok/s in both runs. Engine prefill took
55.7–57.2 seconds. Full-model throughput and 12 simultaneously near-full slots still require RTX 5090 validation.
