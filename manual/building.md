# Building Densillion from source

This Windows x64 build includes Qwen4-35B-A3B and Muse Glimmer 1.5.

## What you need

- Windows 10 1903 or newer, x64.
- An NVIDIA Blackwell GPU with compute capability 12.0, for example an RTX 5090.
- A CUDA 13 driver.
- Visual Studio 2022 with MSVC 19.44.
- CMake 3.24 or newer.
- Ninja.
- Python 3.12 or newer.
- Enough RAM for the experts that do not fit in VRAM.

The GPU tests and the quality suite need a card. The CPU tests do not.

## Open the right shell

Use a Developer command prompt for x64, or run `vcvarsall.bat x64` first. The commands below are the same in PowerShell once the environment is set.

## Configure

```powershell
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON -DDENSILLION_KV_TEST=OFF "-DBASALT_MODELS=qwen4exp;museglimmer"
```

- `-G Ninja` picks the Ninja generator.
- `-DCMAKE_BUILD_TYPE=Release` is the normal release build.
- `-DBUILD_TESTING=ON` builds the test targets. Leave it out for a plain build.
- `-DBASALT_MODELS` selects the models. Use `qwen4exp` for Qwen4 and `museglimmer` for Glimmer.
- `-DENSILLION_KV_TEST=OFF` enables the release flag set. Native QuarkKV is available in that build.

`-DBASALT_MODELS` is required. A configure that leaves it out stops and says so. An unknown id, an empty value or no value also stops the configure and names the valid ids.

A model that is left out is not compiled at all. Its C++ and CUDA sources, its kernels and its tests are skipped, and that is most of the build time.

The value is kept in the build folder's cache. To change it, pass the option again.

## Build

```powershell
cmake --build build
```

With Ninja, `cmake --build build` runs one compile per CPU thread, and a compile starts as soon as a thread is free. The libraries compile side by side. Pass `-j <n>` to set another number.

The generator is fixed when a build folder is first configured. To change it, configure into a new folder or delete the old one.

The build fetches nothing. The vendored ggml and llama.cpp parts that Densillion uses, which are the quantization formats, the CPU dot products and MMQ, sit in `src/` and `include/` under the MIT licence in `THIRD_PARTY_LICENSES`.

`-DWERROR=ON` turns project warnings into errors.

## Where the files land

The executables land in `bin/` whatever the generator is. A Visual Studio generator would otherwise put them in `bin/Release`, away from `data/`.

## Tests

Build with `-DBUILD_TESTING=ON`, then run:

```powershell
ctest --test-dir build -L cpu -j 8 --output-on-failure
```

- The kernel parity tests need the GPU. `expert_parity` and `pool_test` use a synthetic fixture. Pass `--file experts.bin` to check real blobs.
- The server tests need `pip install -r requirements-test.txt` first, then `python -m unittest discover -s serve/tests -t .`.
- Tokenizer parity is registered with `-DBASALT_TOKENIZER_DIR=<a pack's tokenizer/ directory>`.

If tests fail to create fixtures, point `TEMP` and `TMP` into the build tree.

CUDA 13.2 and newer headers need `/Zc:preprocessor`. The CMakeLists passes it to nvcc's host compiler.

A tail over-read is a read past the last byte a tensor owns. The driver hands out device memory in slabs, so a plain `compute-sanitizer --tool memcheck` misses one that lands in a neighbouring allocation's bytes. Run the parity test with `--tool memcheck --padding 65536`, which puts a guard band after every allocation. Run the two controls that plant an over-read first; they must fault, or a green run proves nothing. The sanitizer returns the target's own exit status, so read the error count it prints as well. A target that trips an over-read and still exits 0 is not a pass.

`densillion-bench.exe` reads its prompts from `data/bench`. Run it from the repository root, or pass `--fixtures DIR`.

## What is in the repository

- `src/` and `include/`: the engine, and the tools `densillion-bench.exe`, `densillion-probe.exe` and `densillion-vision.exe`.
- `serve/`: the Python server with the OpenAI and Anthropic API and the stats page.
- `tools/`: the converter (`tools/convert/convert.py`), the `.basalt` reader (`model_file.py`), the quality suite (`quality_suite/`), the wikitext KLD gate (`ppl_gate.py`), the greedy-identity check and the tokenizer.
- `tests/`: parity and unit tests.
- `data/`: expert profiles (`data/profiles`) and benchmark fixtures (`data/bench`).

## Run it

Point the config at a Qwen4-35B-A3B pack. The pack file ends in `.basalt`. Then start the server:

```powershell
bin\densillion.exe serve --config densillion_config.json
```

The server listens on 127.0.0.1. See [configuration.md](configuration.md) for the config file, [running.md](running.md) for starting and stopping the server, [qwen4.md](qwen4.md) for the model, and [cache.md](cache.md) for the conversation cache.

Batched serving loads every CUDA kernel at start (`CUDA_MODULE_LOADING=EAGER`) unless you set `CUDA_MODULE_LOADING`. That costs about 300 MiB of VRAM. The CUDA log then lists many "cannot be found in library" lines for cuBLAS kernels that have no sm_120 build. They are harmless.