# muse — Muse Glimmer 1.5 30B inference engine

Targeted at `sm_120` (**RTX 5080 16 GB**/**RTX 5070 Ti 16GB**/**RTX 5060 Ti 16GB**,
CUDA **13.5**) with an **AVX2** host.

Download the model on [HuggingFace](https://huggingface.co/stort0/Muse-Glimmer-1.5-30B-Muse).

## Build

```bash
git submodule update --init --recursive
cmake -S . -B build
cmake --build build -j
```

### git submodules

 * [**third_party/basalt**](./third_party/basalt) ([github](https://github.com/jesdga95/basalt))
 * [**third_party/glaze**](./third_party/glaze) ([github](https://github.com/stephenberry/glaze))
 * [**third_party/asio**](./third_party/asio) ([github](https://github.com/chriskohlhoff/asio))
 * [**third_party/llama.cpp**](./third_party/llama.cpp) ([github](https://github.com/ggml-org/llama.cpp)) —
   used only by `tools/build_model.py` to build `libggml-base.so` for MLP quantization;
   it is not configured or linked by CMake.

## Run

### chat/server

```bash
# interactive chat
./build/muse model.muse

# one-shot raw completion
./build/muse model.muse --ctx 8192 --spec 15 \
  --prompt "The capital of France is" --max-tokens 64

# OpenAI-compatible server (default 127.0.0.1:8080, served model id muse-glimmer-1.5-30b)
./build/muse model.muse --serve --host 127.0.0.1 --port 8080

# plain vs speculative (outputs must be identical in greedy mode)
./build/muse model.muse --ctx 8192 --spec 0  --prompt "..." --print-ids --no-stop-eos
./build/muse model.muse --ctx 8192 --spec 7  --prompt "..." --print-ids --no-stop-eos
./build/muse model.muse --ctx 8192 --spec 15 --prompt "..." --print-ids --no-stop-eos

# validation log-likelihood
./build/muse model.muse --spec 0 --score-file /tmp/opencode/val_all.txt

# image prompt
./build/muse model.muse --ctx 8192 --spec 15 \
  --prompt '<|start|>user<|message|><|patch|>What shapes and colors are in this image?<|eot|><|start|>assistant' \
  --image /path/to/image.png --max-tokens 64
```

### bench

```bash
./build/muse-bench model.muse --ctx 16384 --pp 8192 --tg 1024 --spec 15 \
  --prompt-chunk 896 --runs 5 --warmup 1 --label my-change --csv perf.csv
# optional:
#   --inputs prose,code,structured
#   --profile (cudaProfilerStart/Stop for nsys/ncu)
```

## Prepare / quantize / pack from scratch

Upstream sources:
* BF16 model (target MLP weights, tokenizer/config):
  [meta-models/Muse-Glimmer-1.5-30B](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B)
* NVFP4 model (attention, embeddings, head, norms and compressed vision encoder):
  [meta-models/Muse-Glimmer-1.5-30B-NVFP4](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4)
* NVFP4 DFlash 2 assistant (drafter only):
  [meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant)
* MLP activation-importance matrix:
  [unsloth/Muse-Glimmer-1.5-30B-GGUF](https://huggingface.co/unsloth/Muse-Glimmer-1.5-30B-GGUF)
  (`imatrix_unsloth.gguf_file` only)

```bash
# Full build: quantize the target MLP from BF16 + imatrix and pack model.muse.
python3 tools/build_model.py \
  --bf16 /path/to/Muse-Glimmer-1.5-30B-snapshot \
  --nvfp4 /path/to/Muse-Glimmer-1.5-30B-NVFP4-snapshot \
  --assistant /path/to/Muse-Glimmer-1.5-30B-NVFP4-assistant-snapshot \
  --imatrix /path/to/imatrix_unsloth.gguf_file \
  --mlp-sidecar /path/to/mlp_bf16.bin \
  --mlp-index /path/to/mlp_bf16.json \
  --out /path/to/model.muse

# Reuse existing quantized MLP sidecar/index
python3 tools/build_model.py \
  --bf16 /path/to/Muse-Glimmer-1.5-30B-snapshot \
  --nvfp4 /path/to/Muse-Glimmer-1.5-30B-NVFP4-snapshot \
  --assistant /path/to/Muse-Glimmer-1.5-30B-NVFP4-assistant-snapshot \
  --reuse-mlp \
  --mlp-sidecar /path/to/mlp_bf16.bin \
  --mlp-index /path/to/mlp_bf16.json \
  --out /path/to/model.muse
```

The mixed MLP type map is planned from the bundled `tools/quant_rank.json` unless you
pass `--type-map` to reuse or write one.

Without `--nvfp4`, the BF16 model is used for everything, but the resulting model.muse
**will be slower and slightly less accurate**.

## Measured on RTX 5080 16 GB

> BASE AVAILABLE VRAM: `16217MiB`

| configuration | weights | KV | draft rings | scratch |  free VRAM |
|---    |---:|---:|---:|---:|---:|
| ctx 8192, spec 0 | 11794.5 MiB | 142.6 MiB | 0 | 386.7 MiB | 3198.9 MiB |
| ctx 8192, spec 15 | 13577.4 MiB | 142.6 MiB | 41.2 MiB | 450.0 MiB | 1308.9 MiB |
| ctx 131072, spec 15 | 13577.4 MiB | 581.3 MiB | 41.2 MiB | 450.0 MiB | 870.9 MiB |
| ctx 262144, spec 0 | 11794.5 MiB | 1049.3 MiB | 0 | 386.7 MiB | 2292.9 MiB |
| ctx 262144, spec 15 | 13577.4 MiB | 1049.3 MiB | 41.2 MiB | 450.0 MiB | 402.9 MiB |

“Free VRAM” is measured **after** the startup warmup (all runtime caches/modules loaded).

Deterministic `muse-bench` results *(ctx 16384, pp 8192, tg 1024, spec 15, prompt chunk 896,
temp 0, median of 5 runs)*:

| input | pp tok/s | tg tok/s |
|---|---:|---:|
| prose   | 3893.38 | 115.90 |
| code  | 3887.10 | 229.81 |
| structured  | 3880.92 | 382.41 |
| **geomean all** | **3887.13** | **216.77** |
