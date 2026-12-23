# Tedd.LLM

A pure-C# .NET native CPU and GPU Large Language Model (LLM) inference engine and standalone CLI/server for GGUF models.

## Overview

**Tedd.LLM** is a standalone native .NET inference library and drop-in command-line runner (`tedd-llm`) for loading and running quantized GGUF Large Language Models on both CPU (AVX2/FMA SIMD) and GPU (Vulkan 1.2 Compute via Silk.NET) — with zero `llama.cpp` / `LLamaSharp` native C++ binaries.

## Highlights

- **Pure C# + GLSL** — Memory-mapped GGUF v2/v3 reader, tokenizers, GBNF grammar sampler, quantized CPU SIMD kernels, and runtime-compiled SPIR-V Vulkan compute shaders owned directly in managed .NET.
- **CPU & GPU Execution** — Multi-threaded AVX2/FMA CPU backend (`Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q8_0`, `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`, `BF16`, `F16`, `F32`) and full-offload Vulkan 1.2 Compute backend (Buffer Device Address push constants, subgroup-cooperative quantized MatMul, cooperative matrix tensor cores, single-submit staging fusion, automatic CPU fallback).
- **Modern Model Architectures** — `llama` (Llama / SmolLM2), `qwen2`, `qwen3`, `qwen35` (Gated DeltaNet + Conv1D + QG attention + partial NeoX RoPE), `lfm2` (ShortConv hybrid), and `gemma4` (SWA, shared KV layers, proportional RoPE, Per-Layer Embeddings, final logit softcapping).
- **Drop-In CLI & HTTP Server (`tedd-llm`)** — Single self-contained executable supporting both **Ollama** (`serve`, `run`, `pull`, `create`, `list`, `show`, `ps`, `cp`, `rm`, `stop` + `/api/*`) and **llama.cpp** (`-m`, `-p`, `-cnv`, `-ngl`, `--grammar`, `-j`, `server`, `bench` + `/completion`, `/tokenize`, `/v1/*`).
- **Production Serving Features** — Prefix fork/rewind, FP16 KV checkpoint serialization, lockstep multi-sequence batched decode (`ForwardBatchSingleToken`), zero-allocation `TokenToSpan` UTF-8 decoding, and 3-tier AVX2 GBNF grammar-constrained sampling.

## Benchmarks (RTX 4090 & Ryzen 9 5950X)

Isolated-process benchmarks (`pp=128`, `tg=64`, `ctx=2048`, `16t` CPU / RTX 4090 GPU, `Q4_K_M` GGUFs vs identical merged Safetensors on Unsloth `2026.12.5`):

| Model (`Q4_K_M`) | `tedd-vulkan` (C#) | `llama-bench` (CUDA) | `Ollama` GPU | `LLamaSharp` Vulkan | `Unsloth` 4-bit / BF16 | `tedd-cpu` (C#, 16t) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **SmolLM2-360M** | **27,693 pp / 911.6 tg** | 17,114 / 810.1 | 7,905 / 586.8 | 13,087 / 373.1 | 984 / 19.1 · 1,214 / 12.9 | **1,127 pp / 113.4 tg** |
| **Qwen2.5-0.5B** | **27,442 pp / 898.2 tg** | 21,173 / 793.9 | 6,689 / 398.1 | 14,613 / 385.3 | 1,319 / 22.3 · 2,130 / 21.2 | **1,065 pp / 85.3 tg** |
| **Qwen3-0.6B** | **23,066 pp / 797.9 tg** | 22,003 / 730.4 | 5,763 / 463.4 | 11,391 / 377.2 | 774 / 17.3 · 1,060 / 14.7 | **1,122 pp / 73.9 tg** |
| **Qwen3.5-0.8B** | **17,824 pp / 728.1 tg** | 16,169 / 576.1 | 3,491 / 387.0 | 13,470 / 282.3 | 748 / 11.7 · 1,094 / 13.8 | **921 pp / 56.5 tg** |

CPU engines, 16 threads (`pp / tg`, median of 8 interleaved rounds):

| Model (`Q4_K_M`) | `tedd-cpu` (C#) | `llama-bench` CPU | `Ollama` CPU | `LLamaSharp` CPU |
| :--- | ---: | ---: | ---: | ---: |
| **SmolLM2-360M** | **1,127 / 113.4** | 614 / 95.2 | 551 / 97.1 | 601 / 92.8 |
| **Qwen2.5-0.5B** | **1,065 / 85.3** | 577 / 77.5 | 509 / 70.9 | 556 / 72.5 |
| **Qwen3-0.6B** | **1,122 / 73.9** | 905 / 68.6 | 877 / 63.9 | 777 / 59.2 |
| **Qwen3.5-0.8B** | **921 / 56.5** | 759 / 49.9 | 659 / 49.8 | 485 / 41.1 |

On Qwen3-0.6B, CPU decode of `tedd-cpu` and `llama-bench` is equal within noise: a separate 20-pair confirmation gave 1.01× (95% CI 0.93–1.10).

All throughput values are tokens/second (higher is better). See interactive charts, `Q8_0` parity results (64/64 exact greedy match vs Unsloth BF16 on SmolLM2-360M at 807.0 tok/s), and full CPU/GPU tables on the [GitHub Pages site](https://tedd.github.io/Tedd.LLM/#benchmarks).

## Command-Line Drop-In Replacement (`tedd-llm`)

Download precompiled self-contained binaries for Windows, Linux, and macOS from [GitHub Releases](https://github.com/tedd/Tedd.LLM/releases/latest) (also linked on the [documentation site](https://tedd.github.io/Tedd.LLM/#cli)):

- **Windows**: `tedd-llm-win-x64.zip`, `tedd-llm-win-arm64.zip`
- **Linux**: `tedd-llm-linux-x64.tar.gz`, `tedd-llm-linux-arm64.tar.gz`
- **macOS**: `tedd-llm-osx-arm64.tar.gz`, `tedd-llm-osx-x64.tar.gz`

### Ollama-Compatible Mode

```bash
# Start the unified HTTP API server (Ollama /api/*, OpenAI /v1/*, llama.cpp /completion)
tedd-llm serve

# Pull models from Ollama registry or Hugging Face, or run a local .gguf directly
tedd-llm pull qwen2.5:0.5b
tedd-llm pull hf.co/bartowski/Llama-3.2-1B-Instruct-GGUF:Q4_K_M
tedd-llm run qwen2.5:0.5b "Explain Vulkan Buffer Device Address."

# Create, inspect, list, and manage models (also discovers existing ~/.ollama/models)
tedd-llm create my-model -f Modelfile
tedd-llm list
tedd-llm show my-model --modelfile
tedd-llm ps
tedd-llm rm my-model
```

### llama.cpp-Compatible Mode

```bash
# Raw completion and interactive chat (llama-cli compatible flags)
tedd-llm -m model.gguf -p "The capital of Norway is" -n 64 --temp 0.2 -ngl 99
tedd-llm -m model.gguf -cnv -sys "Be concise." --top-p 0.9 --min-p 0.05

# Structured JSON / JSON Schema / GBNF grammar-constrained output
tedd-llm -m model.gguf -p "Return status JSON" --format json --temp 0
tedd-llm -m model.gguf -p "Return object" -j '{"type":"object","properties":{"ok":{"type":"boolean"}},"required":["ok"]}'

# llama-server compatible HTTP server (default port 8080) and benchmark runner
tedd-llm server -m model.gguf --host 0.0.0.0 --port 8080 -c 4096 -ngl all
tedd-llm bench -m model.gguf -p 512 -n 128 -r 3
```

On the CPU, text that repeats a part of the prompt or the reply (JSON, code edits, quotes) is decoded several tokens at a time (speculative decoding by n-gram lookup). The output is bit-identical to normal decoding for every sampler. Use `--no-lookup` with `run`, `serve`, `server` or the llama-cli flags to turn it off. It is not used with GPU layers or for models with recurrent layers (`qwen35`, `lfm2`).

The server runs up to 4 generations of one model at the same time on the CPU (1 with GPU layers). They share each pass over the weights, so the total speed is much higher than one after the other. Each generation can use the complete context, and each of the last conversations keeps its KV cache. Set the number with `-np <n>`, `OLLAMA_NUM_PARALLEL` or `LLAMA_ARG_N_PARALLEL`.

You can also rename or symlink `tedd-llm` to `ollama`, `llama-cli`, `llama-server`, or `llama-bench` to match their default entry points directly.

For CPU inference, the engine copies the projection weights into a layout that decodes faster. The copy needs private memory of about the size of the model file. `--no-repack` (or `LLAMA_ARG_REPACK=0`) turns it off, as in llama.cpp.

## Library Quick Start

```csharp
using Tedd.LLM.Grammar;
using Tedd.LLM.Model;
using Tedd.LLM.Vulkan;

using var weights = LlmWeights.Load("model.gguf");
using var gpu = VulkanComputeBackend.TryCreate(weights, requestedGpuLayers: -1, out _);
using var engine = new LlmEngine(weights, maxContextTokens: 4096, decodeThreads: 8, batchThreads: 8, gpuBackend: gpu);
using var seq = engine.CreateSequence();

var tokens = weights.Tokenizer.Tokenize("Hello, world!", addBos: true, parseSpecial: true);
var logits = new float[weights.Params.VocabSize];
engine.ForwardTokens(seq, tokens, logits, computeLogits: true);
```

## Build, Test & Publish

```powershell
dotnet test src\Tedd.LLM.sln -c Release
dotnet pack src\Tedd.LLM\Tedd.LLM.csproj -c Release

# Publish standalone single-file CLI binary
dotnet publish src\Tedd.LLM.Cli\Tedd.LLM.Cli.csproj -c Release -r win-x64 --self-contained true -p:PublishSingleFile=true -p:IncludeNativeLibrariesForSelfExtract=true
```

## License

Licensed under the [Apache License 2.0](https://github.com/tedd/Tedd.LLM/blob/main/LICENSE).
