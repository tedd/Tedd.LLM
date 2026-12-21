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

You can also rename or symlink `tedd-llm` to `ollama`, `llama-cli`, `llama-server`, or `llama-bench` to match their default entry points directly.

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
