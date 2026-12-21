# Tedd.LLM

A pure-C# .NET native CPU and GPU Large Language Model (LLM) inference engine for GGUF models.

## Overview

**Tedd.LLM** is a standalone native .NET inference library for loading and running quantized GGUF Large Language Models directly inside .NET applications on both CPU (AVX2/FMA SIMD) and GPU (Vulkan 1.2 Compute via Silk.NET) — with zero `llama.cpp` / `LLamaSharp` native C++ binaries.

## Highlights

- **Pure C# + GLSL** — Memory-mapped GGUF v2/v3 reader, tokenizers, GBNF grammar sampler, quantized CPU SIMD kernels, and 21 runtime-compiled SPIR-V 1.5 Vulkan compute shaders owned directly in managed .NET.
- **CPU & GPU Execution** — Multi-threaded AVX2/FMA CPU backend (`Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q8_0`, `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`, `BF16`, `F16`, `F32`) and full-offload Vulkan 1.2 Compute backend (Buffer Device Address push constants, subgroup-cooperative quantized MatMul, single-submit staging fusion, automatic CPU fallback).
- **Modern Model Architectures** — `llama` (Llama / SmolLM2), `qwen2`, `qwen3`, `qwen35` (Gated DeltaNet + Conv1D + QG attention + partial NeoX RoPE), `lfm2` (ShortConv hybrid), and `gemma4` (SWA, shared KV layers, proportional RoPE, Per-Layer Embeddings, final logit softcapping).
- **Production Serving Features** — Prefix fork/rewind, FP16 KV checkpoint serialization, lockstep multi-sequence batched decode (`ForwardBatchSingleToken`), zero-allocation `TokenToSpan` UTF-8 decoding, and 3-tier AVX2 GBNF grammar-constrained greedy sampling.

## Quick Start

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

## Build & Test

```powershell
dotnet test src\Tedd.LLM.sln -c Release
dotnet pack src\Tedd.LLM\Tedd.LLM.csproj -c Release
```

## License

Licensed under the [Apache License 2.0](https://github.com/tedd/Tedd.LLM/blob/main/LICENSE).
