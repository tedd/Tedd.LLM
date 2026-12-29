# Tedd.LLM

A pure-C# .NET native CPU and GPU Large Language Model (LLM) inference engine and standalone CLI/server for GGUF models.

## Overview

**Tedd.LLM** is a standalone native .NET inference library and drop-in command-line runner (`tedd-llm`) for loading and running quantized GGUF Large Language Models on both CPU (AVX2/FMA SIMD) and GPU (Vulkan 1.2 Compute via Silk.NET) — with zero `llama.cpp` / `LLamaSharp` native C++ binaries.

## Highlights

- **Pure C# + GLSL** — Memory-mapped GGUF v2/v3 reader, tokenizers, GBNF grammar sampler, quantized CPU SIMD kernels, and runtime-compiled SPIR-V Vulkan compute shaders owned directly in managed .NET.
- **CPU & GPU Execution** — Multi-threaded AVX2/FMA CPU backend (`Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q8_0`, `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`, `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ3_XXS`, `IQ3_S`, `IQ4_XS`, `IQ4_NL`, `BF16`, `F16`, `F32`) with L3-cache topology placement and adaptive load control across Windows, Linux, and macOS, plus full-offload Vulkan 1.2 Compute backend (Buffer Device Address push constants, subgroup-cooperative quantized MatMul, cooperative matrix tensor cores, single-submit staging fusion, automatic CPU fallback).
- **Modern Model Architectures** — `llama` (Llama / SmolLM2), `qwen2`, `qwen3`, `qwen35` (Gated DeltaNet + Conv1D + QG attention + partial NeoX RoPE, multi-token prediction), `lfm2` (ShortConv hybrid), and `gemma4` (SWA, shared KV layers, proportional RoPE, Per-Layer Embeddings, final logit softcapping, and its draft model for speculative decoding).
- **Drop-In CLI & HTTP Server (`tedd-llm`)** — Single self-contained executable supporting both **Ollama** (`serve`, `run`, `pull`, `create`, `list`, `show`, `ps`, `cp`, `rm`, `stop` + `/api/*`) and **llama.cpp** (`-m`, `-p`, `-cnv`, `-ngl`, `-cram`, `--slot-save-path`, `--grammar`, `-j`, `server`, `bench` + `/completion`, `/slots`, `/tokenize`, `/v1/*`).
- **Production Serving Features** — Multi-chat host-RAM KV/recurrent swapping (`--cache-ram`) with batched GPU VRAM upload on resume, persistent `/slots` disk checkpoints (`--slot-save-path`), prefix fork/rewind, portable CPU/GPU FP16 checkpoint serialization, lockstep multi-sequence batched decode (`ForwardBatchSingleToken`), zero-allocation `TokenToSpan` UTF-8 decoding, and 3-tier AVX2 GBNF grammar-constrained sampling.

## Benchmarks (RTX 4090 & Ryzen 9 5950X)

Isolated-process benchmarks (`pp=128`, `tg=64`, `ctx=2048`, `16t` CPU / RTX 4090 GPU, `Q4_K_M` GGUFs vs identical merged Safetensors on Unsloth `2026.12.5`):

| Model (`Q4_K_M`) | `tedd-vulkan` (C#) | `llama-bench` (CUDA) | `Ollama` GPU | `LLamaSharp` Vulkan | `Unsloth` 4-bit / BF16 | `tedd-cpu` (C#, 16t) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **SmolLM2-360M** | **27,693 pp / 911.6 tg** | 17,114 / 810.1 | 7,905 / 586.8 | 13,087 / 373.1 | 984 / 19.1 · 1,214 / 12.9 | **2,610 pp / 144.6 tg** |
| **Qwen2.5-0.5B** | **27,442 pp / 898.2 tg** | 21,173 / 793.9 | 6,689 / 398.1 | 14,613 / 385.3 | 1,319 / 22.3 · 2,130 / 21.2 | **2,320 pp / 97.3 tg** |
| **Qwen3-0.6B** | **23,066 pp / 797.9 tg** | 22,003 / 730.4 | 5,763 / 463.4 | 11,391 / 377.2 | 774 / 17.3 · 1,060 / 14.7 | **1,955 pp / 91.1 tg** |
| **Qwen3.5-0.8B** | **17,824 pp / 728.1 tg** | 16,169 / 576.1 | 3,491 / 387.0 | 13,470 / 282.3 | 748 / 11.7 · 1,094 / 13.8 | **1,521 pp / 62.4 tg** |

CPU engines, 16 threads (`pp / tg`, median of 8 interleaved rounds, 2026-12-28, commit `8ca6a82`, llama.cpp build 13554, Ollama 0.40.26, LLamaSharp 0.30.0):

| Model (`Q4_K_M`) | `tedd-cpu` (C#) | `llama-bench` CPU | `Ollama` CPU | `LLamaSharp` CPU |
| :--- | ---: | ---: | ---: | ---: |
| **SmolLM2-360M** | **2,610 / 144.6** | 628 / 107.7 | 575 / 99.4 | 615 / 100.0 |
| **Qwen2.5-0.5B** | **2,320 / 97.3** | 586 / 82.8 | 535 / 74.8 | 574 / 79.2 |
| **Qwen3-0.6B** | **1,955 / 91.1** | 1,052 / 77.8 | 1,071 / 70.9 | 917 / 70.8 |
| **Qwen3.5-0.8B** | **1,521 / 62.4** | 786 / 53.7 | 733 / 52.4 | 512 / 43.0 |

All four engines ran interleaved in random order per round (3 timed repetitions after 3 warmups for `tedd-cpu`, `Ollama`, and `LLamaSharp`, and built-in warmup for `llama-bench`), all using their default `f16` KV cache, calculating all logits, and with no drafts, on a lightly loaded desktop (median background load 3.3–3.8 of 32 logical threads; rounds with transient background CPU spikes were discarded and re-run as whole rounds). Across the four models, per-round geometric mean decode speedups over `llama-bench` are 1.16× (95% CI 1.13–1.20) on Qwen2.5-0.5B, 1.18× (1.12–1.25) on Qwen3-0.6B, 1.18× (1.14–1.22) on Qwen3.5-0.8B, and 1.34× (1.24–1.45) on SmolLM2-360M.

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
tedd-llm server -m model.gguf --host 0.0.0.0 --port 8080 -c 4096 -ngl all -cram 4096 --slot-save-path ./slots
tedd-llm bench -m model.gguf -p 512 -n 128 -r 3
```

On the CPU, text that repeats a part of the prompt or the reply (JSON, code edits, quotes) is decoded several tokens at a time (speculative decoding by n-gram lookup). Phrases that are frequent in earlier replies of the loaded model help, too: a server with `qwen3:0.6b` decoded 100 different prompts 1.15 times as fast with them. Earlier replies change only the time of a reply, never its text: the output is bit-identical to normal decoding for every sampler. At most 2 MB of phrases are kept, until the model is unloaded, and prompts are not a part of them. A client can find out by the time of its own replies which phrases the model wrote for others. Thus a server that other computers can reach learns only from the conversation itself, unless you start it with `--share-lookup`; use `--no-share-lookup` if several persons use a local server, for example through a proxy. Use `--no-lookup` with `run`, `serve`, `server` or the llama-cli flags to turn all this off. It is not used with GPU layers. Models with recurrent layers (`qwen35`, `lfm2`) need memory for a second copy of their recurrent state (27 MB for `qwen3.5:0.8b`).

On the CPU, a small draft model can predict the next tokens of any text. The large model checks several of them in one pass, thus the output is also bit-identical. A draft model is any much smaller model with the same tokenizer, as with `-md` in llama.cpp, or the special draft model of Gemma 4. With Qwen3-0.6B as the draft model, Qwen3-8B (both Q4_K_M) decoded ten test prompts 1.9 times as fast (16 threads, on a computer with other load). `gemma4:e4b` decoded ten test prompts 1.7 to 2.0 times as fast with its draft model, depending on the load of the computer (1.2 times for a story, 3 times for code; 16 threads). The models of the Ollama library can contain a draft model: `tedd-llm pull gemma4:e4b` gets it, and it is then used automatically. The one of `gemma4:e4b` needs about 150 MB of private memory; an ordinary model needs the memory of a second model and its KV cache. For a GGUF file, name the file of the draft model with `-md <draft.gguf>`, or with the line `DRAFT <draft.gguf>` in a Modelfile. Use `--no-draft`, or `PARAMETER draft_num_predict 0` in a Modelfile, to turn it off. Beside a draft model, the n-gram lookup is used only for text that certainly repeats, because it needs no time.

Some GGUF files of Qwen3.5 models contain a block for multi-token prediction (MTP). On the CPU, the model uses it automatically to predict its own next tokens, and checks them in the same way: the output stays bit-identical. With 16 threads, a Qwen3.5-0.8B (Q4_K_M) wrote ten test replies 1.7 times as fast, and a Qwen3.8-27B (Q4_K_XL) three test replies 2.5 times as fast. In exchange, the prompt of the 0.8B model takes 4 % more time. `--no-draft` and `PARAMETER draft_num_predict 0` turn this off, too.

A model makes drafts of any kind only while one of its generations decodes: several at the same time share their passes instead. `tedd-llm bench` measures without drafts, as llama-bench does.

On the CPU, the engine computes only the logits that the sampler can use: the best tokens for greedy or top-k sampling, or the tokens that a grammar permits. These logits are bit-identical to those of the complete output layer. A small copy of the output matrix (13 to 72 MB for the models above) finds the candidates by an estimate with a margin of 6 standard deviations. Thus a missing candidate is very improbable, but not impossible. Use `--no-logit-selection` to compute all logits. The engine also does this without top-k and with Mirostat.

The server runs up to 4 generations of one model at the same time on the CPU (1 with GPU layers). They share each pass over the weights, so the total speed is much higher than one after the other. Each generation can use the complete context, and each of the last conversations keeps its KV cache. Set the number with `-np <n>`, `OLLAMA_NUM_PARALLEL` or `LLAMA_ARG_N_PARALLEL`.

### Multi-Chat Caching, GPU Slot Swapping & Persistent Checkpoints

When more conversations are active than `-np` live slots (for example, multiple chats sharing the default single GPU slot `-np 1`), `tedd-llm` automatically parks evicted conversations in host RAM as compact `f16` KV (and `f32` Conv1D/DeltaNet recurrent) snapshots. When a parked conversation resumes, its cached state is uploaded straight back into a GPU VRAM or CPU slot via batched staging transfers instead of re-evaluating earlier turns:

- **Host-RAM chat cache (`-cram` / `--cache-ram <MiB>`, `LLAMA_ARG_CACHE_RAM`):** enabled by default up to one quarter of physical RAM (between `256` and `8192` MiB), using least-recently-used eviction. Pass `-cram 0` to disable parking, or `-cram -1` for no limit.
- **Shared prefix branching & stripped `<think>` blocks:** a new conversation that shares at least 32 prefix tokens (such as a system prompt) with a live slot or a parked snapshot forks or uploads only that prefix without discarding the parked conversation. For hybrid recurrent models (`qwen35`, `lfm2`), the server also saves pre-reply recurrent checkpoints on both CPU and GPU so multi-turn chats still reuse their full prompt history when clients strip `<think>...</think>` blocks.
- **Prefix-only boundary (no arbitrary chunk fusion):** cached keys store their exact RoPE positional rotation (`0..N-1`) and depend causally on all earlier tokens. Two independently cached chunks cannot be concatenated ("fused") together; tokens after the shared prefix are prefilled normally.
- **Persistent disk slot checkpoints (`--slot-save-path <dir>`, `LLAMA_ARG_SLOT_SAVE_PATH`):** start `serve` or `server` with `--slot-save-path <dir>` to enable `llama-server`-compatible slot persistence across server restarts (`GET /slots`, `POST /slots/{id}?action=save`, `POST /slots/{id}?action=restore`, `POST /slots/{id}?action=erase`, and optional `"id_slot"` in `POST /completion`):

```bash
curl -X POST "http://127.0.0.1:8080/slots/0?action=save" -H "Content-Type: application/json" -d '{"filename":"chat1.bin"}'
curl -X POST "http://127.0.0.1:8080/slots/0?action=restore" -H "Content-Type: application/json" -d '{"filename":"chat1.bin"}'
curl -X POST "http://127.0.0.1:8080/slots/0?action=erase"
```

You can also rename or symlink `tedd-llm` to `ollama`, `llama-cli`, `llama-server`, or `llama-bench` to match their default entry points directly.

For CPU inference, the engine copies the projection weights into a layout that decodes faster. The copy needs private memory of about the size of the model file, or up to twice that size for the 2-bit `IQ` types. The engine makes no copy that is larger than three quarters of the physical memory. `--no-repack` (or `LLAMA_ARG_REPACK=0`) turns it off, as in llama.cpp.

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

// Park chat state from GPU VRAM (or CPU) into a portable FP16 byte[] snapshot, and upload back on resume:
byte[] chatSnapshot = engine.SerializeCheckpoint(seq);
engine.RestoreCheckpoint(seq, chatSnapshot); // in-place restore (or engine.DeserializeCheckpoint(chatSnapshot))
```

## Differences from llama.cpp and Ollama

`tedd-llm` accepts the usual commands and options of both tools, but some defaults differ. The same model, prompt, and options can therefore give different text.

### Compatibility Presets

`--compat llama.cpp` and `--compat ollama` select the sampling defaults of the other tool:

```bash
tedd-llm serve --compat ollama
tedd-llm -m model.gguf -p "Hello" --compat llama.cpp
```

| Default | No preset | `--compat llama.cpp` | `--compat ollama` |
| :--- | :--- | :--- | :--- |
| Repeat penalty | 1.1 | 1.0 (off) | 1.0 (off) |
| `top_p` / `min_p` | 0.95 / 0.05 | 0.95 / 0.05 | 0.9 / 0 (off) |

- **Scope:** `run`, `serve`, `server`, and the llama-cli options use the preset. A preset also selects the KV cache type of the other tool, but `f16` is the default of all three tools on the CPU. Therefore, a preset has no effect on `bench`, which always selects the most probable token. In the library, `LlmEngineOptions.Compatibility` selects only the KV cache type, so it has no effect either.
- **Limits:** a preset sets values. It does not change the other defaults below, such as the sampler order, and it does not make the output identical to the other tool. Tedd.LLM does not use `general.sampling.sequence` and `general.sampling.xtc_*`, and with Mirostat it still applies the penalties, but llama.cpp does not. It uses `mirostat` from a Modelfile, but Ollama ignores it. A renamed or symlinked `tedd-llm` does not select a preset.

### Priority of Sampling Values

With and without a preset, Tedd.LLM takes each sampling value from the first of these sources that contains it:

1. The HTTP request. The `/v1/*` endpoints also accept the sampling fields of `/completion`, such as `top_k` and `repeat_last_n`.
2. The command-line options, such as `--temp` and `-n`. For `serve` and `server`, they are the defaults for all requests. A request with a negative token limit, such as `num_predict` -1, does not remove the limit of `-n`. In a chat with `run`, `/set` replaces the options.
3. The Modelfile of a stored model. A pulled model can also contain such values, and a model that you create `FROM` another stored model inherits them. `tedd-llm show <model> --parameters` shows them all. `/save <model>` in a chat stores the values of the sampling options and of `/set` in a new model, but not those of `-c`, `-t` and `-ngl`.
4. The GGUF file (`general.sampling.*`). For example, a GGUF file of Qwen2.5 can contain a repeat penalty of 1.1. With `--compat llama.cpp`, Tedd.LLM ignores `typ_p`, `penalty_present`, and `penalty_freq`, because llama.cpp does not read them.
5. The defaults. The table above shows those that a preset changes. The others are the same with and without a preset, for example temperature 0.8 and `top_k` 40.

Stop sequences are an exception: those of all sources apply together.

### KV Cache Type on the CPU

By default, Tedd.LLM stores the attention keys and values (K and V) as `f16`, as llama.cpp and Ollama do. Tedd.LLM also supports `f32`, but no quantized type such as `q8_0`. Up to version 0.2.1, the default was `f32`.

Keep `f16` if you have no reason to change it: it needs half the memory of `f32` and usually decodes faster with a long context (see **Speed** below). Select `f32` to store K and V without rounding, or to use the same type as version 0.2.1.

```bash
# CPU inference with f32. K and V share one type, so one of -ctk and -ctv is enough.
tedd-llm serve -ngl 0 -ctk f32
tedd-llm -m model.gguf -p "Hello" -ngl 0 -ctk f32

# Or use the Ollama environment variable. PowerShell: $env:OLLAMA_KV_CACHE_TYPE = "f32"; tedd-llm serve -ngl 0
OLLAMA_KV_CACHE_TYPE=f32 tedd-llm serve -ngl 0
```

```csharp
using var engine = new LlmEngine(weights, new LlmEngineOptions
{
    MaxContextTokens = 4096,
    KvCacheType = KvCacheType.F32 // default: F16
});
```

- **Priority:** `-ctk`/`-ctv`, then `OLLAMA_KV_CACHE_TYPE`, then `--compat`, then `f16`. In the library, `KvCacheType` has priority over `Compatibility`.
- **Scope:** the type applies to all models of the process, or to one engine in the library. An HTTP request cannot select it. The Vulkan backend always uses `f32`, and the CLI uses Vulkan if it finds a suitable GPU. `-ngl 0` selects the CPU, but `num_gpu` in an `/api/*` request has priority.
- **Other types:** `-ctk q8_0` is an error. An unsupported value in `OLLAMA_KV_CACHE_TYPE`, such as `q8_0`, selects `f16` with a warning.
- **Range:** Tedd.LLM limits `f16` values to ±65504. llama.cpp stores larger values as infinity.
- **Checkpoints:** `SerializeCheckpoint` always stores K and V as `f16` (and recurrent Conv1D/SSM state as `f32`), so a restored `f32` sequence contains rounded K/V values while an `f16` sequence does not change. Checkpoints are portable between CPU and Vulkan GPU across all six architectures, and non-recurrent snapshots also support partial prefix restoration (`RestoreCheckpoint(seq, snapshot, prefixTokens)`).

**Memory:** the table shows the KV data of one sequence with 4,096 tokens. The model weights need additional memory, which does not depend on the KV type. On the CPU, the server can use such a cache for each of 4 simultaneous generations (`-np`).

| Model | `f32` | `f16` |
| :--- | ---: | ---: |
| **SmolLM2-360M** | 320 MiB | 160 MiB |
| **Qwen2.5-0.5B** | 96 MiB | 48 MiB |
| **Qwen3-0.6B** | 896 MiB | 448 MiB |
| **Qwen3.5-0.8B** | 96 MiB | 48 MiB |

The process can reserve more than this for both types, because the cache grows in large steps.

**Output:** the type has only a small effect. In a test with these four models (`Q4_K_M`), Tedd.LLM and llama.cpp got the same previous tokens at each of 1,280 decode steps. The most probable token agreed with llama.cpp in 1,254 steps with `f32` and in 1,256 steps with `f16`. For scale, llama.cpp agreed with itself in 1,256 steps after a change from its default (`f16`) to `-fa off -ctk f32 -ctv f32`. The test used the CPU library of LLamaSharp 0.30.0 with 150-token prompts.

**Speed:** with `f16`, each token reads half as much KV data, but every value must be converted to `f32` before use. In a test with Tedd.LLM 0.2.1 and these four models on a Ryzen 9 5950X, with 2,000 tokens in the context and 16 threads, `f16` increased the decode speed by 37 % (Qwen3-0.6B), 23 % (SmolLM2-360M), 7 % (Qwen2.5-0.5B), and 5 % (Qwen3.5-0.8B). With 4 threads, the increase was 21 % for Qwen3-0.6B, and the others changed by 3 % or less. With 150 tokens, the change was between -1 % and +5 %. The largest loss in the test was 2.5 % (SmolLM2-360M, 768 tokens, 4 threads). The prefill speed changed by less than 2 %. The speed on CPUs without AVX2, such as Arm64, was not measured.

The result depends on the model, the context length, and the computer, so measure it with your model. The first two commands compare both types with 2,000 tokens in the context. The last command is the equivalent test of llama.cpp with `f16`: compare its rows `pp2000` and `tg64 @ d2000`, not `tg64`.

```bash
# -t: number of physical cores. Set it in all commands, because the default values differ.
tedd-llm bench -m model.gguf -ngl 0 -t 16 -p 2000 -n 64 -ctk f32
tedd-llm bench -m model.gguf -ngl 0 -t 16 -p 2000 -n 64 -ctk f16
llama-bench -m model.gguf -ngl 0 -dev none -t 16 -p 2000 -n 64 -d 0,2000
```

The CPU values in the Benchmarks section were measured with the default `f16` KV cache on all four engines.

For a true `f32` cache in llama.cpp, use `-fa off -ctk f32 -ctv f32`. With flash attention, which is on by default on the CPU, llama.cpp converts `f32` keys and values to `f16` before attention.

### Other Defaults

`--compat` does not change these defaults:

| Setting | Tedd.LLM | llama.cpp | Ollama |
| :--- | :--- | :--- | :--- |
| Position of temperature in the sampler order | before `min_p` and `top_p` | last | last |
| Random generator (the same seed gives different text) | xoshiro256** | MT19937 | MT19937 |
| Context length | model length, maximum 4,096 | model length, less if the memory is not sufficient | 4,096, 32,768, or 262,144, by VRAM, maximum the model length |
| Prompt longer than the context, with `/api/*` and `run` | the oldest messages of a chat are removed; if one prompt is too long, its first tokens and its end are used | – | the same; some models give an error |
| Prompt longer than the context, with `/v1/*`, `/completion`, `/infill`, and the llama-cli options | error; `/infill` uses the text near the gap | error; `/infill` always shortens the text | the same as with `/api/*` |
| Space for the reply after the removal of messages | `num_predict`, or a quarter of the context, maximum half of it | – | none |
| Output reaches the context length | stops | stops | discards older tokens and continues; stops with some models, such as Qwen3.5 |
| Context of the `tg` test in `bench` | the prompt of the `pp` test | empty (`-d` sets a length) | – |
| Lists of values in `bench`, such as `-p 512,1024`, and options that it does not support | error | one test for each value | – |
| Prompt that starts with the text of the BOS token | one BOS token | two in a prompt without a chat template | two in a prompt without a chat template |
| Host-RAM cache for evicted conversations (`-cram`) | 25 % of RAM (`256`–`8,192` MiB), CPU & GPU | `8,192` MiB | active slots only |
| `/save` in a chat | stores the system prompt, the template, and the parameters | – | stores also the messages |

In a chat, Tedd.LLM removes several messages at a time. The next turns then start with the same text, and the server can use its prompt cache. To get an error in `/api/generate` and `/api/chat` instead of a shorter prompt, set the field `truncate` to `false`. The value `false` for `shift` prevents only the cut of one long prompt.

Tedd.LLM reads the RoPE scaling of a GGUF file: the factors of Llama 3.1 to 3.3, linear scaling, and YaRN. A model with LongRoPE tables gives an error.

To compare the text of the tools, use greedy decoding with a preset, because the repeat penalty also changes greedy output: `--temp 0 --compat llama.cpp`, or `temperature` 0 in a request to a server with a preset. For a comparison with `llama-cli`, also add `-st` to both commands: `llama-cli` always applies the chat template to `-p`, and `tedd-llm` applies it only with an option such as `-st`. Small numerical differences can still change the text: in a test with 12 prompts for each of the four models and 32 new tokens, the greedy text was equal to that of `llama-server` for 22 of 48 prompts with the preset, and for 4 with only `-ctk f16`, which is now the default. `llama-server` was equal to itself for 21 prompts after a change of its CPU kernels and threads (`-nr -t 4` instead of `-t 2`). With random sampling, the text differs even with a preset.

This table and the table of the presets were verified against the sources of llama.cpp b13554 and Ollama v0.40.21, which contains llama.cpp b12973. The Ollama columns apply to GGUF models.

## Build, Test & Publish

```powershell
dotnet test src\Tedd.LLM.sln -c Release
dotnet pack src\Tedd.LLM\Tedd.LLM.csproj -c Release

# Publish standalone single-file CLI binary
dotnet publish src\Tedd.LLM.Cli\Tedd.LLM.Cli.csproj -c Release -r win-x64 --self-contained true -p:PublishSingleFile=true -p:IncludeNativeLibrariesForSelfExtract=true
```

## License

Licensed under the [Apache License 2.0](https://github.com/tedd/Tedd.LLM/blob/main/LICENSE).
