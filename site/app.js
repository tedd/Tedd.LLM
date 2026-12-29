document.querySelectorAll("[data-copy-target]").forEach((button) => {
  button.addEventListener("click", async () => {
    const source = document.getElementById(button.dataset.copyTarget);
    if (!source) return;
    const original = button.textContent;
    try {
      await navigator.clipboard.writeText(source.textContent.trim());
      button.textContent = "Copied";
    } catch {
      const selection = window.getSelection();
      selection?.removeAllRanges();
      const range = document.createRange();
      range.selectNodeContents(source);
      selection?.addRange(range);
      button.textContent = "Selected";
    }
    window.setTimeout(() => { button.textContent = original; }, 1800);
  });
});

const backendProfiles = {
  vulkan: {
    barLabel: "Vulkan 1.2 · Full GPU Offload",
    computeTitle: "Vulkan 1.2 / 1.3 SPIR-V compute",
    computeDetail: "55 GLSL shaders · CoopMat Tensor Cores + FlashAttention + fused Gate+Up · CB reuse",
    computeTag: "VRAM · Silk.NET",
    cacheTitle: "GPU sequence slots + FP16 checkpoints",
    cacheDetail: "VRAM KV/conv/SSM slots · automatic RAM-to-VRAM chat swap · batched FP16 checkpoints",
    cacheTag: "GPU Slots",
    placement: "Vulkan (GPU); GPU layers N/N · automatic CPU fallback"
  },
  cpu: {
    barLabel: "CPU · AVX2 / FMA SIMD",
    computeTitle: "Multi-threaded AVX2 / FMA kernels",
    computeDetail: "20 GGML quant & float formats · L3-topology placement & adaptive load control (Win/Linux/macOS)",
    computeTag: "AVX2 · FMA",
    cacheTitle: "Host F16 KV & recurrent state",
    cacheDetail: "Default F16 KV cache (optional F32) · O(1) prefix rewind · fast deep fork · FP16 RAM snapshots",
    cacheTag: "Host RAM",
    placement: "CPU (16d/16b threads) · zero native inference binaries"
  }
};

const toggleButtons = document.querySelectorAll("[data-backend-mode]");
if (toggleButtons.length) {
  const barLabel = document.querySelector("[data-pipeline-bar]");
  const computeTitle = document.querySelector("[data-compute-title]");
  const computeDetail = document.querySelector("[data-compute-detail]");
  const computeTag = document.querySelector("[data-compute-tag]");
  const cacheTitle = document.querySelector("[data-cache-title]");
  const cacheDetail = document.querySelector("[data-cache-detail]");
  const cacheTag = document.querySelector("[data-cache-tag]");
  const placement = document.querySelector("[data-pipeline-placement]");

  toggleButtons.forEach((button) => {
    button.addEventListener("click", () => {
      const profile = backendProfiles[button.dataset.backendMode];
      if (!profile) return;
      toggleButtons.forEach((btn) => {
        btn.setAttribute("aria-pressed", btn === button ? "true" : "false");
      });
      if (barLabel) barLabel.textContent = profile.barLabel;
      if (computeTitle) computeTitle.textContent = profile.computeTitle;
      if (computeDetail) computeDetail.textContent = profile.computeDetail;
      if (computeTag) computeTag.textContent = profile.computeTag;
      if (cacheTitle) cacheTitle.textContent = profile.cacheTitle;
      if (cacheDetail) cacheDetail.textContent = profile.cacheDetail;
      if (cacheTag) cacheTag.textContent = profile.cacheTag;
      if (placement) placement.textContent = profile.placement;
    });
  });
}

// Interactive llama.cpp, Ollama, and Unsloth benchmark comparison charts
const benchModelSelect = document.getElementById("bench-model");
const benchDeviceSelect = document.getElementById("bench-device");
if (benchModelSelect && benchDeviceSelect) {
  const benchData = {
    "smollm2-360m": {
      meta: "258.1 MiB · llama arch · 32 layers · pp=128, tg=64 · 64/64 exact parity vs llama.cpp & Unsloth BF16 (Q8_0)",
      gpu: [
        { label: "Tedd.LLM · Vulkan (C#)", decode: 911.6, prefill: 27692.6, ours: true },
        { label: "llama.cpp CLI · CUDA", decode: 810.1, prefill: 17114.3, ours: false },
        { label: "Ollama · GPU", decode: 586.8, prefill: 7904.5, ours: false },
        { label: "LLamaSharp · Vulkan", decode: 373.1, prefill: 13087.4, ours: false },
        { label: "Unsloth · 4-bit (CUDA)", decode: 19.1, prefill: 984.3, ours: false, unsloth: true },
        { label: "Unsloth · BF16 (CUDA)", decode: 12.9, prefill: 1213.7, ours: false, unsloth: true }
      ],
      cpu: [
        { label: "Tedd.LLM · CPU (C#)", decode: 144.6, prefill: 2610.4, ours: true },
        { label: "llama.cpp CLI · CPU", decode: 107.7, prefill: 627.8, ours: false },
        { label: "LLamaSharp · CPU", decode: 100.0, prefill: 614.8, ours: false },
        { label: "Ollama · CPU", decode: 99.4, prefill: 575.2, ours: false }
      ],
      cpuDecodeNote: "Per-round geometric mean vs llama.cpp CLI: 1.34× (95% CI 1.24–1.45)."
    },
    "qwen25-0.5b": {
      meta: "379.4 MiB · qwen2 arch · 24 layers · pp=128, tg=64 · 64/64 exact Vulkan parity vs LLamaSharp",
      gpu: [
        { label: "Tedd.LLM · Vulkan (C#)", decode: 898.2, prefill: 27441.9, ours: true },
        { label: "llama.cpp CLI · CUDA", decode: 793.9, prefill: 21173.2, ours: false },
        { label: "Ollama · GPU", decode: 398.1, prefill: 6688.5, ours: false },
        { label: "LLamaSharp · Vulkan", decode: 385.3, prefill: 14612.8, ours: false },
        { label: "Unsloth · 4-bit (CUDA)", decode: 22.3, prefill: 1318.8, ours: false, unsloth: true },
        { label: "Unsloth · BF16 (CUDA)", decode: 21.2, prefill: 2130.1, ours: false, unsloth: true }
      ],
      cpu: [
        { label: "Tedd.LLM · CPU (C#)", decode: 97.3, prefill: 2319.5, ours: true },
        { label: "llama.cpp CLI · CPU", decode: 82.8, prefill: 585.7, ours: false },
        { label: "LLamaSharp · CPU", decode: 79.2, prefill: 573.5, ours: false },
        { label: "Ollama · CPU", decode: 74.8, prefill: 535.2, ours: false }
      ],
      cpuDecodeNote: "Per-round geometric mean vs llama.cpp CLI: 1.16× (95% CI 1.13–1.20)."
    },
    "qwen3-0.6b": {
      meta: "378.3 MiB · qwen3 arch · 28 layers · pp=128, tg=64 · 64/64 exact Vulkan parity vs LLamaSharp",
      gpu: [
        { label: "Tedd.LLM · Vulkan (C#)", decode: 797.9, prefill: 23065.8, ours: true },
        { label: "llama.cpp CLI · CUDA", decode: 730.4, prefill: 22002.7, ours: false },
        { label: "Ollama · GPU", decode: 463.4, prefill: 5762.5, ours: false },
        { label: "LLamaSharp · Vulkan", decode: 377.2, prefill: 11390.7, ours: false },
        { label: "Unsloth · 4-bit (CUDA)", decode: 17.3, prefill: 773.9, ours: false, unsloth: true },
        { label: "Unsloth · BF16 (CUDA)", decode: 14.7, prefill: 1059.5, ours: false, unsloth: true }
      ],
      cpu: [
        { label: "Tedd.LLM · CPU (C#)", decode: 91.1, prefill: 1954.9, ours: true },
        { label: "llama.cpp CLI · CPU", decode: 77.8, prefill: 1052.1, ours: false },
        { label: "Ollama · CPU", decode: 70.9, prefill: 1070.8, ours: false },
        { label: "LLamaSharp · CPU", decode: 70.8, prefill: 916.7, ours: false }
      ],
      cpuDecodeNote: "Per-round geometric mean vs llama.cpp CLI: 1.18× (95% CI 1.12–1.25)."
    },
    "qwen35-0.8b": {
      meta: "504.8 MiB · qwen35 Gated DeltaNet · 24 layers · pp=128, tg=64 · 32/32 native Vulkan parity",
      gpu: [
        { label: "Tedd.LLM · Vulkan (C#)", decode: 728.1, prefill: 17823.6, ours: true },
        { label: "llama.cpp CLI · CUDA", decode: 576.1, prefill: 16168.6, ours: false },
        { label: "Ollama · GPU", decode: 387.0, prefill: 3490.7, ours: false },
        { label: "LLamaSharp · Vulkan", decode: 282.3, prefill: 13469.9, ours: false },
        { label: "Unsloth · BF16 (CUDA)", decode: 13.8, prefill: 1093.9, ours: false, unsloth: true },
        { label: "Unsloth · 4-bit (CUDA)", decode: 11.7, prefill: 747.7, ours: false, unsloth: true }
      ],
      cpu: [
        { label: "Tedd.LLM · CPU (C#)", decode: 62.4, prefill: 1521.0, ours: true },
        { label: "llama.cpp CLI · CPU", decode: 53.7, prefill: 785.8, ours: false },
        { label: "Ollama · CPU", decode: 52.4, prefill: 733.1, ours: false },
        { label: "LLamaSharp · CPU", decode: 43.0, prefill: 511.8, ours: false }
      ],
      cpuDecodeNote: "Per-round geometric mean vs llama.cpp CLI: 1.18× (95% CI 1.14–1.22)."
    }
  };

  const metaEl = document.querySelector("[data-bench-meta]");
  const decodeRowsEl = document.querySelector("[data-bench-decode-rows]");
  const prefillRowsEl = document.querySelector("[data-bench-prefill-rows]");
  const decodeSummaryEl = document.querySelector("[data-bench-decode-summary]");
  const prefillSummaryEl = document.querySelector("[data-bench-prefill-summary]");
  const decodeSubtitleEl = document.querySelector("[data-bench-decode-subtitle]");
  const prefillSubtitleEl = document.querySelector("[data-bench-prefill-subtitle]");

  function formatTok(v) {
    return v >= 1000
      ? Math.round(v).toLocaleString("en-US")
      : v.toFixed(1);
  }

  function renderMetric(container, rows, key) {
    const sorted = [...rows].sort((a, b) => b[key] - a[key]);
    const peak = sorted[0][key];
    container.replaceChildren(...sorted.map((row) => {
      const el = document.createElement("div");
      el.className = `bar-row${row.ours ? " comparison-ours" : ""}`;
      const name = document.createElement("span");
      name.textContent = row.label;
      const track = document.createElement("div");
      track.className = "bar-track";
      const bar = document.createElement("i");
      bar.className = `bar ${row.ours ? "ours" : "other"}`;
      bar.style.width = `${Math.max(1.2, row[key] / peak * 100).toFixed(2)}%`;
      track.append(bar);
      const val = document.createElement("b");
      val.textContent = formatTok(row[key]);
      el.append(name, track, val);
      return el;
    }));
  }

  function summarize(rows, key) {
    const ours = rows.find((r) => r.ours);
    const competitors = rows.filter((r) => !r.ours).sort((a, b) => b[key] - a[key]);
    const bestOther = competitors[0];
    const ratio = ours[key] / bestOther[key];
    const bestUnsloth = rows.filter((r) => r.unsloth).sort((a, b) => b[key] - a[key])[0];
    if (bestUnsloth) {
      const uRatio = ours[key] / bestUnsloth[key];
      return `Tedd.LLM achieves <strong>${ratio.toFixed(2)}×</strong> the throughput of <strong>${bestOther.label}</strong> and <strong>${uRatio.toFixed(1)}×</strong> <strong>${bestUnsloth.label}</strong>.`;
    }
    return `Tedd.LLM achieves <strong>${ratio.toFixed(2)}×</strong> the throughput of the fastest native competitor (<strong>${bestOther.label}</strong>) on this workload.`;
  }

  function updateBenchmarks() {
    const model = benchData[benchModelSelect.value];
    const device = benchDeviceSelect.value;
    if (!model || !model[device]) return;
    const rows = model[device];
    const devLabel = device === "gpu" ? "GPU (RTX 4090 · Vulkan vs CUDA)" : "CPU (Ryzen 9 5950X · 16 threads)";
    if (metaEl) metaEl.textContent = model.meta;
    if (decodeSubtitleEl) decodeSubtitleEl.textContent = `${devLabel} · tg=64 · tokens/s (higher is better)`;
    if (prefillSubtitleEl) prefillSubtitleEl.textContent = `${devLabel} · pp=128 · tokens/s (higher is better)`;
    if (decodeRowsEl) renderMetric(decodeRowsEl, rows, "decode");
    if (prefillRowsEl) renderMetric(prefillRowsEl, rows, "prefill");
    const decodeNote = device === "cpu" && model.cpuDecodeNote ? ` ${model.cpuDecodeNote}` : "";
    if (decodeSummaryEl) decodeSummaryEl.innerHTML = summarize(rows, "decode") + decodeNote;
    if (prefillSummaryEl) prefillSummaryEl.innerHTML = summarize(rows, "prefill");
  }

  benchModelSelect.addEventListener("change", updateBenchmarks);
  benchDeviceSelect.addEventListener("change", updateBenchmarks);
  updateBenchmarks();
}
