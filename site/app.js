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
    cacheDetail: "VRAM KV/conv/SSM slots · device-side copy/rewind · RAM checkpoint serialization",
    cacheTag: "GPU Slots",
    placement: "Vulkan (GPU); GPU layers N/N · automatic CPU fallback"
  },
  cpu: {
    barLabel: "CPU · AVX2 / FMA SIMD",
    computeTitle: "Multi-threaded AVX2 / FMA kernels",
    computeDetail: "20 GGML quant & float formats · separate decode/batch thread pools · zero-copy mmap weights",
    computeTag: "AVX2 · FMA",
    cacheTitle: "Host KV & recurrent state",
    cacheDetail: "Lazy-grown KV buffers · O(1) prefix rewind · fast deep fork · FP16 RAM snapshots",
    cacheTag: "Host RAM",
    placement: "CPU (8d/8b threads) · zero native inference binaries"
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
        { label: "Tedd.LLM · CPU (C#)", decode: 139.8, prefill: 2054.1, ours: true },
        { label: "llama.cpp CLI · CPU", decode: 117.0, prefill: 635.8, ours: false },
        { label: "Ollama · CPU", decode: 107.9, prefill: 567.6, ours: false },
        { label: "LLamaSharp · CPU (2026-12-22)", decode: 92.8, prefill: 600.8, ours: false }
      ]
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
        { label: "Tedd.LLM · CPU (C#)", decode: 98.1, prefill: 1869.6, ours: true },
        { label: "llama.cpp CLI · CPU", decode: 89.0, prefill: 595.6, ours: false },
        { label: "Ollama · CPU", decode: 81.7, prefill: 539.9, ours: false },
        { label: "LLamaSharp · CPU (2026-12-22)", decode: 72.5, prefill: 556.4, ours: false }
      ]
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
        { label: "Tedd.LLM · CPU (C#)", decode: 89.1, prefill: 1558.2, ours: true },
        { label: "llama.cpp CLI · CPU", decode: 85.6, prefill: 1085.9, ours: false },
        { label: "Ollama · CPU", decode: 76.6, prefill: 1063.1, ours: false },
        { label: "LLamaSharp · CPU (2026-12-22)", decode: 59.2, prefill: 777.0, ours: false }
      ],
      cpuDecodeNote: "Mean ratio of the 8 rounds: 1.04× (95% CI 1.02–1.07)."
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
        { label: "Tedd.LLM · CPU (C#)", decode: 66.2, prefill: 1262.1, ours: true },
        { label: "llama.cpp CLI · CPU", decode: 58.3, prefill: 803.9, ours: false },
        { label: "Ollama · CPU", decode: 56.3, prefill: 749.5, ours: false },
        { label: "LLamaSharp · CPU (2026-12-22)", decode: 41.1, prefill: 485.1, ours: false }
      ]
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
