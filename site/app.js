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
    computeTitle: "Vulkan 1.2 SPIR-V 1.5 compute",
    computeDetail: "47 GLSL shaders · Tensor Cores + split-K/KV · 128 B BDA push constants · CB reuse",
    computeTag: "VRAM · Silk.NET",
    cacheTitle: "GPU sequence slots + FP16 checkpoints",
    cacheDetail: "VRAM KV/conv/SSM slots · device-side copy/rewind · RAM checkpoint serialization",
    cacheTag: "GPU Slots",
    placement: "Vulkan (GPU); GPU layers N/N · automatic CPU fallback"
  },
  cpu: {
    barLabel: "CPU · AVX2 / FMA SIMD",
    computeTitle: "Multi-threaded AVX2 / FMA kernels",
    computeDetail: "13 GGML quant & float formats · separate decode/batch thread pools · zero-copy mmap weights",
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

// Interactive llama.cpp & Ollama benchmark comparison charts
const benchModelSelect = document.getElementById("bench-model");
const benchDeviceSelect = document.getElementById("bench-device");
if (benchModelSelect && benchDeviceSelect) {
  const benchData = {
    "smollm2-360m": {
      meta: "258.1 MiB · llama arch · 32 layers · pp=128, tg=64 · 64/64 exact token parity",
      gpu: [
        { label: "Tedd.LLM · Vulkan (C#)", decode: 848.8, prefill: 19231.6, ours: true },
        { label: "llama.cpp CLI · CUDA", decode: 758.1, prefill: 17284.2, ours: false },
        { label: "Ollama · GPU", decode: 537.8, prefill: 6536.5, ours: false },
        { label: "LLamaSharp · Vulkan", decode: 312.9, prefill: 9699.9, ours: false }
      ],
      cpu: [
        { label: "Tedd.LLM · CPU (C#)", decode: 57.8, prefill: 798.7, ours: true },
        { label: "Ollama · CPU", decode: 81.0, prefill: 536.4, ours: false },
        { label: "llama.cpp CLI · CPU", decode: 40.3, prefill: 533.7, ours: false },
        { label: "LLamaSharp · CPU", decode: 28.9, prefill: 446.7, ours: false }
      ]
    },
    "qwen3-0.6b": {
      meta: "378.3 MiB · qwen3 arch · 28 layers · pp=128, tg=64 · matches LLamaSharp Vulkan parity",
      gpu: [
        { label: "Tedd.LLM · Vulkan (C#)", decode: 736.8, prefill: 17856.1, ours: true },
        { label: "llama.cpp CLI · CUDA", decode: 674.9, prefill: 17124.5, ours: false },
        { label: "Ollama · GPU", decode: 294.3, prefill: 3916.5, ours: false },
        { label: "LLamaSharp · Vulkan", decode: 292.6, prefill: 9994.0, ours: false }
      ],
      cpu: [
        { label: "Tedd.LLM · CPU (C#)", decode: 55.1, prefill: 858.1, ours: true },
        { label: "llama.cpp CLI · CPU", decode: 71.9, prefill: 987.8, ours: false },
        { label: "LLamaSharp · CPU", decode: 64.5, prefill: 859.4, ours: false },
        { label: "Ollama · CPU", decode: 61.8, prefill: 923.3, ours: false }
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
      bar.style.width = `${(row[key] / peak * 100).toFixed(2)}%`;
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
    if (decodeSummaryEl) decodeSummaryEl.innerHTML = summarize(rows, "decode");
    if (prefillSummaryEl) prefillSummaryEl.innerHTML = summarize(rows, "prefill");
  }

  benchModelSelect.addEventListener("change", updateBenchmarks);
  benchDeviceSelect.addEventListener("change", updateBenchmarks);
}
