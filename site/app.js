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
    computeDetail: "21 GLSL shaders · 128 B BDA push constants · subgroup MatMul · single-submit fusion",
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
