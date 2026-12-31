/* Video Delta Reader (vdr) — GitHub Pages interactivity (zero dependencies) */
(function () {
  "use strict";

  // 1. Copy-to-clipboard buttons
  document.querySelectorAll("[data-copy-target], [data-copy-text]").forEach((btn) => {
    btn.addEventListener("click", async () => {
      let text = btn.getAttribute("data-copy-text") || "";
      const targetId = btn.getAttribute("data-copy-target");
      if (targetId) {
        const el = document.getElementById(targetId);
        if (el) text = el.textContent.trim();
      }
      if (!text) return;

      try {
        await navigator.clipboard.writeText(text);
      } catch {
        const ta = document.createElement("textarea");
        ta.value = text;
        ta.style.position = "fixed";
        ta.style.opacity = "0";
        document.body.appendChild(ta);
        ta.select();
        document.execCommand("copy");
        document.body.removeChild(ta);
      }

      const original = btn.textContent;
      btn.textContent = "COPIED";
      btn.classList.add("copied");
      setTimeout(() => {
        btn.textContent = original;
        btn.classList.remove("copied");
      }, 1500);
    });
  });

  // 2. Demo video chapter jumps
  const video = document.getElementById("demo-video");
  const chapterBtns = Array.from(document.querySelectorAll(".chapter-btn"));

  if (video && chapterBtns.length) {
    chapterBtns.forEach((btn) => {
      btn.addEventListener("click", () => {
        const t = Number(btn.getAttribute("data-time") || "0");
        video.currentTime = t;
        video.play().catch(() => {});
        chapterBtns.forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
      });
    });

    video.addEventListener("timeupdate", () => {
      const t = video.currentTime;
      let activeIdx = 0;
      for (let i = 0; i < chapterBtns.length; i++) {
        if (t >= Number(chapterBtns[i].getAttribute("data-time") || "0")) {
          activeIdx = i;
        }
      }
      chapterBtns.forEach((b, i) => b.classList.toggle("active", i === activeIdx));
    });
  }

  // 3. Interactive Token Cost Calculator (log-scale duration 10s -> 10,800s / 3h)
  const slider = document.getElementById("duration-slider");
  const presetBtns = Array.from(document.querySelectorAll(".preset-btn"));
  const durationOut = document.getElementById("calc-duration");
  const reductionOut = document.getElementById("calc-reduction");
  const savedOut = document.getElementById("calc-saved-oai");

  const MIN_SEC = 10;
  const MAX_SEC = 10800;
  const LOG_MIN = Math.log(MIN_SEC);
  const LOG_MAX = Math.log(MAX_SEC);

  function sliderToSeconds(val) {
    const frac = Number(val) / 1000;
    return Math.round(Math.exp(LOG_MIN + frac * (LOG_MAX - LOG_MIN)));
  }

  function secondsToSlider(sec) {
    const clamped = Math.max(MIN_SEC, Math.min(MAX_SEC, sec));
    return Math.round(((Math.log(clamped) - LOG_MIN) / (LOG_MAX - LOG_MIN)) * 1000);
  }

  function fmtDuration(sec) {
    if (sec < 60) return `${sec}s`;
    const h = Math.floor(sec / 3600);
    const m = Math.floor((sec % 3600) / 60);
    const s = sec % 60;
    if (h > 0) return m > 0 ? `${h}h ${m}m` : `${h}h`;
    return s > 0 ? `${m}m ${s}s` : `${m}m`;
  }

  function estimateVdrTokens(sec) {
    // Grounded against 12-video benchmark: ~700-1,300 on short clips, ~5,676 at 70m
    return Math.round(620 + Math.pow(sec, 0.52) * 65);
  }

  function updateCalculator(sec) {
    const claude = Math.round(sec * 1560);
    const openai = Math.round(sec * 1105);
    const gemini = Math.round(sec * 295);
    const vdr = estimateVdrTokens(sec);

    const setBar = (idPrefix, val) => {
      const pct = Math.min(100, (val / claude) * 100);
      const fill = document.getElementById(`bar-${idPrefix}`);
      const label = document.getElementById(`val-${idPrefix}`);
      if (fill) fill.style.width = `${pct.toFixed(2)}%`;
      if (label) label.textContent = `${val.toLocaleString()} tok`;
    };

    if (durationOut) durationOut.textContent = fmtDuration(sec);
    setBar("claude", claude);
    setBar("openai", openai);
    setBar("gemini", gemini);
    setBar("vdr", vdr);

    const redVsGemini = Math.max(0, ((gemini - vdr) / gemini) * 100);
    const redVsOai = Math.max(0, ((openai - vdr) / openai) * 100);
    const redVsClaude = Math.max(0, ((claude - vdr) / claude) * 100);

    if (reductionOut) {
      reductionOut.textContent = `${redVsGemini.toFixed(1)}% vs Gemini · ${redVsOai.toFixed(1)}% vs OpenAI · ${redVsClaude.toFixed(1)}% vs Claude`;
    }
    if (savedOut) {
      const estSavedDollars = ((claude - vdr) / 1_000_000) * 3.0;
      savedOut.textContent = `~$${estSavedDollars.toFixed(2)} saved per pass (at $3/1M input tok)`;
    }
  }

  if (slider) {
    slider.addEventListener("input", () => {
      const sec = sliderToSeconds(slider.value);
      updateCalculator(sec);
      presetBtns.forEach((b) => {
        b.classList.toggle("active", Math.abs(Number(b.dataset.sec) - sec) < 2);
      });
    });

    presetBtns.forEach((btn) => {
      btn.addEventListener("click", () => {
        const sec = Number(btn.dataset.sec);
        slider.value = secondsToSlider(sec);
        updateCalculator(sec);
        presetBtns.forEach((b) => b.classList.toggle("active", b === btn));
      });
    });

    // Initialize at 70m 19s (Central Park Road Race case #9)
    slider.value = secondsToSlider(4219);
    updateCalculator(4219);
  }

  // 4. Quickstart tabs
  const tabBtns = Array.from(document.querySelectorAll(".tab-btn"));
  const tabPanels = Array.from(document.querySelectorAll(".tab-panel"));

  tabBtns.forEach((btn) => {
    btn.addEventListener("click", () => {
      const target = btn.getAttribute("data-tab");
      tabBtns.forEach((b) => b.classList.toggle("active", b === btn));
      tabPanels.forEach((p) => p.classList.toggle("active", p.id === `tab-${target}`));
    });
  });

  // 5. Expand / collapse full 12-video benchmark table
  const toggleBtn = document.getElementById("toggle-all-videos");
  const benchWrap = document.getElementById("bench-table-wrap");
  if (toggleBtn && benchWrap) {
    toggleBtn.addEventListener("click", () => {
      const expanded = benchWrap.classList.toggle("expanded");
      toggleBtn.textContent = expanded ? "Show Featured 6 Videos" : "Show All 12 Benchmark Videos";
    });
  }
})();
