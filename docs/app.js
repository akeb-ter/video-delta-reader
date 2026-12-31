/* Video Delta Reader (vdr) — GitHub Pages interactivity + GSAP Precision Mechanical motion */
(function () {
  "use strict";

  const reducedMotion = window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  const hasGsap = typeof window.gsap !== "undefined";
  const hasScrollTrigger = hasGsap && typeof window.ScrollTrigger !== "undefined";
  const animate = hasGsap && !reducedMotion;

  if (hasScrollTrigger) {
    window.gsap.registerPlugin(window.ScrollTrigger);
  }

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
      if (animate) {
        window.gsap.fromTo(btn, { scale: 0.96 }, { scale: 1, duration: 0.25, ease: "expo.out" });
      }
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

  const calcState = {
    claude: 0,
    openai: 0,
    gemini: 0,
    vdr: 0,
    dollars: 0,
  };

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
    return Math.round(620 + Math.pow(sec, 0.52) * 65);
  }

  function renderCalcNumbers(c, o, g, v, d) {
    const setText = (id, val) => {
      const el = document.getElementById(id);
      if (el) el.textContent = `${Math.round(val).toLocaleString()} tok`;
    };
    setText("val-claude", c);
    setText("val-openai", o);
    setText("val-gemini", g);
    setText("val-vdr", v);
    if (savedOut) {
      savedOut.textContent = `~$${d.toFixed(2)} saved per pass (at $3/1M input tok)`;
    }
  }

  function updateCalculator(sec, instant) {
    const claude = Math.round(sec * 1560);
    const openai = Math.round(sec * 1105);
    const gemini = Math.round(sec * 295);
    const vdr = estimateVdrTokens(sec);
    const estSavedDollars = ((claude - vdr) / 1_000_000) * 3.0;

    if (durationOut) durationOut.textContent = fmtDuration(sec);

    const setBar = (idPrefix, val) => {
      const pct = Math.min(100, (val / claude) * 100);
      const fill = document.getElementById(`bar-${idPrefix}`);
      if (fill) {
        if (animate && !instant) {
          window.gsap.to(fill, {
            width: `${pct.toFixed(2)}%`,
            duration: 0.36,
            ease: "expo.out",
            overwrite: "auto",
          });
        } else {
          fill.style.width = `${pct.toFixed(2)}%`;
        }
      }
    };

    setBar("claude", claude);
    setBar("openai", openai);
    setBar("gemini", gemini);
    setBar("vdr", vdr);

    if (animate && !instant) {
      window.gsap.to(calcState, {
        claude,
        openai,
        gemini,
        vdr,
        dollars: estSavedDollars,
        duration: 0.36,
        ease: "expo.out",
        overwrite: "auto",
        onUpdate: () =>
          renderCalcNumbers(
            calcState.claude,
            calcState.openai,
            calcState.gemini,
            calcState.vdr,
            calcState.dollars
          ),
      });
    } else {
      calcState.claude = claude;
      calcState.openai = openai;
      calcState.gemini = gemini;
      calcState.vdr = vdr;
      calcState.dollars = estSavedDollars;
      renderCalcNumbers(claude, openai, gemini, vdr, estSavedDollars);
    }

    const redVsGemini = Math.max(0, ((gemini - vdr) / gemini) * 100);
    const redVsOai = Math.max(0, ((openai - vdr) / openai) * 100);
    const redVsClaude = Math.max(0, ((claude - vdr) / claude) * 100);

    if (reductionOut) {
      reductionOut.textContent = `${redVsGemini.toFixed(1)}% vs Gemini · ${redVsOai.toFixed(1)}% vs OpenAI · ${redVsClaude.toFixed(1)}% vs Claude`;
    }
  }

  if (slider) {
    slider.addEventListener("input", () => {
      const sec = sliderToSeconds(slider.value);
      updateCalculator(sec, false);
      presetBtns.forEach((b) => {
        b.classList.toggle("active", Math.abs(Number(b.dataset.sec) - sec) < 2);
      });
    });

    presetBtns.forEach((btn) => {
      btn.addEventListener("click", () => {
        const sec = Number(btn.dataset.sec);
        const targetVal = secondsToSlider(sec);
        if (animate) {
          window.gsap.to(slider, {
            value: targetVal,
            duration: 0.35,
            ease: "expo.out",
            overwrite: "auto",
          });
        } else {
          slider.value = targetVal;
        }
        updateCalculator(sec, false);
        presetBtns.forEach((b) => b.classList.toggle("active", b === btn));
      });
    });

    slider.value = secondsToSlider(4219);
    updateCalculator(4219, true);
  }

  // 4. Quickstart tabs with smooth sliding indicator + panel reveal
  const tabsWrap = document.querySelector(".tabs");
  const tabIndicator = document.getElementById("tab-indicator");
  const tabBtns = Array.from(document.querySelectorAll(".tab-btn"));
  const tabPanels = Array.from(document.querySelectorAll(".tab-panel"));

  function moveTabIndicator(activeBtn) {
    if (!tabsWrap || !tabIndicator || !activeBtn) return;
    tabsWrap.classList.add("has-indicator");
    const left = activeBtn.offsetLeft;
    const width = activeBtn.offsetWidth;
    tabIndicator.style.width = `${width}px`;
    tabIndicator.style.transform = `translate3d(${left}px, ${activeBtn.offsetTop}px, 0)`;
    tabIndicator.style.opacity = "1";
  }

  if (tabBtns.length) {
    const initialActive = tabBtns.find((b) => b.classList.contains("active")) || tabBtns[0];
    requestAnimationFrame(() => moveTabIndicator(initialActive));
    window.addEventListener("resize", () => {
      const current = tabBtns.find((b) => b.classList.contains("active"));
      moveTabIndicator(current);
    });

    tabBtns.forEach((btn) => {
      btn.addEventListener("click", () => {
        const target = btn.getAttribute("data-tab");
        tabBtns.forEach((b) => b.classList.toggle("active", b === btn));
        moveTabIndicator(btn);
        tabPanels.forEach((p) => {
          const isMatch = p.id === `tab-${target}`;
          p.classList.toggle("active", isMatch);
          if (isMatch && animate) {
            window.gsap.fromTo(
              p,
              { opacity: 0, y: 10 },
              { opacity: 1, y: 0, duration: 0.34, ease: "expo.out", clearProps: "transform" }
            );
          }
        });
      });
    });
  }

  // 5. Expand / collapse full 12-video benchmark table with staggered row reveal
  const toggleBtn = document.getElementById("toggle-all-videos");
  const benchWrap = document.getElementById("bench-table-wrap");
  if (toggleBtn && benchWrap) {
    toggleBtn.addEventListener("click", () => {
      const expanded = benchWrap.classList.toggle("expanded");
      toggleBtn.textContent = expanded ? "Show Featured 6 Videos" : "Show All 12 Benchmark Videos";
      if (expanded && animate) {
        const extras = benchWrap.querySelectorAll("tr.extra-row");
        window.gsap.fromTo(
          extras,
          { opacity: 0, x: -10 },
          { opacity: 1, x: 0, duration: 0.32, stagger: 0.035, ease: "expo.out", clearProps: "transform" }
        );
      }
      if (hasScrollTrigger) {
        setTimeout(() => window.ScrollTrigger.refresh(), 60);
      }
    });
  }

  // 6. GSAP Precision Mechanical Choreography (strictly gated on CDN load & reduced-motion)
  if (!animate) return;

  const gsap = window.gsap;

  // Scroll progress hairline
  const progressBar = document.getElementById("scroll-progress");
  if (progressBar && hasScrollTrigger) {
    gsap.to(progressBar, {
      scaleX: 1,
      ease: "none",
      scrollTrigger: {
        trigger: document.documentElement,
        start: "top top",
        end: "bottom bottom",
        scrub: 0.12,
      },
    });
  }

  // Hero entrance timeline
  const heroTl = gsap.timeline({ defaults: { ease: "expo.out" } });
  heroTl
    .from(".hero .eyebrow", { scaleX: 0, opacity: 0, duration: 0.55, clearProps: "transform" })
    .from(
      ".hero-line-inner",
      { yPercent: 112, duration: 0.65, stagger: 0.08, clearProps: "transform" },
      "-=0.35"
    )
    .from(
      ".slab-red",
      { clipPath: "inset(0 100% 0 0)", duration: 0.5, ease: "expo.out", clearProps: "clipPath" },
      "-=0.45"
    )
    .from(
      ".hero-sub, .hero-actions > *",
      { y: 16, opacity: 0, duration: 0.5, stagger: 0.06, clearProps: "transform" },
      "-=0.38"
    )
    .from(
      ".hero-stat-card",
      { y: 20, opacity: 0, duration: 0.55, clearProps: "transform" },
      "-=0.5"
    )
    .from(
      ".dot-cell",
      {
        scale: 0,
        opacity: 0,
        duration: 0.35,
        stagger: { amount: 0.45, grid: [10, 10], from: "start" },
        ease: "expo.out",
        clearProps: "transform",
      },
      "-=0.42"
    );

  // Hero 98.46% count-up
  const heroMetric = document.getElementById("hero-metric");
  if (heroMetric) {
    const metricObj = { val: 0 };
    heroTl.to(
      metricObj,
      {
        val: 98.46,
        duration: 0.95,
        ease: "expo.out",
        onUpdate: () => {
          heroMetric.textContent = `${metricObj.val.toFixed(2)}%`;
        },
      },
      "-=0.55"
    );
  }

  heroTl.from(
    ".stat-cell",
    { y: 14, opacity: 0, duration: 0.42, stagger: 0.055, clearProps: "transform" },
    "-=0.7"
  );

  // ScrollTrigger reveals for sections below the fold
  if (!hasScrollTrigger) return;

  // Eyebrow rule sweeps + section headings
  gsap.utils.toArray("main section:not(.hero)").forEach((section) => {
    const eyebrow = section.querySelector(".eyebrow");
    const heading = section.querySelector("h2");
    const sub = section.querySelector(".section-sub");

    const tl = gsap.timeline({
      scrollTrigger: {
        trigger: section,
        start: "top 86%",
        once: true,
      },
      defaults: { ease: "expo.out" },
    });

    if (eyebrow) {
      tl.from(eyebrow, { opacity: 0, x: -16, duration: 0.45, clearProps: "transform" });
    }
    if (heading) {
      tl.from(heading, { opacity: 0, y: 20, duration: 0.55, clearProps: "transform" }, "-=0.3");
    }
    if (sub) {
      tl.from(sub, { opacity: 0, y: 14, duration: 0.45, clearProps: "transform" }, "-=0.35");
    }
  });

  // Demo monitor reveal
  const monitor = document.querySelector(".monitor-frame");
  if (monitor) {
    gsap.from(monitor, {
      opacity: 0,
      y: 26,
      duration: 0.7,
      ease: "expo.out",
      clearProps: "transform",
      scrollTrigger: { trigger: monitor, start: "top 88%", once: true },
    });
  }

  // Calculator panel reveal
  const calcPanel = document.querySelector(".calc-panel");
  if (calcPanel) {
    gsap.from(calcPanel, {
      opacity: 0,
      y: 22,
      duration: 0.6,
      ease: "expo.out",
      clearProps: "transform",
      scrollTrigger: { trigger: calcPanel, start: "top 88%", once: true },
    });
  }

  // Visual proof cards
  gsap.utils.toArray(".proof-card").forEach((card) => {
    gsap.from(card, {
      opacity: 0,
      y: 28,
      duration: 0.65,
      ease: "expo.out",
      clearProps: "transform",
      scrollTrigger: { trigger: card, start: "top 88%", once: true },
    });
  });

  // Architecture frame + staggered 6-card use-case grid
  const archFrame = document.querySelector(".arch-frame");
  if (archFrame) {
    gsap.from(archFrame, {
      opacity: 0,
      y: 22,
      duration: 0.6,
      ease: "expo.out",
      clearProps: "transform",
      scrollTrigger: { trigger: archFrame, start: "top 88%", once: true },
    });
  }

  const ucCards = gsap.utils.toArray(".uc-card");
  if (ucCards.length) {
    gsap.from(ucCards, {
      opacity: 0,
      y: 20,
      duration: 0.5,
      stagger: 0.06,
      ease: "expo.out",
      clearProps: "transform",
      scrollTrigger: { trigger: ".use-cases-grid", start: "top 86%", once: true },
    });
  }

  // Quickstart + CTA band reveal
  const ctaBand = document.querySelector(".cta-band");
  if (ctaBand) {
    gsap.from(ctaBand, {
      opacity: 0,
      y: 24,
      duration: 0.65,
      ease: "expo.out",
      clearProps: "transform",
      scrollTrigger: { trigger: ctaBand, start: "top 88%", once: true },
    });
  }

  // Desktop-only subtle scrubbed parallax on hero & proof frames
  const mm = gsap.matchMedia();
  mm.add("(min-width: 901px)", () => {
    if (monitor) {
      gsap.to(monitor, {
        y: -18,
        ease: "none",
        scrollTrigger: {
          trigger: "#demo",
          start: "top bottom",
          end: "bottom top",
          scrub: 0.5,
        },
      });
    }

    gsap.utils.toArray(".proof-img").forEach((img) => {
      gsap.fromTo(
        img,
        { y: 12 },
        {
          y: -12,
          ease: "none",
          scrollTrigger: {
            trigger: img.closest(".proof-card") || img,
            start: "top bottom",
            end: "bottom top",
            scrub: 0.45,
          },
        }
      );
    });
  });
})();
