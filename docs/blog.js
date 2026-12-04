/**
 * Typing Time Speculation — Scholarly Research Article Controller
 * ===============================================================
 * Zero-dependency vanilla ES6+ script for the light-only editorial article:
 *   1. rAF-throttled hairline reading progress & desktop margin TOC spy
 *   2. Quiet underline-tab switcher for Table 6 (RTX 5090 / 16 GB / Dual-GPU)
 *   3. Quiet bucket filter for Table 7 (Design-Space Triage)
 *   4. BibTeX / APA / Plain citation switcher + defensive clipboard copy
 *   5. White-backdrop click-to-zoom spring lightbox across all 8 figures
 *
 * Every benchmark figure in HARDWARE_TIERS matches paper/tables_pub/tab_pub_final_all.tex
 * and paper/tables/final_numbers.tex verbatim.
 */

(function () {
  "use strict";

  /* ------------------------------------------------------------------------
     1. Verified Cross-Hardware Benchmark Dataset (Table 6, verbatim)
     ------------------------------------------------------------------------ */
  const HARDWARE_TIERS = {
    h1: {
      summary:
        "<strong>RTX 5090 (32 GB, H1; ~192 experts/layer, 128 placed; <em>n</em> = 104 paired turns/row):</strong> Lookup + Prediction++ cuts median TTFT 412 &rarr; 114 ms (p90 1,566 &rarr; 251 ms) and lifts opening decode 165.6 &rarr; 288.2 tok/s (+74%, 92% VRAM hit; 298.9 tok/s when rehearsal finishes) at 643 J/turn less energy than list-based Prediction (59 tok / 0.6 s vs. 194 tok / 3.4 s GPU).",
      footnote:
        "Every non-baseline row includes Read-ahead (S1). Bold marks the best value per column. Check pass rates remain flat (172-179 / 180).",
      rows: [
        { cfg: "Baseline (B0)", ttft: "412", p90: "1,566", open: "165.6", hit: "72%", later: "202.7", every: "196.3", turn: "5.05", energy: "1,443", checks: "175/180" },
        { cfg: "Read-ahead (S1)", ttft: "191", p90: "333", open: "161.2", hit: "74%", later: "203.9", every: "196.3", turn: "4.74", energy: "1,790", checks: "172/180" },
        { cfg: "Read-ahead + lookup", ttft: "146", p90: "281", open: "195.7", hit: "85%", later: "201.6", every: "200.7", turn: "4.51", energy: "1,819", checks: "172/180" },
        { cfg: "Read-ahead + prediction", ttft: "117", p90: "222", open: "202.7", hit: "84%", later: "204.8", every: "204.5", turn: "4.54", energy: "2,517", checks: "179/180" },
        { cfg: "Read-ahead + Prediction++", ttft: "119", p90: "272", open: "232.1", hit: "86%", later: "209.4", every: "212.3", turn: "4.51", energy: "1,992", checks: "177/180", bestCols: ["later", "every"] },
        { cfg: "Read-ahead + lookup + prediction", ttft: "107", p90: "174", open: "257.8", hit: "90%", later: "197.6", every: "204.2", turn: "4.23", energy: "2,698", checks: "175/180", bestCols: ["ttft", "p90"] },
        { cfg: "Read-ahead + lookup + Prediction++", ttft: "114", p90: "251", open: "288.2", hit: "92%", later: "203.8", every: "211.9", turn: "4.43", energy: "2,055", checks: "173/180", highlight: true, bestCols: ["open", "hit"] }
      ]
    },
    small: {
      summary:
        "<strong>RTX 5060 Ti (16 GB standalone; ~69 experts/layer, 46 placed; <em>n</em> = 106 paired turns/row):</strong> After lifting the cold-slot eviction guard for <em>C</em> &lt; 128, Lookup + Prediction++ cuts median TTFT 675 &rarr; 274 ms (p90 4,150 &rarr; 469 ms, 8.8&times;) and boosts opening decode 70.5 &rarr; 94.0 tok/s (+33%, 40% &rarr; 69% hit), while slightly taxing post-tool replies (79.0 &rarr; 74.0 tok/s; length-controlled 78.3 &rarr; 73.9 tok/s).",
      footnote:
        "Host driver pinned-memory cliff at 57.4-58.0 GiB caps pinned RAM at 50 GiB (+ ~5 GiB via OS page cache). Check pass rates: 182-188 / 190.",
      rows: [
        { cfg: "Baseline (B0)", ttft: "675", p90: "4,150", open: "70.5", hit: "40%", later: "79.0", every: "77.6", turn: "11.97", energy: "1,012", checks: "184/190", bestCols: ["every"] },
        { cfg: "Read-ahead (S1)", ttft: "363", p90: "512", open: "69.0", hit: "41%", later: "79.1", every: "77.5", turn: "11.58", energy: "1,165", checks: "182/190", bestCols: ["later"] },
        { cfg: "Read-ahead + lookup", ttft: "324", p90: "473", open: "74.9", hit: "59%", later: "75.5", every: "75.4", turn: "10.93", energy: "1,131", checks: "188/190" },
        { cfg: "Read-ahead + lookup + prediction", ttft: "325", p90: "517", open: "82.5", hit: "62%", later: "76.1", every: "77.0", turn: "10.94", energy: "1,652", checks: "184/190" },
        { cfg: "Read-ahead + lookup + Prediction++", ttft: "274", p90: "469", open: "94.0", hit: "69%", later: "74.0", every: "76.1", turn: "10.90", energy: "1,271", checks: "185/190", highlight: true, bestCols: ["ttft", "p90", "open", "hit"] }
      ]
    },
    pair: {
      summary:
        "<strong>Dual-GPU Peer H2 (RTX 5090 + RTX 5060 Ti; <em>n</em> = 110 paired turns/row):</strong> Moving overflow experts to peer VRAM lifts unassisted every-reply decode 196.3 &rarr; 343.0 tok/s, surpassing every single-card software stack. Lookup + Prediction++ still stacks cleanly: TTFT 356 &rarr; 115 ms and opening decode 287.3 &rarr; 396.9 tok/s (423.4 tok/s and 97% hit when rehearsal completes).",
      footnote:
        "On Dual-GPU, VRAM share counts lookups not already served by the peer card. Length-controlled post-tool delta (349.7 vs. 339.0 tok/s) sits within baseline repetition spread (348.0 vs. 338.2).",
      rows: [
        { cfg: "Baseline (B0)", ttft: "356", p90: "2,068", open: "287.3", hit: "90%", later: "353.8", every: "343.0", turn: "4.03", energy: "1,600", checks: "181/188", bestCols: ["later"] },
        { cfg: "Read-ahead + lookup", ttft: "185", p90: "297", open: "318.4", hit: "94%", later: "340.8", every: "337.6", turn: "3.36", energy: "2,015", checks: "186/188" },
        { cfg: "Read-ahead + lookup + Prediction++", ttft: "115", p90: "274", open: "396.9", hit: "97%", later: "341.0", every: "347.3", turn: "3.39", energy: "2,290", checks: "183/188", highlight: true, bestCols: ["ttft", "p90", "open", "hit", "every"] }
      ]
    }
  };

  /* ------------------------------------------------------------------------
     2. Citation Templates (Synced 100% with CITATION.cff)
     ------------------------------------------------------------------------ */
  const CITATIONS = {
    bibtex: `@techreport{hinton2026typing,
  author       = {Hinton, III, Donald Everett},
  title        = {Typing Time Speculation: Why Wait for Enter on a Local Inference Box?},
  year         = {2026},
  month        = dec,
  url          = {https://github.com/Kemerd/typing-time-speculation/blob/main/paper/main.pdf},
  note         = {Technical paper and reproducible benchmark harness (code: MIT; paper: CC-BY-4.0). Repository: https://github.com/Kemerd/typing-time-speculation}
}`,
    apa: `Hinton, D. E., III. (2026). Typing Time Speculation: Why Wait for Enter on a Local Inference Box? GitHub. https://github.com/Kemerd/typing-time-speculation/blob/main/paper/main.pdf`,
    plain: `Donald Everett Hinton III. "Typing Time Speculation: Why Wait for Enter on a Local Inference Box?" December 2026. Paper PDF: https://github.com/Kemerd/typing-time-speculation/blob/main/paper/main.pdf | Code & Data: https://github.com/Kemerd/typing-time-speculation`
  };

  /* ------------------------------------------------------------------------
     3. Defensive Clipboard & HTML Escaping Helpers
     ------------------------------------------------------------------------ */
  function escapeHtml(str) {
    return String(str)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  async function copyTextSafe(text) {
    if (!text) return false;
    try {
      if (navigator.clipboard && window.isSecureContext) {
        await navigator.clipboard.writeText(text);
        return true;
      }
    } catch (_err) {
      /* Fallback below handles file:// or non-secure contexts */
    }

    try {
      const ta = document.createElement("textarea");
      ta.value = text;
      ta.setAttribute("readonly", "");
      ta.style.position = "fixed";
      ta.style.top = "-9999px";
      document.body.appendChild(ta);
      ta.select();
      const ok = document.execCommand("copy");
      document.body.removeChild(ta);
      return ok;
    } catch (_err) {
      return false;
    }
  }

  function flashButtonLabel(btn, copiedText) {
    if (!btn) return;
    const original = btn.getAttribute("data-default-label") || btn.textContent;
    btn.setAttribute("data-default-label", original);
    btn.classList.add("is-copied");
    btn.textContent = copiedText;
    window.setTimeout(function () {
      btn.classList.remove("is-copied");
      btn.textContent = original;
    }, 1800);
  }

  /* ------------------------------------------------------------------------
     4. Hairline Reading Progress & Margin TOC Active Spy
     ------------------------------------------------------------------------ */
  function initProgressAndToc() {
    const fill = document.getElementById("reading-progress-fill");
    const tocLinks = Array.from(document.querySelectorAll(".margin-toc a[href^='#']"));
    const targets = tocLinks
      .map(function (link) {
        const id = link.getAttribute("href").slice(1);
        const el = document.getElementById(id);
        return el ? { link: link, el: el } : null;
      })
      .filter(Boolean);

    let ticking = false;

    function update() {
      ticking = false;
      const docEl = document.documentElement;
      const scrollTop = window.scrollY || docEl.scrollTop || 0;
      const maxScroll = Math.max(1, docEl.scrollHeight - window.innerHeight);
      const ratio = Math.min(1, Math.max(0, scrollTop / maxScroll));

      if (fill) {
        fill.style.transform = "scaleX(" + ratio.toFixed(4) + ")";
      }

      if (targets.length > 0) {
        const probeY = scrollTop + 120;
        let activeIdx = 0;
        for (let i = 0; i < targets.length; i++) {
          if (targets[i].el.offsetTop <= probeY) {
            activeIdx = i;
          }
        }
        targets.forEach(function (item, idx) {
          item.link.classList.toggle("is-active", idx === activeIdx);
        });
      }
    }

    function requestUpdate() {
      if (!ticking) {
        ticking = true;
        window.requestAnimationFrame(update);
      }
    }

    window.addEventListener("scroll", requestUpdate, { passive: true });
    window.addEventListener("resize", requestUpdate, { passive: true });
    update();
  }

  /* ------------------------------------------------------------------------
     5. Table 6 Cross-Hardware Tier Switcher
     ------------------------------------------------------------------------ */
  function initHardwareTabs() {
    const buttons = Array.from(document.querySelectorAll("[data-tier-btn]"));
    const summaryEl = document.getElementById("tier-summary-line");
    const tbodyEl = document.getElementById("tier-tbody");
    const footnoteEl = document.getElementById("tier-footnote");

    if (!buttons.length || !tbodyEl) return;

    function renderTier(tierKey) {
      const data = HARDWARE_TIERS[tierKey];
      if (!data) return;

      buttons.forEach(function (btn) {
        btn.setAttribute(
          "aria-selected",
          btn.getAttribute("data-tier-btn") === tierKey ? "true" : "false"
        );
      });

      if (summaryEl) summaryEl.innerHTML = data.summary;
      if (footnoteEl) footnoteEl.textContent = data.footnote;

      const cols = ["ttft", "p90", "open", "hit", "later", "every", "turn", "energy", "checks"];
      tbodyEl.innerHTML = data.rows
        .map(function (row) {
          const rowCls = row.highlight ? ' class="row-emphasis"' : "";
          const bestSet = new Set(row.bestCols || []);
          const cells = cols
            .map(function (col) {
              const cls = bestSet.has(col) ? "num best" : "num";
              return '<td class="' + cls + '">' + escapeHtml(row[col]) + "</td>";
            })
            .join("");
          return "<tr" + rowCls + "><td>" + escapeHtml(row.cfg) + "</td>" + cells + "</tr>";
        })
        .join("");
    }

    buttons.forEach(function (btn) {
      btn.addEventListener("click", function () {
        renderTier(btn.getAttribute("data-tier-btn"));
      });
    });

    renderTier("h1");
  }

  /* ------------------------------------------------------------------------
     6. Table 7 Design-Space Triage Bucket Filter
     ------------------------------------------------------------------------ */
  function initTriageFilter() {
    const buttons = Array.from(document.querySelectorAll("[data-triage-filter]"));
    const rows = Array.from(document.querySelectorAll("[data-triage-bucket]"));
    if (!buttons.length || !rows.length) return;

    function applyFilter(bucket) {
      buttons.forEach(function (btn) {
        btn.setAttribute(
          "aria-pressed",
          btn.getAttribute("data-triage-filter") === bucket ? "true" : "false"
        );
      });

      rows.forEach(function (row) {
        const rowBucket = row.getAttribute("data-triage-bucket");
        const visible = bucket === "all" || rowBucket === bucket;
        row.classList.toggle("is-hidden", !visible);
      });
    }

    buttons.forEach(function (btn) {
      btn.addEventListener("click", function () {
        applyFilter(btn.getAttribute("data-triage-filter"));
      });
    });
  }

  /* ------------------------------------------------------------------------
     7. Citation Format Switcher & One-Click Copy
     ------------------------------------------------------------------------ */
  function initCitations() {
    const tabBtns = Array.from(document.querySelectorAll("[data-cite-tab]"));
    const preEl = document.getElementById("cite-pre");
    const copyBtn = document.getElementById("copy-cite-btn");
    const headerBibBtn = document.getElementById("header-copy-bibtex");
    let currentFormat = "bibtex";

    function selectFormat(fmt) {
      if (!CITATIONS[fmt] || !preEl) return;
      currentFormat = fmt;
      preEl.textContent = CITATIONS[fmt];
      preEl.classList.toggle("is-wrapped", fmt !== "bibtex");

      tabBtns.forEach(function (btn) {
        btn.setAttribute(
          "aria-selected",
          btn.getAttribute("data-cite-tab") === fmt ? "true" : "false"
        );
      });
    }

    tabBtns.forEach(function (btn) {
      btn.addEventListener("click", function () {
        selectFormat(btn.getAttribute("data-cite-tab"));
      });
    });

    if (copyBtn) {
      copyBtn.addEventListener("click", async function () {
        const ok = await copyTextSafe(CITATIONS[currentFormat]);
        if (ok) {
          flashButtonLabel(copyBtn, "Copied \u2713");
        }
      });
    }

    if (headerBibBtn) {
      headerBibBtn.addEventListener("click", async function () {
        const ok = await copyTextSafe(CITATIONS.bibtex);
        if (ok) {
          flashButtonLabel(headerBibBtn, "BibTeX Copied \u2713");
        }
      });
    }

    selectFormat("bibtex");
  }

  /* ------------------------------------------------------------------------
     8. White-Backdrop Spring Lightbox Gallery Across All 8 Figures
     ------------------------------------------------------------------------ */
  function initLightbox() {
    const lightbox = document.getElementById("lightbox");
    const imgEl = document.getElementById("lightbox-img");
    const capEl = document.getElementById("lightbox-caption");
    const counterEl = document.getElementById("lightbox-counter");
    const prevBtn = document.getElementById("lightbox-prev");
    const nextBtn = document.getElementById("lightbox-next");
    const closeBtn = document.getElementById("lightbox-close");
    const triggers = Array.from(document.querySelectorAll(".figure-trigger[data-figure-index]"));

    if (!lightbox || !imgEl || !triggers.length) return;

    const slides = triggers.map(function (trigger) {
      const img = trigger.querySelector("img");
      const fig = trigger.closest("figure");
      const cap = fig ? fig.querySelector("figcaption") : null;
      return {
        src: img ? img.getAttribute("src") : "",
        alt: img ? img.getAttribute("alt") : "",
        captionHtml: cap ? cap.innerHTML : ""
      };
    });

    let activeIndex = -1;
    let lastFocused = null;

    function showSlide(index) {
      const wrapped = ((index % slides.length) + slides.length) % slides.length;
      activeIndex = wrapped;
      const slide = slides[wrapped];
      imgEl.setAttribute("src", slide.src);
      imgEl.setAttribute("alt", slide.alt);
      if (capEl) capEl.innerHTML = slide.captionHtml;
      if (counterEl) {
        counterEl.textContent = "Figure " + (wrapped + 1) + " of " + slides.length;
      }
    }

    function openLightbox(index) {
      lastFocused = document.activeElement;
      showSlide(index);
      lightbox.classList.add("is-open");
      lightbox.setAttribute("aria-hidden", "false");
      document.body.style.overflow = "hidden";
      if (closeBtn) closeBtn.focus();
    }

    function closeLightbox() {
      lightbox.classList.remove("is-open");
      lightbox.setAttribute("aria-hidden", "true");
      document.body.style.overflow = "";
      activeIndex = -1;
      if (lastFocused && typeof lastFocused.focus === "function") {
        lastFocused.focus();
      }
    }

    triggers.forEach(function (trigger, idx) {
      trigger.addEventListener("click", function () {
        openLightbox(idx);
      });
    });

    if (prevBtn) {
      prevBtn.addEventListener("click", function () {
        showSlide(activeIndex - 1);
      });
    }
    if (nextBtn) {
      nextBtn.addEventListener("click", function () {
        showSlide(activeIndex + 1);
      });
    }
    if (closeBtn) {
      closeBtn.addEventListener("click", closeLightbox);
    }

    lightbox.addEventListener("click", function (ev) {
      if (ev.target === lightbox) {
        closeLightbox();
      }
    });

    document.addEventListener("keydown", function (ev) {
      if (!lightbox.classList.contains("is-open")) return;
      if (ev.key === "Escape") {
        closeLightbox();
      } else if (ev.key === "ArrowLeft") {
        showSlide(activeIndex - 1);
      } else if (ev.key === "ArrowRight") {
        showSlide(activeIndex + 1);
      }
    });
  }

  /* ------------------------------------------------------------------------
     9. Initialize Article Behaviors
     ------------------------------------------------------------------------ */
  document.addEventListener("DOMContentLoaded", function () {
    initProgressAndToc();
    initHardwareTabs();
    initTriageFilter();
    initCitations();
    initLightbox();
  });
})();
