/* Isometric Metal scenes for the three Nuemac Turbo ideas.
   Conceptual illustrations. The captions name the measured result. */
(() => {
  const roots = [...document.querySelectorAll("[data-compute-scene]")];
  if (!roots.length) return;

  const point = (u, v, z = 0) => [300 + (u - v) * 36, 86 + (u + v) * 20 - z];
  const pathOf = (points) => points.map((p, i) => `${i ? "L" : "M"}${p[0].toFixed(1)} ${p[1].toFixed(1)}`).join(" ");
  const diamond = (x, y, w, h) => `${x},${y - h / 2} ${x + w / 2},${y} ${x},${y + h / 2} ${x - w / 2},${y}`;

  const plate = (x, y, w, h, d, label = "", bright = false) => `
    <g>
      <polygon points="${x - w / 2},${y} ${x},${y + h / 2} ${x},${y + h / 2 + d} ${x - w / 2},${y + d}" fill="#121816" stroke="#24302a" stroke-width="0.8"/>
      <polygon points="${x + w / 2},${y} ${x},${y + h / 2} ${x},${y + h / 2 + d} ${x + w / 2},${y + d}" fill="#0b0f0d" stroke="#24302a" stroke-width="0.8"/>
      <polygon points="${diamond(x, y, w, h)}" fill="${bright ? "url(#nm-metal-hot)" : "url(#nm-metal)"}" stroke="${bright ? "#2dff6a" : "#3d5248"}" stroke-width="1"/>
      <polygon points="${diamond(x, y, w - 22, h - 12)}" fill="#101614" stroke="#2c4036" stroke-width="0.7"/>
      <polygon points="${diamond(x, y, w - 46, h - 26)}" fill="${bright ? "#12321c" : "#18241e"}" stroke="${bright ? "#2dff6a" : "#4e6a5c"}" stroke-opacity="${bright ? 0.9 : 0.45}" stroke-width="0.8"/>
      ${label ? `<text x="${x}" y="${y + 4}" text-anchor="middle" class="${bright ? "scene-label-green" : "scene-label-bright"}">${label}</text>` : ""}
    </g>`;

  const wire = (points, cls = "scene-wire") => `<path d="${pathOf(points)}" class="${cls}"/>`;
  const token = (points, duration, delay, green = false) => `
    <g>
      <path d="M0 -4.4 L7.2 0 L0 4.4 L-7.2 0 Z" fill="${green ? "#2dff6a" : "#e7eeea"}">
        <animateMotion dur="${duration}s" begin="-${delay}s" repeatCount="indefinite" path="${pathOf(points)}" calcMode="linear"/>
      </path>
    </g>`;
  const label = (x, y, text, anchor = "start", cls = "scene-label") =>
    `<text x="${x}" y="${y}" text-anchor="${anchor}" class="${cls}">${text}</text>`;

  let grid = "";
  for (let n = -1; n <= 8; n++) {
    grid += `<path d="${pathOf([point(n, -1), point(n, 7)])} ${pathOf([point(-1, n), point(7, n)])}" stroke="#9db5a6" stroke-opacity="0.06" stroke-width="0.7"/>`;
  }

  const kvPaths = [0.6, 2.1, 3.6].map((v) => [point(-0.6, 4.2), point(0.2, 4.2), point(0.2, v), point(3.6, v)]);
  const kvOut = [point(5.3, 2.2), point(6.3, 2.8), point(7.3, 2.1)];
  const kv = `
    <g class="scene-layer is-active" data-scene-layer="kv">
      ${grid}
      ${kvPaths.map((p) => wire(p)).join("")}
      ${wire(kvOut, "scene-wire-green")}
      ${kvPaths.map((p, i) => token(p, 5.2 + i * 0.3, i * 1.6)).join("")}
      ${plate(118, 214, 58, 34, 8)}
      ${label(62, 248, "48 PASSES")}
      ${label(250, 78, "8 READ FULL HISTORY", "start", "scene-label-green")}
      ${plate(392, 168, 168, 96, 14, "K8V4", true)}
      ${label(392, 232, "8-BIT K · 4-BIT V", "middle")}
      ${token(kvOut, 3.4, 0.4, true)}
      ${plate(548, 196, 54, 32, 8)}
      ${label(548, 236, "96K–1M", "middle", "scene-label-green")}
    </g>`;

  const kept = [0, 1, 2, 3, 4].map((i) => {
    const y = 150 - i * 8;
    const hot = i === 0;
    return `<polygon points="${diamond(250, y, 120, 66)}" fill="${hot ? "#143222" : "#121816"}" stroke="${hot ? "#2dff6a" : "#31443b"}" stroke-width="0.8"/>`;
  }).join("");
  const prefixIn = [point(-0.2, 4.4), point(1.1, 3.6), point(2.2, 4.2)];
  const prefixOut = [point(4.4, 2.4), point(5.6, 3.1), point(6.8, 2.3)];
  const prefix = `
    <g class="scene-layer" data-scene-layer="prefix">
      ${grid}
      ${wire([...prefixIn, point(3.2, 3.3)])}
      ${wire(prefixOut, "scene-wire-green")}
      ${plate(96, 214, 56, 32, 8)}
      ${label(48, 252, "32 AGENTS")}
      ${kept}
      ${label(250, 78, "ONE SHARED PREFIX", "middle", "scene-label-green")}
      ${plate(470, 188, 150, 86, 12, "SLAB", true)}
      ${token(prefixIn, 4.8, 0.8)}
      ${token(prefixOut, 4.2, 0.2, true)}
      ${label(470, 248, "STORED ONCE", "middle")}
    </g>`;

  const draftPaths = [1.0, 2.2, 3.4].map((v) => [point(-0.4, 4.6), point(0.4, 4.6), point(0.4, v), point(3.5, v)]);
  const commit = [point(5.2, 2.3), point(6.2, 2.9), point(7.2, 2.2)];
  const draft = `
    <g class="scene-layer" data-scene-layer="draft">
      ${grid}
      ${draftPaths.map((p) => wire(p)).join("")}
      ${wire(commit, "scene-wire-green")}
      ${draftPaths.map((p, i) => token(p, 4.6 + i * 0.25, i * 1.3)).join("")}
      ${plate(150, 118, 70, 40, 8, "DRAFT")}
      ${label(150, 158, "PROPOSE", "middle")}
      ${plate(400, 176, 176, 100, 13, "VERIFY", true)}
      ${token(commit, 3.1, 0.5, true)}
      ${plate(560, 196, 58, 34, 8)}
      ${label(560, 236, "COMMIT", "middle", "scene-label-green")}
    </g>`;

  const defs = `
    <defs>
      <linearGradient id="nm-metal" x1="0" y1="0" x2="1" y2="1">
        <stop stop-color="#24312b"/><stop offset="0.5" stop-color="#121916"/><stop offset="1" stop-color="#1c2822"/>
      </linearGradient>
      <linearGradient id="nm-metal-hot" x1="0" y1="0" x2="1" y2="1">
        <stop stop-color="#1d3a28"/><stop offset="0.55" stop-color="#102018"/><stop offset="1" stop-color="#163024"/>
      </linearGradient>
    </defs>`;

  const captions = {
    kv: ["01  /  K8V4 CACHE", "8 global passes keep history · 40 stay windowed", "Keys stay 8-bit. Values drop to 4-bit. Same top token."],
    prefix: ["02  /  SHARED PREFIX", "System prompt and tools stored once", "Thirty-two agents read one slab instead of thirty-two copies."],
    draft: ["03  /  DFLASH2", "Propose · verify · commit", "Opt-in on the 64 GB Studio. Code, one stream."],
  };

  const markup = (mode) => `
    <span class="scene-index">${captions[mode][0]}</span>
    <svg viewBox="0 0 680 340" role="img">
      ${defs}${kv}${prefix}${draft}
    </svg>
    <div class="scene-caption"><span>${captions[mode][1]}</span><span>Conceptual illustration</span></div>`;

  for (const root of roots) root.innerHTML = markup("kv");

  const reduced = matchMedia("(prefers-reduced-motion: reduce)");

  function motion() {
    for (const root of roots) {
      const svg = root.querySelector("svg");
      if (!svg) continue;
      const stop = reduced.matches || document.hidden || document.documentElement.dataset.motionPaused === "true";
      if (stop) {
        try { svg.pauseAnimations(); } catch (e) { /* older engines */ }
      } else {
        try { svg.unpauseAnimations(); } catch (e) { /* older engines */ }
      }
    }
  }

  window.setNuemacScene = (mode) => {
    if (!captions[mode]) return;
    for (const root of roots) {
      root.querySelector(".scene-index").textContent = captions[mode][0];
      root.querySelector(".scene-caption span").textContent = captions[mode][1];
      root.querySelector("svg").setAttribute("aria-label", captions[mode][2]);
      root.querySelectorAll(".scene-layer").forEach((layer) => {
        layer.classList.toggle("is-active", layer.dataset.sceneLayer === mode);
      });
    }
  };

  document.addEventListener("visibilitychange", motion);
  document.addEventListener("nuemac:motion", motion);
  reduced.addEventListener("change", motion);
  motion();
})();
