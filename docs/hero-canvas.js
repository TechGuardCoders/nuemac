/* Nuemac hero — monochrome silicon lattice with acid-green token flow.
   Decorative. The numbers beside it are the measured ones. */
(() => {
  const canvas = document.getElementById("hero-canvas");
  if (!canvas) return;
  const ctx = canvas.getContext("2d");
  const reduced = matchMedia("(prefers-reduced-motion: reduce)");

  const TIERS = {
    m4: { lanes: 4, speed: 0.55, label: "M4 · 16 GB" },
    pro: { lanes: 6, speed: 0.82, label: "M4 PRO · 24 GB" },
    studio: { lanes: 8, speed: 1.15, label: "M4 MAX · 64 GB" },
  };

  let tierKey = "studio";
  let paused = reduced.matches;
  let raf = 0;
  let width = 0;
  let height = 0;
  let dpr = 1;
  const specks = [];

  function rand(seed) {
    let s = seed % 2147483647;
    if (s <= 0) s += 2147483646;
    return () => (s = (s * 16807) % 2147483647) / 2147483647;
  }

  function layoutSpecks() {
    specks.length = 0;
    const r = rand(2612);
    const count = Math.round((width * height) / 900);
    for (let i = 0; i < count; i++) {
      specks.push({
        x: r(),
        y: r(),
        s: r() > 0.82 ? 1.6 : 1,
        a: 0.04 + r() * 0.08,
        green: r() > 0.93,
      });
    }
  }

  function resize() {
    dpr = Math.min(window.devicePixelRatio || 1, 2);
    const rect = canvas.getBoundingClientRect();
    width = Math.max(1, rect.width);
    height = Math.max(1, rect.height);
    canvas.width = Math.round(width * dpr);
    canvas.height = Math.round(height * dpr);
    layoutSpecks();
    draw(performance.now() / 1000);
  }

  function roundRect(x, y, w, h, radius) {
    ctx.beginPath();
    ctx.moveTo(x + radius, y);
    ctx.arcTo(x + w, y, x + w, y + h, radius);
    ctx.arcTo(x + w, y + h, x, y + h, radius);
    ctx.arcTo(x, y + h, x, y, radius);
    ctx.arcTo(x, y, x + w, y, radius);
    ctx.closePath();
  }

  function drawToken(x, y, size, green, alpha) {
    ctx.save();
    ctx.translate(x, y);
    ctx.globalAlpha = alpha;
    ctx.beginPath();
    ctx.moveTo(0, -size);
    ctx.lineTo(size * 0.72, 0);
    ctx.lineTo(0, size);
    ctx.lineTo(-size * 0.72, 0);
    ctx.closePath();
    ctx.fillStyle = green ? "#2dff6a" : "#e7eeea";
    ctx.fill();
    if (green) {
      ctx.shadowColor = "rgba(45,255,106,0.85)";
      ctx.shadowBlur = 8;
      ctx.fill();
    }
    ctx.restore();
  }

  function draw(time) {
    const tier = TIERS[tierKey] || TIERS.studio;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, width, height);

    const cx = width * 0.5;
    const cy = height * 0.48;

    for (const speck of specks) {
      ctx.globalAlpha = speck.a;
      ctx.fillStyle = speck.green ? "#2dff6a" : "#ffffff";
      ctx.fillRect(speck.x * width, speck.y * height, speck.s, speck.s);
    }
    ctx.globalAlpha = 1;

    ctx.strokeStyle = "rgba(255,255,255,0.045)";
    ctx.lineWidth = 1;
    const grid = 28;
    ctx.beginPath();
    for (let x = (cx % grid); x < width; x += grid) {
      ctx.moveTo(x, 0);
      ctx.lineTo(x, height);
    }
    for (let y = (cy % grid); y < height; y += grid) {
      ctx.moveTo(0, y);
      ctx.lineTo(width, y);
    }
    ctx.stroke();

    const ring = Math.min(width, height) * 0.34;
    for (let i = 0; i < 3; i++) {
      const radius = ring + i * 16;
      const dots = 72 + i * 14;
      for (let d = 0; d < dots; d++) {
        const a = (d / dots) * Math.PI * 2 + time * (0.05 + i * 0.015) * (paused ? 0 : 1);
        const fade = 0.08 + (Math.sin(a * 2 + i) * 0.5 + 0.5) * 0.22;
        const green = (d + i * 9) % 17 === 0;
        ctx.globalAlpha = fade;
        ctx.fillStyle = green ? "#2dff6a" : "#d5ddd8";
        ctx.beginPath();
        ctx.arc(cx + Math.cos(a) * radius, cy + Math.sin(a) * radius * 0.72, green ? 1.7 : 1.15, 0, Math.PI * 2);
        ctx.fill();
      }
    }
    ctx.globalAlpha = 1;

    const dieW = Math.min(168, width * 0.34);
    const dieH = Math.min(112, height * 0.34);
    const dieX = cx - dieW / 2;
    const dieY = cy - dieH / 2;

    ctx.save();
    ctx.shadowColor = "rgba(45,255,106,0.25)";
    ctx.shadowBlur = 24;
    roundRect(dieX, dieY, dieW, dieH, 10);
    ctx.fillStyle = "#101413";
    ctx.fill();
    ctx.shadowBlur = 0;
    ctx.lineWidth = 1.25;
    ctx.strokeStyle = "rgba(45,255,106,0.72)";
    ctx.stroke();
    ctx.restore();

    ctx.strokeStyle = "rgba(45,255,106,0.16)";
    ctx.lineWidth = 1;
    const cells = 4;
    for (let i = 1; i < cells; i++) {
      const x = dieX + (dieW / cells) * i;
      const y = dieY + (dieH / cells) * i;
      ctx.beginPath();
      ctx.moveTo(x, dieY + 8);
      ctx.lineTo(x, dieY + dieH - 8);
      ctx.moveTo(dieX + 8, y);
      ctx.lineTo(dieX + dieW - 8, y);
      ctx.stroke();
    }

    ctx.fillStyle = "#f4f7f5";
    ctx.font = "700 13px 'Chakra Petch', sans-serif";
    ctx.textAlign = "center";
    ctx.fillText("METAL", cx, cy - 4);
    ctx.fillStyle = "#2dff6a";
    ctx.font = "600 10px 'JetBrains Mono', monospace";
    ctx.fillText(tier.label, cx, cy + 16);

    const lanes = tier.lanes;
    const span = Math.min(height * 0.62, 210);
    for (let i = 0; i < lanes; i++) {
      const y = cy - span / 2 + (span / (lanes - 1 || 1)) * i;
      ctx.strokeStyle = "rgba(255,255,255,0.14)";
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(18, y);
      ctx.lineTo(dieX - 10, cy + (y - cy) * 0.35);
      ctx.stroke();
      ctx.strokeStyle = "rgba(45,255,106,0.28)";
      ctx.beginPath();
      ctx.moveTo(dieX + dieW + 10, cy + (y - cy) * 0.35);
      ctx.lineTo(width - 18, y);
      ctx.stroke();

      if (paused) continue;
      const travel = (time * tier.speed * 0.22 + i * 0.13) % 1;
      const inX = 18 + travel * (dieX - 28);
      const inY = y + (cy + (y - cy) * 0.35 - y) * travel;
      drawToken(inX, inY, 5.2, false, 0.9);

      const outT = (time * tier.speed * 0.22 + i * 0.13 + 0.45) % 1;
      const outX = dieX + dieW + 10 + outT * (width - 28 - (dieX + dieW));
      const outY = cy + (y - cy) * 0.35 + (y - (cy + (y - cy) * 0.35)) * outT;
      drawToken(outX, outY, 5.2, true, 0.95);
    }

    ctx.globalAlpha = 1;
  }

  function loop(now) {
    draw(now / 1000);
    if (!paused && !reduced.matches && !document.hidden) raf = requestAnimationFrame(loop);
  }

  function start() {
    cancelAnimationFrame(raf);
    if (!paused && !reduced.matches && !document.hidden) raf = requestAnimationFrame(loop);
    else draw(performance.now() / 1000);
  }

  document.addEventListener("nuemac:tier", (event) => {
    if (TIERS[event.detail]) tierKey = event.detail;
    draw(performance.now() / 1000);
  });

  document.addEventListener("nuemac:motion", (event) => {
    paused = Boolean(event.detail && event.detail.paused) || reduced.matches;
    start();
  });

  document.addEventListener("visibilitychange", start);
  reduced.addEventListener("change", () => {
    paused = reduced.matches || paused;
    start();
  });

  if (typeof ResizeObserver === "function") new ResizeObserver(resize).observe(canvas);
  else window.addEventListener("resize", resize);

  resize();
  start();
  if (document.fonts && document.fonts.ready) {
    document.fonts.ready.then(() => draw(performance.now() / 1000));
  }
})();
