/* Published measurements only. Missing lanes are not interpolated. */
(function () {
  const INSTALL = "curl -fsSL https://raw.githubusercontent.com/TechGuardCoders/nuemac/main/install.sh | bash";
  const reduce = window.matchMedia("(prefers-reduced-motion: reduce)").matches;

  const MACHINES = {
    mini: {
      id: "mini",
      short: "16 GB",
      name: "Mac mini",
      win: "Bench — Mac mini M4",
      solo: "27.1",
      soloKicker: "Solo decode",
      soloNote: "Inkling 2 Mini · Tech Guard quant · one user",
      agents: 4,
      receipt: "Mac mini M4, 10-core GPU, 16 GB. The 27.1 tok/s figure is the one-user decode. The sweep below is a separate short-prompt run.",
      specs: [
        ["Context", "96K"],
        ["Lanes", "4"],
        ["Full-model match", "94.2% top-1"],
        ["Images", "Yes · tower unloads"],
      ],
      slots: [
        { n: 1, agg: "26.4", each: "26.4", delta: "+2.4%" },
        { n: 2, agg: "34.1", each: "17.1", delta: "+15%" },
        { n: 4, agg: "39.0", each: "9.8", delta: "+10%" },
      ],
      sweep: "Concurrency sweep on the 16 GB M4. Short prompts, 200-token replies. One-user decode outside this sweep is 27.1 tok/s.",
    },
    pro: {
      id: "pro",
      short: "24 GB",
      name: "Mac mini M4 Pro",
      win: "Bench — Mac mini M4 Pro",
      solo: "42.5",
      soloKicker: "Solo decode",
      soloNote: "Inkling 2 Mini · oQ3e · one user",
      agents: 8,
      receipt: "Mac mini M4 Pro, 16-core GPU, 24 GB, macOS 27.2.1. Multi-turn TTFT 0.44 s. Four-agent burst TTFT p95 2.23 s.",
      specs: [
        ["Context", "256K"],
        ["Lanes", "8"],
        ["KV vs BF16", "KL 0.00053"],
        ["Images", "Yes"],
      ],
      slots: [
        { n: 1, agg: "42.5", each: "42.5", delta: "" },
        { n: 2, agg: "55.1", each: "27.6", delta: "+17%" },
        { n: 4, agg: "63.2", each: "15.8", delta: "+12%" },
        { n: 8, agg: "71.5", each: "8.9", delta: "+27%", deltaNote: "vs prior max" },
      ],
      sweep: "Concurrency sweep on the 24 GB M4 Pro. Short prompts, 200-token replies. Multi-turn TTFT is 0.44 s (22.2×). A 4-agent burst TTFT p95 is 2.23 s (26.8×). Cold NVMe restore is 0.68 s TTFT.",
    },
    studio: {
      id: "studio",
      short: "64 GB",
      name: "Mac Studio",
      win: "Bench — Mac Studio M4 Max",
      solo: "131.0",
      draft: "270.2",
      soloKicker: "Solo decode",
      soloNote: "Qwen4-35B-A3B · oQ4e · one user",
      draftNoteOn: "Qwen4-35B-A3B · opt-in DFlash2 · code · one stream",
      agents: 32,
      receipt: "One Mac Studio M4 Max, 40-core GPU, 64 GB, macOS 27.2.1, oMLX 0.8.5. Multi-turn TTFT 0.095 s on 6 agents is a separate run from the burst column.",
      specs: [
        ["Context", "1,048,576"],
        ["Lanes", "32"],
        ["KV vs BF16", "KL 0.00168"],
        ["Images", "Text only"],
      ],
      slots: [
        { n: 1, agg: "131.0", each: "131.0", ttft: "0.09 s", pool: "~2.76M", draft: "270.2", delta: "" },
        { n: 4, agg: "251.8", each: "63.0", ttft: "0.59 s", pool: "~2.74M", draft: "265.4", delta: "" },
        { n: 8, agg: "345.0", each: "43.1", ttft: "1.29 s", pool: "~2.71M", delta: "" },
        { n: 16, agg: "413.4", each: "25.8", ttft: "2.76 s", pool: "~2.66M", delta: "" },
        { n: 24, agg: "433.8", each: "18.1", ttft: "4.19 s", pool: "~2.60M", delta: "" },
        { n: 32, agg: "456.1", each: "14.3", ttft: "5.64 s", pool: "~2.55M", delta: "" },
      ],
      sweep: "One 64 GB Mac Studio M4 Max. Burst TTFT is p95. The live KV pool is unique tokens, before shared-prefix dedup. DFlash2 is published at 1 lane (270.2) and 4 lanes (265.4).",
    },
  };

  const state = { machine: "studio", slotIndex: 5, dflash: false };
  let booted = false;
  let anim = 0;
  let gateTimers = [];

  const $ = (id) => document.getElementById(id);

  function machine() { return MACHINES[state.machine]; }
  function slot() { return machine().slots[state.slotIndex]; }

  function readURL() {
    const q = new URLSearchParams(location.search);
    if (MACHINES[q.get("mac")]) state.machine = q.get("mac");
    state.dflash = q.get("draft") === "1" && state.machine === "studio";
    const lane = parseInt(q.get("lanes") || "", 10);
    if (lane) {
      const i = MACHINES[state.machine].slots.findIndex((s) => s.n === lane);
      if (i >= 0) state.slotIndex = i;
    } else {
      state.slotIndex = MACHINES[state.machine].slots.length - 1;
    }
  }

  function writeURL() {
    const q = new URLSearchParams();
    q.set("mac", state.machine);
    if (state.dflash) q.set("draft", "1");
    const n = slot().n;
    const max = machine().slots[machine().slots.length - 1].n;
    if (n !== max) q.set("lanes", String(n));
    const next = `${location.pathname}?${q}${location.hash}`;
    history.replaceState(null, "", next);
  }

  function setFigure(value) {
    const el = $("figure");
    const next = parseFloat(value);
    if (!booted || reduce || Number.isNaN(next)) {
      el.textContent = value;
      el.dataset.v = value;
      return;
    }
    const token = ++anim;
    const from = parseFloat(el.dataset.v || value);
    const t0 = performance.now();
    function frame(now) {
      if (token !== anim) return;
      const p = Math.min(1, (now - t0) / 420);
      const e = 1 - Math.pow(1 - p, 3);
      const v = from + (next - from) * e;
      el.textContent = v.toFixed(1);
      if (p < 1) requestAnimationFrame(frame);
      else el.dataset.v = value;
    }
    requestAnimationFrame(frame);
  }

  function renderChain(capacity, active) {
    const el = $("chain");
    el.setAttribute("aria-hidden", "true");
    if (el.childElementCount !== capacity) {
      el.replaceChildren();
      for (let i = 0; i < capacity; i += 1) el.appendChild(document.createElement("span"));
    }
    [...el.children].forEach((span, i) => span.classList.toggle("on", i < active));
  }

  function renderTicks(m) {
    const host = $("ticks");
    if (host.dataset.machine !== m.id) {
      host.dataset.machine = m.id;
      host.replaceChildren();
      m.slots.forEach((s, i) => {
        const b = document.createElement("button");
        b.type = "button";
        b.textContent = String(s.n);
        b.dataset.index = String(i);
        b.setAttribute("aria-label", `${s.n} agents`);
        host.appendChild(b);
      });
    }
    [...host.children].forEach((b, i) => {
      b.setAttribute("aria-pressed", i === state.slotIndex ? "true" : "false");
    });
  }

  function renderReadout(s, agg, usingDraft) {
    const host = $("readout");
    const cells = [
      [usingDraft ? "Aggregate · DFlash2" : "Aggregate", agg, "tok/s"],
      ["Per agent", s.each, "tok/s"],
    ];
    if (s.ttft) cells.push(["Burst TTFT p95", s.ttft, ""]);
    if (s.pool) cells.push(["Live GPU KV", s.pool, "unique"]);
    if (!s.ttft && s.delta) cells.push(["Versus 0.7.4", s.delta, s.deltaNote || ""]);
    host.replaceChildren();
    cells.forEach(([label, value, unit]) => {
      const div = document.createElement("div");
      const span = document.createElement("span");
      span.textContent = label;
      const strong = document.createElement("strong");
      strong.textContent = value;
      div.append(span, strong);
      if (unit) {
        const em = document.createElement("em");
        em.textContent = ` ${unit}`;
        div.append(em);
      }
      host.appendChild(div);
    });
  }

  function renderSpecs(pairs) {
    const dl = $("specs");
    dl.replaceChildren();
    pairs.forEach(([k, v]) => {
      const dt = document.createElement("dt");
      dt.textContent = k;
      const dd = document.createElement("dd");
      dd.textContent = v;
      dl.append(dt, dd);
    });
  }

  function render() {
    const m = machine();
    const s = slot();
    const usingDraft = Boolean(state.dflash && s.draft);
    const solo = state.dflash && m.draft ? m.draft : m.solo;
    const agg = usingDraft ? s.draft : s.agg;

    document.querySelectorAll("[data-machine]").forEach((btn) => {
      if (btn.tagName !== "BUTTON") return;
      btn.setAttribute("aria-pressed", btn.dataset.machine === m.id ? "true" : "false");
    });

    $("win-title").textContent = m.win;
    $("figure-kicker").textContent = state.dflash && m.draft ? "Solo decode · DFlash2" : m.soloKicker;
    setFigure(solo);
    $("figure-note").textContent = state.dflash && m.draft ? m.draftNoteOn : m.soloNote;
    $("receipt").textContent = m.receipt;
    renderSpecs(m.specs);

    const draftBtn = $("draft");
    draftBtn.disabled = !m.draft;
    draftBtn.setAttribute("aria-pressed", state.dflash && m.draft ? "true" : "false");
    $("draft-note").textContent = !m.draft
      ? "DFlash2 rates on this page are the 64 GB Studio, opt-in, on code."
      : state.dflash
        ? "On. 270.2 tok/s is one stream of code. The sweep uses DFlash2 only at 1 and 4 lanes, where it was published."
        : "Off. 131.0 tok/s is the out-of-the-box decode. DFlash2 is opt-in, for code, one stream.";

    $("menu-status").textContent = `${m.short} · ${solo} tok/s`;
    $("studio-num").textContent = state.dflash ? "270.2" : "131.0";
    $("studio-mode").textContent = state.dflash ? "DFlash2" : "standard";

    $("lane").textContent = `${s.n} of ${m.agents} lanes`;
    renderChain(m.agents, s.n);
    renderTicks(m);
    const fader = $("fader");
    fader.min = "0";
    fader.max = String(m.slots.length - 1);
    fader.value = String(state.slotIndex);
    const fill = m.slots.length === 1 ? 100 : (state.slotIndex / (m.slots.length - 1)) * 100;
    fader.style.setProperty("--fill", `${fill}%`);
    fader.setAttribute("aria-valuetext", `${s.n} agents, ${agg} tokens per second aggregate`);
    renderReadout(s, agg, usingDraft);
    $("sweep").textContent = state.dflash && !s.draft
      ? `${m.sweep} This lane has no published DFlash2 figure, so the aggregate stays on standard decode.`
      : m.sweep;

    document.querySelectorAll(".bench-table").forEach((table) => {
      const on = table.dataset.for === m.id;
      table.classList.toggle("is-on", on);
      table.hidden = !on;
    });

    renderCurl();
    renderEstimate();
  }

  function selectMachine(id) {
    if (!MACHINES[id] || id === state.machine) return;
    state.machine = id;
    if (id !== "studio") state.dflash = false;
    state.slotIndex = MACHINES[id].slots.length - 1;
    render();
    writeURL();
  }

  function renderCurl() {
    const m = machine();
    const prompt = ($("prompt").value || "Explain mixture-of-experts in two sentences.").trim();
    const body = JSON.stringify({
      model: m.id === "studio" ? "qwen4-35b-a3b" : m.id === "pro" ? "inkling-2-mini-oq3e" : "inkling-2-mini",
      messages: [{ role: "user", content: prompt }],
    });
    const quoted = `'${body.replaceAll("'", `'\\''`)}'`;
    $("curl").textContent = `curl http://127.0.0.1:8080/v1/chat/completions \\\n  -H 'Content-Type: application/json' \\\n  -d ${quoted}`;
  }

  function renderEstimate() {
    const text = $("prompt").value.trim();
    const out = $("estimate-value");
    const detail = $("estimate-detail");
    const m = machine();
    if (!text) {
      out.textContent = "—";
      detail.textContent = "Type or paste a prompt. The time is chars ÷ 4, divided by the published single-stream decode rate. Prefill is not included. This is not a live model.";
      return;
    }
    const tokens = Math.max(1, Math.round(text.length / 4));
    const rate = parseFloat(state.dflash && m.draft ? m.draft : m.solo);
    const seconds = tokens / rate;
    out.textContent = formatSeconds(seconds);
    const rateLabel = state.dflash && m.draft ? `${m.draft} tok/s DFlash2` : `${m.solo} tok/s`;
    detail.textContent = `About ${tokens.toLocaleString("en-US")} tokens at ${rateLabel} on the ${m.name}. Decode only, from a published rate. Prefill is separate. This does not call a model.`;
  }

  function formatSeconds(s) {
    if (s < 1) return `${Math.max(1, Math.round(s * 1000))} ms`;
    if (s < 10) return `${s.toFixed(2)} s`;
    if (s < 90) return `${s.toFixed(1)} s`;
    const m = Math.floor(s / 60);
    const r = Math.round(s % 60);
    return `${m} min ${r} s`;
  }

  async function copyText(text, btn) {
    const original = btn.textContent;
    try {
      await navigator.clipboard.writeText(text);
    } catch (err) {
      const area = document.createElement("textarea");
      area.value = text;
      document.body.appendChild(area);
      area.select();
      document.execCommand("copy");
      area.remove();
    }
    btn.textContent = "Copied";
    setTimeout(() => { btn.textContent = original; }, 1400);
  }

  function replayGate() {
    gateTimers.forEach(clearTimeout);
    gateTimers = [];
    const links = [...document.querySelectorAll("#gate span")];
    links.forEach((span) => span.classList.remove("on"));
    if (reduce) {
      links.forEach((span) => span.classList.add("on"));
      return;
    }
    links.forEach((span, i) => {
      gateTimers.push(setTimeout(() => span.classList.add("on"), 70 * i));
    });
  }

  function bind() {
    document.body.addEventListener("click", (event) => {
      const machineBtn = event.target.closest("button[data-machine]");
      if (machineBtn) {
        selectMachine(machineBtn.dataset.machine);
        return;
      }
      const tick = event.target.closest("#ticks button");
      if (tick) {
        state.slotIndex = Number(tick.dataset.index);
        render();
        writeURL();
        return;
      }
      const copyBtn = event.target.closest("[data-copy]");
      if (copyBtn) {
        const text = document.querySelector(copyBtn.dataset.copy).innerText.replace(/^\$\s*/, "");
        copyText(text, copyBtn);
        return;
      }
      const chip = event.target.closest("[data-chip]");
      if (chip) {
        $("prompt").value = chip.dataset.chip;
        renderCurl();
        renderEstimate();
      }
    });

    $("draft").addEventListener("click", () => {
      if (!machine().draft) return;
      state.dflash = !state.dflash;
      render();
      writeURL();
    });

    $("fader").addEventListener("input", (event) => {
      state.slotIndex = Number(event.target.value);
      render();
      writeURL();
    });

    $("prompt").addEventListener("input", () => {
      renderCurl();
      renderEstimate();
    });

    $("replay-gate").addEventListener("click", replayGate);

    const sections = ["machines", "measured", "agents", "install"];
    const navLinks = new Map([...document.querySelectorAll(".menubar nav a")].map((a) => [a.getAttribute("href").slice(1), a]));
    if ("IntersectionObserver" in window) {
      const observer = new IntersectionObserver((entries) => {
        entries.forEach((entry) => {
          const link = navLinks.get(entry.target.id);
          if (link && entry.isIntersecting) link.setAttribute("aria-current", "true");
          else if (link) link.removeAttribute("aria-current");
        });
      }, { rootMargin: "-40% 0px -50% 0px", threshold: 0 });
      sections.forEach((id) => {
        const el = document.getElementById(id);
        if (el) observer.observe(el);
      });
    }
  }

  readURL();
  render();
  booted = true;
  bind();
})();
