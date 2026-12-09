/* Nuemac site interactions. All figures below are the published measurements. */
(() => {
  const reduced = matchMedia("(prefers-reduced-motion: reduce)");

  const $ = (sel, root = document) => root.querySelector(sel);
  const $$ = (sel, root = document) => [...root.querySelectorAll(sel)];

  function selectTab(button, tabs, attr) {
    tabs.forEach((tab) => {
      const on = tab === button;
      tab.setAttribute(attr, String(on));
      if (tab.getAttribute("role") === "tab") tab.tabIndex = on ? 0 : -1;
    });
  }

  function bindKeys(tabs, onPick) {
    tabs.forEach((tab, index) => {
      tab.addEventListener("keydown", (event) => {
        const horiz = ["ArrowRight", "ArrowLeft", "Home", "End"];
        const vert = ["ArrowDown", "ArrowUp", "Home", "End"];
        const keys = event.key;
        let next;
        if (keys === "ArrowRight" || keys === "ArrowDown") next = (index + 1) % tabs.length;
        if (keys === "ArrowLeft" || keys === "ArrowUp") next = (index + tabs.length - 1) % tabs.length;
        if (keys === "Home") next = 0;
        if (keys === "End") next = tabs.length - 1;
        if (next === undefined) return;
        if (![...horiz, ...vert].includes(keys)) return;
        event.preventDefault();
        tabs[next].focus();
        onPick(tabs[next]);
      });
    });
  }

  /* Mobile nav */
  const menu = $(".menu-toggle");
  const drawer = $("#mobile-nav");
  if (menu && drawer) {
    menu.addEventListener("click", () => {
      const open = menu.getAttribute("aria-expanded") !== "true";
      menu.setAttribute("aria-expanded", String(open));
      drawer.classList.toggle("is-open", open);
      menu.setAttribute("aria-label", open ? "Close menu" : "Open menu");
    });
    drawer.querySelectorAll("a").forEach((link) => {
      link.addEventListener("click", () => {
        menu.setAttribute("aria-expanded", "false");
        drawer.classList.remove("is-open");
      });
    });
  }

  /* Copy buttons, including ones drawn after load. */
  document.addEventListener("click", async (event) => {
    const button = event.target.closest("[data-copy]");
    if (!button) return;
    const node = document.getElementById(button.dataset.copy);
    if (!node) return;
    const text = (node.innerText || node.textContent || "").replace(/^\$\s*/, "").trim();
    const original = button.textContent;
    try {
      await navigator.clipboard.writeText(text);
      button.textContent = "Copied";
      button.classList.add("copied");
    } catch (err) {
      button.textContent = "Select";
    }
    setTimeout(() => {
      button.textContent = original;
      button.classList.remove("copied");
    }, 1400);
  });

  /* Motion */
  const motionButton = $("#motion-toggle");
  let userPaused = false;
  function applyMotion() {
    const paused = userPaused || reduced.matches;
    document.documentElement.dataset.motionPaused = String(paused);
    if (motionButton) {
      motionButton.setAttribute("aria-pressed", String(userPaused));
      const label = motionButton.querySelector("span");
      if (label) label.textContent = reduced.matches ? "Reduced" : userPaused ? "Play" : "Pause";
      const path = motionButton.querySelector("path");
      if (path) path.setAttribute("d", userPaused ? "M4 2l10 6-10 6V2Z" : "M3 2h3v12H3zM10 2h3v12h-3z");
    }
    document.dispatchEvent(new CustomEvent("nuemac:motion", { detail: { paused } }));
  }
  if (motionButton) {
    motionButton.addEventListener("click", () => {
      userPaused = !userPaused;
      applyMotion();
    });
  }
  reduced.addEventListener("change", applyMotion);

  /* Hero tier */
  const HUDS = {
    m4: { speed: "27.1", speedLabel: "tok/s solo decode", agents: "4", agentsLabel: "agents · 39.0 tok/s", ctx: "96K", ctxLabel: "context · images", reg: "16 GB · Inkling" },
    pro: { speed: "42.5", speedLabel: "tok/s solo decode", agents: "8", agentsLabel: "agents · 71.5 tok/s", ctx: "256K", ctxLabel: "context · 0.44 s TTFT", reg: "24 GB · Inkling 256K" },
    studio: { speed: "131", speedLabel: "tok/s solo decode", agents: "32", agentsLabel: "agents · 456 tok/s", ctx: "1M", ctxLabel: "native context", reg: "64 GB · Qwen4" },
  };
  function setHeroTier(key) {
    const hud = HUDS[key];
    if (!hud) return;
    $("#hud-speed").textContent = hud.speed;
    $("#hud-speed-label").textContent = hud.speedLabel;
    $("#hud-agents").textContent = hud.agents;
    $("#hud-agents-label").textContent = hud.agentsLabel;
    $("#hud-ctx").textContent = hud.ctx;
    $("#hud-ctx-label").textContent = hud.ctxLabel;
    $("#hero-reg").textContent = hud.reg;
    document.dispatchEvent(new CustomEvent("nuemac:tier", { detail: key }));
  }
  const tierButtons = $$("[data-tier]");
  tierButtons.forEach((button) => {
    button.addEventListener("click", () => {
      tierButtons.forEach((b) => b.setAttribute("aria-pressed", String(b === button)));
      setHeroTier(button.dataset.tier);
    });
  });

  /* Install command */
  const COMMANDS = {
    human: "curl -fsSL https://raw.githubusercontent.com/TechGuardCoders/nuemac/main/install.sh | bash",
    agent: "curl -fsSL https://raw.githubusercontent.com/TechGuardCoders/nuemac/main/install.sh | bash -s -- --yes",
  };
  const cliTabs = $$("[data-cli]");
  function setCli(button) {
    selectTab(button, cliTabs, "aria-selected");
    $("#install-cmd").textContent = COMMANDS[button.dataset.cli];
  }
  cliTabs.forEach((tab) => tab.addEventListener("click", () => setCli(tab)));
  bindKeys(cliTabs, setCli);

  /* Measured records */
  const RECORDS = {
    solo: {
      value: "131.0", unit: "tokens per second",
      title: "Qwen4-35B-A3B, one user",
      machine: "Mac Studio M4 Max · 64 GB · 40-core GPU",
      desc: "Default MTP decode on the oQ4e checkpoint, K8V4 cache, oMLX 0.8.5. Opt-in DFlash2 on code reaches 270.2 tok/s at one stream.",
      pills: ["1,048,576 ctx", "KL 0.00168", "12/12 QA"],
      href: "https://github.com/TechGuardCoders/nuemac/blob/main/results/2026-12-08-qwen4-studio-turbo/README.md",
      source: "Studio Turbo report ↗",
    },
    code: {
      value: "270.2", unit: "tokens per second",
      title: "DFlash2 on code, one stream",
      machine: "Mac Studio M4 Max · 64 GB · opt-in --draft dflash2",
      desc: "Greedy code decode with the draft model. 1.77× the 131.0 tok/s MTP baseline at one stream. At 8–32 agents, plain batching stays the default.",
      pills: ["1.77× solo code", "265.4 tok/s at 4", "opt-in"],
      href: "https://github.com/TechGuardCoders/nuemac/blob/main/results/2026-12-08-qwen4-dflash2/README.md",
      source: "DFlash2 report ↗",
    },
    fleet: {
      value: "456.1", unit: "tokens per second, aggregate",
      title: "Thirty-two agents, one Studio",
      machine: "Mac Studio M4 Max · 64 GB · 32 slots",
      desc: "400-token replies, median of two runs. 14.3 tok/s average per agent. Burst TTFT p95 is 5.64 s. Unique live GPU KV stays near 2.55M tokens.",
      pills: ["32 slots", "2.55M KV", "5.64 s TTFT p95"],
      href: "https://github.com/TechGuardCoders/nuemac/blob/main/results/2026-12-08-qwen4-studio-turbo/README.md",
      source: "Studio Turbo report ↗",
    },
    ttft: {
      value: "0.095", unit: "seconds to the next turn",
      title: "Prefix cache, six agents",
      machine: "Mac Studio M4 Max · 4.5K context · turn 2",
      desc: "Turn 2 starts in 0.095 s p50 (0.104 s max) with a 99.6% cache hit, against 6.35 s when the prompt is read again. That is 66.8×.",
      pills: ["99.6% hit", "66.8×", "0.90 s cold NVMe"],
      href: "https://github.com/TechGuardCoders/nuemac/blob/main/results/2026-12-08-qwen4-studio-turbo/README.md",
      source: "Studio Turbo report ↗",
    },
    mini: {
      value: "27.1", unit: "tokens per second",
      title: "Inkling 2 Mini, Tech Guard quant",
      machine: "Mac mini M4 · 16 GB · 10-core GPU",
      desc: "The 16 GB default since 0.7.1. 94.2% next-token agreement with the full model, 96K context, images, four users at 39.0 tok/s total on the Turbo sweep.",
      pills: ["94.2% match", "96K ctx", "12/12 QA"],
      href: "https://github.com/TechGuardCoders/nuemac/blob/main/results/2026-12-08-inkling2-turbo/README.md",
      source: "Inkling Turbo report ↗",
    },
  };

  const recordTabs = $$("[data-record]");
  function setRecord(button) {
    selectTab(button, recordTabs, "aria-selected");
    const rec = RECORDS[button.dataset.record];
    $("#record-value").textContent = rec.value;
    $("#record-unit").textContent = rec.unit;
    $("#record-title").textContent = rec.title;
    $("#record-machine").textContent = rec.machine;
    $("#record-desc").textContent = rec.desc;
    $("#record-pills").innerHTML = rec.pills.map((p) => `<span class="record-pill">${p}</span>`).join("");
    const source = $("#record-source");
    source.href = rec.href;
    source.textContent = rec.source;
    $("#record-panel").setAttribute("aria-labelledby", button.id);
    const panel = $("#record-panel");
    panel.classList.remove("is-swapping");
    void panel.offsetWidth;
    panel.classList.add("is-swapping");
  }
  recordTabs.forEach((tab) => tab.addEventListener("click", () => setRecord(tab)));
  bindKeys(recordTabs, setRecord);

  /* Console */
  const MACS = {
    m4: {
      ram: 16,
      weights: 10.4,
      kv: 1.2,
      state: 0,
      lanes: [1, 2, 4],
      cap: 4,
      dflash: false,
      model: "inkling-2-mini-tg",
      ctx: "96K",
      ctxSub: "Tech Guard quant · images",
      wired: "16 GB Mac · wired limit 14.5 GB",
      runs: {
        1: { agg: 26.4, per: 26.4, ttft: "—", ttftSub: "solo Turbo sweep" },
        2: { agg: 34.1, per: 17.1, ttft: "—", ttftSub: "+15% vs 0.7.4" },
        4: { agg: 39.0, per: 9.8, ttft: "—", ttftSub: "+10% vs 0.7.4" },
      },
      cmd: "curl -fsSL https://raw.githubusercontent.com/TechGuardCoders/nuemac/main/install.sh | bash\n# installer picks inkling-2-mini-tg on 16 GB\n# sudo sysctl iogpu.wired_limit_mb=14500",
    },
    pro: {
      ram: 24,
      weights: 11.5,
      kv: 8.7,
      state: 0,
      lanes: [1, 2, 4, 8],
      cap: 8,
      dflash: false,
      model: "inkling-2-mini-oq3e",
      ctx: "256K",
      ctxSub: "0.44 s next-turn TTFT",
      wired: "24 GB · wired limit 19.3 GB",
      runs: {
        1: { agg: 42.5, per: 42.5, ttft: "—", ttftSub: "solo decode" },
        2: { agg: 55.1, per: 27.6, ttft: "—", ttftSub: "+17% vs 0.7.4" },
        4: { agg: 63.2, per: 15.8, ttft: "2.23s", ttftSub: "4-agent burst · 26.8×" },
        8: { agg: 71.5, per: 8.9, ttft: "0.44s", ttftSub: "next turn · 22.2×" },
      },
      cmd: "nuemac use inkling-2-mini-oq3e\n# 24 GB through 48 GB · 256K · up to 8 slots\n# sudo sysctl iogpu.wired_limit_mb=19300",
    },
    studio: {
      ram: 64,
      weights: 32,
      kv: 23.13,
      stateAt: (n) => +((60 / 1024) * n).toFixed(2),
      kvBudget: 23.13,
      lanes: [1, 4, 8, 16, 24, 32],
      cap: 32,
      dflash: true,
      model: "qwen4-35b-a3b",
      ctx: "1M",
      ctxSub: "native max position",
      wired: "64 GB · wired limit 60 GB",
      runs: {
        1: { agg: 131.0, per: 131.0, dflash: 270.2, ttft: "0.09s", ttftSub: "one agent" },
        4: { agg: 251.8, per: 63.0, dflash: 265.4, ttft: "0.59s", ttftSub: "4 agents together" },
        8: { agg: 345.0, per: 43.1, ttft: "1.29s", ttftSub: "8 agents together" },
        16: { agg: 413.4, per: 25.8, ttft: "2.76s", ttftSub: "16 agents together" },
        24: { agg: 433.8, per: 18.1, ttft: "4.19s", ttftSub: "24 agents together" },
        32: { agg: 456.1, per: 14.3, ttft: "5.64s", ttftSub: "32 agents together" },
      },
      cmd: `cd engine
~/.nuemac/venv/bin/python -I server.py \\
  --model ~/.nuemac/models/Qwen4-35B-A3B-oQ4e-mtp \\
  --alias qwen4-35b-a3b --port 8080 \\
  --ctx 1048576 --slots 32 --kv-bits 4 \\
  --prefix-cache-dir ~/.nuemac/prefix-cache \\
  --prefix-cache-gb 32 --expect-omlx 0.8.5`,
    },
  };

  const laneHost = $("#lane-steps");
  const padHost = $("#pad-matrix");
  const dflashBtn = $("#dflash-toggle");
  let macKey = "studio";
  let lane = 32;
  let dflash = false;

  function buildPads() {
    padHost.innerHTML = "";
    for (let i = 1; i <= 32; i++) {
      const pad = document.createElement("div");
      pad.className = "slot-pad";
      pad.textContent = String(i).padStart(2, "0");
      pad.dataset.slot = String(i);
      padHost.appendChild(pad);
    }
  }

  function renderConsole() {
    const mac = MACS[macKey];
    const run = mac.runs[lane];
    const usingDraft = dflash && run.dflash;
    const agg = usingDraft ? run.dflash : run.agg;

    $("#lane-readout").textContent = `${lane} / ${mac.cap}`;
    $("#console-model").textContent = mac.model;
    $("#kpi-agg").textContent = agg.toFixed(1);
    const draftNote = dflash && mac.dflash && !run.dflash;
    $("#kpi-agg-sub").textContent = usingDraft
      ? `tok/s · DFlash2 · ${lane} stream${lane > 1 ? "s" : ""}`
      : draftNote
        ? "tok/s · plain batching · DFlash2 is measured at 1–4 streams"
        : `tok/s across ${lane} agent${lane > 1 ? "s" : ""}`;
    $("#kpi-per").textContent = (usingDraft ? agg / lane : run.per).toFixed(1);
    $("#kpi-ttft").textContent = run.ttft;
    $("#kpi-ttft-sub").textContent = run.ttftSub;
    $("#kpi-ctx").textContent = mac.ctx;
    $("#kpi-ctx-sub").textContent = mac.ctxSub;
    $("#cmd-caption").textContent = mac.wired;
    $("#console-cmd").textContent = usingDraft ? mac.cmd.replace("--kv-bits 4", "--kv-bits 4 --draft dflash2") : mac.cmd;
    $("#mem-total").textContent = `${mac.ram} GB`;

    const state = mac.stateAt ? mac.stateAt(lane) : (mac.state || 0);
    const kvBudget = mac.kvBudget != null ? mac.kvBudget : mac.kv;
    const kv = mac.kvBudget != null ? Math.max(0, kvBudget - state) : mac.kv;
    const weights = mac.weights;
    const free = Math.max(0, mac.ram - weights - kvBudget - (mac.kvBudget != null ? 0 : state));
    const grow = (id, n) => { $(id).style.flex = `${Math.max(n, 0)} 0 0px`; };
    grow("#seg-weights", weights);
    grow("#seg-kv", kv);
    grow("#seg-state", state);
    grow("#seg-free", free);
    $("#leg-weights").textContent = `${weights.toFixed(1)} GB`;
    $("#leg-kv").textContent = `${kv.toFixed(1)} GB`;
    $("#leg-state").textContent = state ? `${state.toFixed(1)} GB` : "—";
    $("#leg-free").textContent = `${free.toFixed(1)} GB`;

    const bar = $("#mem-bar");
    bar.setAttribute("aria-label", `${weights.toFixed(1)} GB weights, ${kv.toFixed(1)} GB KV, ${state.toFixed(1)} GB state, ${free.toFixed(1)} GB free of ${mac.ram} GB`);

    laneHost.innerHTML = "";
    mac.lanes.forEach((n) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "lane-btn";
      btn.textContent = String(n);
      btn.setAttribute("aria-pressed", String(n === lane));
      btn.addEventListener("click", () => {
        lane = n;
        renderConsole();
      });
      laneHost.appendChild(btn);
    });

    $$(".slot-pad", padHost).forEach((pad) => {
      const n = Number(pad.dataset.slot);
      pad.classList.toggle("is-locked", n > mac.cap);
      pad.classList.toggle("is-capacity", n <= mac.cap);
      pad.classList.toggle("is-active", n <= lane);
    });

    dflashBtn.disabled = !mac.dflash;
    dflashBtn.setAttribute("aria-pressed", String(dflash && mac.dflash));
    if (!mac.dflash) dflash = false;

    const rate = $("#sim-rate");
    if (rate) rate.textContent = `${agg.toFixed(agg >= 100 ? 0 : 1)} tok/s`;
  }

  $$("[data-mac]").forEach((button) => {
    button.addEventListener("click", () => {
      $$("[data-mac]").forEach((b) => b.setAttribute("aria-selected", String(b === button)));
      macKey = button.dataset.mac;
      const mac = MACS[macKey];
      lane = mac.lanes[mac.lanes.length - 1];
      if (!mac.dflash) dflash = false;
      renderConsole();
    });
  });

  dflashBtn.addEventListener("click", () => {
    if (dflashBtn.disabled) return;
    dflash = !dflash;
    renderConsole();
  });

  buildPads();
  renderConsole();

  /* Engine story */
  const STORIES = {
    kv: {
      title: "History only where the model reads it.",
      copy: "Inkling makes 48 attention passes a token. Forty of them look back 1,024 tokens. Nuemac keeps full history for the eight that need it, keys at 8 bits and values at 4. On Qwen4 that layout is 8.75 KiB per token, and the top token still matches BF16.",
      stat: "−40%",
      note: "KV bytes vs K8V8<br>on the 64 GB Studio",
    },
    prefix: {
      title: "Store the shared prompt once.",
      copy: "System prompts, tool schemas, and repo prefixes live in one GPU slab. Thirty-two Studio lanes sharing 6K tokens use 518.8 MiB instead of 1,720.3 MiB. Idle conversations spill to .safetensors on NVMe and restore after a cold start in 0.90 s.",
      stat: "3.3×",
      note: "smaller KV<br>32 agents, one prefix",
    },
    draft: {
      title: "Check several tokens in one pass.",
      copy: "On the 64 GB Studio, --draft dflash2 proposes tokens and the target keeps the matching prefix. Code at one stream goes from 131.0 to 270.2 tok/s. From 8 agents up, the default stays plain batching, because the draft step costs more than it returns.",
      stat: "270.2",
      note: "tok/s solo code<br>opt-in, 1 stream",
    },
  };
  const storyTabs = $$("[data-scene]");
  function setStory(button) {
    selectTab(button, storyTabs, "aria-selected");
    const story = STORIES[button.dataset.scene];
    $("#story-title").textContent = story.title;
    $("#story-copy").textContent = story.copy;
    $("#story-stat").innerHTML = `<b>${story.stat}</b><span>${story.note}</span>`;
    $("#story-panel").setAttribute("aria-labelledby", button.id);
    if (window.setNuemacScene) window.setNuemacScene(button.dataset.scene);
  }
  storyTabs.forEach((tab) => tab.addEventListener("click", () => setStory(tab)));
  bindKeys(storyTabs, setStory);

  /* Benchmarks */
  const BARS = {
    mini: [
      { name: "Decode", sub: "tok/s · short prompt", rows: [
        { label: "Nuemac", value: 25.9, text: "25.9", us: true },
        { label: "llama.cpp", value: 17.3, text: "17.3" },
        { label: "Bonsai 2 27B", value: 10.9, text: "10.9", dim: true },
      ]},
      { name: "Prompt reading", sub: "tok/s · 16K prompt", rows: [
        { label: "Nuemac", value: 176, text: "176", us: true },
        { label: "llama.cpp", value: 61, text: "61" },
        { label: "Bonsai 2 27B", value: 55, text: "55", dim: true },
      ]},
      { name: "First token at 32K", sub: "seconds · lower is better", rows: [
        { label: "Nuemac", value: 201, text: "201 s", us: true },
        { label: "Bonsai 2 27B", value: 647, text: "647 s", dim: true },
        { label: "llama.cpp", value: 690, text: "690 s" },
      ]},
    ],
    mlx: [
      { name: "Decode, one request", sub: "tok/s · mlx-serve leads", rows: [
        { label: "mlx-serve", value: 47.7, text: "47.7" },
        { label: "Nuemac", value: 42.5, text: "42.5", us: true },
      ]},
      { name: "File rewrite", sub: "tok/s · 240-line file", rows: [
        { label: "Nuemac", value: 69.4, text: "69.4", us: true },
        { label: "mlx-serve", value: 43.7, text: "43.7" },
      ]},
      { name: "Six-turn agent", sub: "seconds · lower is better", rows: [
        { label: "Nuemac", value: 52, text: "52 s", us: true },
        { label: "mlx-serve", value: 195, text: "195 s" },
      ]},
    ],
    studio: [
      { name: "Aggregate decode", sub: "tok/s · one 64 GB Studio", rows: [
        { label: "32 agents", value: 456.1, text: "456.1", us: true },
        { label: "16 agents", value: 413.4, text: "413.4", us: true },
        { label: "8 agents", value: 345.0, text: "345.0" },
        { label: "1 agent", value: 131.0, text: "131.0", dim: true },
      ]},
    ],
  };

  function renderBars(key) {
    const host = document.getElementById(`bars-${key}`);
    if (!host || host.childElementCount) return;
    BARS[key].forEach((metric) => {
      const max = Math.max(...metric.rows.map((r) => r.value));
      const row = document.createElement("div");
      row.className = "bar-row";
      const items = metric.rows.map((item) => {
        const width = metric.invert ? Math.max(8, (1 - item.value / (max * 1.15)) * 100) : (item.value / max) * 100;
        const cls = item.us ? "is-us" : item.dim ? "is-dim" : "";
        return `<div class="bar-item ${cls}"><span class="bar-lbl">${item.label}</span><span class="bar-track"><i class="bar-fill" style="width:${width.toFixed(1)}%"></i></span><span class="bar-val">${item.text}</span></div>`;
      }).join("");
      row.innerHTML = `<div class="bar-meta"><strong>${metric.name}</strong><span>${metric.sub}</span></div><div class="bar-stack">${items}</div>`;
      host.appendChild(row);
    });
  }

  const benchTabs = $$("[data-bench]");
  const benchPanels = $$("[data-bench-panel]");
  function setBench(button) {
    selectTab(button, benchTabs, "aria-selected");
    const key = button.dataset.bench;
    benchPanels.forEach((panel) => {
      panel.hidden = panel.dataset.benchPanel !== key;
    });
    renderBars(key);
  }
  benchTabs.forEach((tab) => tab.addEventListener("click", () => setBench(tab)));
  bindKeys(benchTabs, setBench);
  renderBars("mini");

  /* API samples */
  const API = {
    chat: `curl http://127.0.0.1:8080/v1/chat/completions \\
  -H 'Content-Type: application/json' \\
  -d '{
    "model": "inkling-2-mini",
    "messages": [
      {"role": "user", "content": "Explain mixture-of-experts in two sentences."}
    ]
  }'`,
    stream: `curl http://127.0.0.1:8080/v1/chat/completions \\
  -H 'Content-Type: application/json' \\
  -d '{
    "model": "inkling-2-mini",
    "stream": true,
    "messages": [
      {"role": "user", "content": "Name three things still on this Mac."}
    ]
  }'`,
    tools: `curl http://127.0.0.1:8080/v1/chat/completions \\
  -H 'Content-Type: application/json' \\
  -d '{
    "model": "qwen4-35b-a3b",
    "tools": [{
      "type": "function",
      "function": {
        "name": "read_file",
        "parameters": {
          "type": "object",
          "properties": {"path": {"type": "string"}},
          "required": ["path"]
        }
      }
    }],
    "messages": [
      {"role": "user", "content": "Read engine/server.py"}
    ]
  }'`,
    image: `curl http://127.0.0.1:8080/v1/chat/completions \\
  -H 'Content-Type: application/json' \\
  -d '{
    "model": "inkling-2-mini",
    "messages": [{
      "role": "user",
      "content": [
        {"type": "text", "text": "What is the invoice total?"},
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,..."}}
      ]
    }]
  }'`,
  };
  const apiTabs = $$("[data-api]");
  function setApi(button) {
    selectTab(button, apiTabs, "aria-selected");
    $("#api-pre").textContent = API[button.dataset.api];
  }
  apiTabs.forEach((tab) => tab.addEventListener("click", () => setApi(tab)));
  bindKeys(apiTabs, setApi);
  setApi(apiTabs[0]);

  /* Stream playback. Visual pace is capped. The rate label is the measurement. */
  const ANSWER = "Mixture-of-experts keeps a large model sparse. Each token wakes a few specialists instead of the whole network, which is why a 16 GB Mac can hold a long context and still answer.";
  const tokens = ANSWER.split(/(\s+)/).filter((part) => part.length);
  const streamEl = $("#sim-stream");
  const playedEl = $("#sim-played");
  const runBtn = $("#sim-run");
  let playTimer = 0;
  let playIndex = 0;

  function stopPlay() {
    clearTimeout(playTimer);
    playTimer = 0;
  }

  function paintStream(done) {
    streamEl.textContent = tokens.slice(0, playIndex).join("");
    if (!done) {
      const cursor = document.createElement("span");
      cursor.className = "sim-cursor";
      streamEl.appendChild(cursor);
    }
    const count = tokens.slice(0, playIndex).filter((part) => part.trim()).length;
    playedEl.textContent = `${count} tok`;
  }

  function stepPlay() {
    if (document.documentElement.dataset.motionPaused === "true") {
      playIndex = tokens.length;
      paintStream(true);
      runBtn.textContent = "Replay";
      return;
    }
    playIndex += 1;
    paintStream(playIndex >= tokens.length);
    if (playIndex >= tokens.length) {
      runBtn.textContent = "Replay";
      return;
    }
    playTimer = setTimeout(stepPlay, 42);
  }

  runBtn.addEventListener("click", () => {
    stopPlay();
    playIndex = 0;
    runBtn.textContent = "Running";
    paintStream(false);
    playTimer = setTimeout(stepPlay, 80);
  });

  /* Supported devices. The package follows memory, not the enclosure. */
  const INSTALL = "curl -fsSL https://raw.githubusercontent.com/TechGuardCoders/nuemac/main/install.sh | bash -s --";
  const AGENTS = "https://github.com/TechGuardCoders/nuemac/blob/main/AGENTS.md";
  const TURBO_RECIPE = "https://github.com/TechGuardCoders/nuemac/blob/main/docs/recipes/qwen4-35b-a3b.md";
  const BUILDS = {
    tg: {
      key: "inkling-2-mini-tg",
      name: "Tech Guard quant",
      headline: "Inkling 2 Mini · 96K",
      facts: "The package for under 24 GB, on any chip. Model id inkling-2-mini. Images, streaming, tools, up to 4 requests. Measured at 27.1 tok/s solo on the base Mac mini M4, 10-core GPU. An 8-core GPU reads a long prompt slower.",
      wired: "The installer asks for sudo sysctl iogpu.wired_limit_mb=14500.",
      command: "curl -fsSL https://raw.githubusercontent.com/TechGuardCoders/nuemac/main/install.sh \\\n  | bash -s -- --model inkling-2-mini-tg",
      agentFlag: "--yes --model inkling-2-mini-tg",
    },
    oq: {
      key: "inkling-2-mini-oq3e",
      name: "256K build",
      headline: "Inkling 2 Mini · 256K",
      facts: "The package from 24 GB through 48 GB, on any chip. Up to 8 requests. Measured on the Mac mini M4 Pro, 24 GB, 16-core GPU: 42.5 tok/s solo, 71.5 tok/s at 8 agents, 0.44 s next-turn start.",
      wired: "The installer asks for sudo sysctl iogpu.wired_limit_mb=19300.",
      command: "curl -fsSL https://raw.githubusercontent.com/TechGuardCoders/nuemac/main/install.sh \\\n  | bash -s -- --model inkling-2-mini-oq3e",
      agentFlag: "--yes --model inkling-2-mini-oq3e",
    },
    turbo: {
      key: "qwen4-35b-a3b-oq4e",
      name: "Nuemac Turbo",
      headline: "Qwen4-35B-A3B · 1M",
      facts: "The package at 64 GB and above, on any chip. Manual setup. The standard installer stops on this model. Measured on the Mac Studio M4 Max, 40-core GPU, 64 GB: 131.0 tok/s solo, 270.2 tok/s with opt-in DFlash2, 456.1 tok/s at 32 agents. A laptop will not hold the Studio’s sustained speed.",
      wired: "A person runs sudo sysctl iogpu.wired_limit_mb=60000. That limit resets at reboot unless a boot job is installed.",
      command: [
        "# Weights and the oMLX 0.8.5 venv come first. Open the Turbo recipe.",
        "sudo sysctl iogpu.wired_limit_mb=60000",
        "",
        "cd engine",
        "~/.nuemac/venv/bin/python -I server.py \\",
        "  --model ~/.nuemac/models/Qwen4-35B-A3B-oQ4e-mtp \\",
        "  --alias qwen4-35b-a3b --port 8080 --ctx 1048576 --slots 32 --kv-bits 4 \\",
        "  --prefix-cache-dir ~/.nuemac/prefix-cache --prefix-cache-gb 32 --expect-omlx 0.8.5",
      ].join("\n"),
      agentFlag: null,
    },
  };

  const DEVICES = [
    ["M4 · 16 GB", "tg", [
      ["mini-m4-16", "Mac mini (M4, 2024) · 16 GB", true, "This is the bench machine. 10-core GPU."],
      ["air13-m4-16", "MacBook Air 13-inch (M4, 2025) · 16 GB", false, "Same package as the Mac mini. The 8-core GPU model reads prompts slower, and the fanless chassis can ease off on a long run."],
      ["air15-m4-16", "MacBook Air 15-inch (M4, 2025) · 16 GB", false, "Same package as the Mac mini. Fanless, so a long run can ease off as it warms."],
      ["mbp14-m4-16", "MacBook Pro 14-inch (M4, 2024) · 16 GB", false, "Same package as the Mac mini. Expect mini-class decode."],
      ["imac-m4-16", "iMac 24-inch (M4, 2024) · 16 GB", false, "Same package as the Mac mini. The 8-core GPU model reads prompts slower."],
    ]],
    ["M4 · 24 and 32 GB", "oq", [
      ["mini-m4-24", "Mac mini (M4, 2024) · 24 GB", false, "Base M4, not the M4 Pro bench. The 256K package is the one this memory installs."],
      ["mini-m4-32", "Mac mini (M4, 2024) · 32 GB", false, "Base M4 at 32 GB. Same 256K package."],
      ["air13-m4-24", "MacBook Air 13-inch (M4, 2025) · 24 GB", false, "Same 256K package as every other 24 GB M4."],
      ["air13-m4-32", "MacBook Air 13-inch (M4, 2025) · 32 GB", false, "Same 256K package as every other 32 GB M4."],
      ["air15-m4-24", "MacBook Air 15-inch (M4, 2025) · 24 GB", false, "Same 256K package as every other 24 GB M4."],
      ["air15-m4-32", "MacBook Air 15-inch (M4, 2025) · 32 GB", false, "Same 256K package as every other 32 GB M4."],
      ["mbp14-m4-24", "MacBook Pro 14-inch (M4, 2024) · 24 GB", false, "Base M4, 10-core GPU. Same 256K package."],
      ["mbp14-m4-32", "MacBook Pro 14-inch (M4, 2024) · 32 GB", false, "Base M4, 10-core GPU. Same 256K package."],
      ["imac-m4-24", "iMac 24-inch (M4, 2024) · 24 GB", false, "Same 256K package as every other 24 GB M4."],
      ["imac-m4-32", "iMac 24-inch (M4, 2024) · 32 GB", false, "Same 256K package as every other 32 GB M4."],
    ]],
    ["M4 Pro", "oq", [
      ["mini-m4pro-24", "Mac mini (M4 Pro, 2024) · 24 GB", true, "This is the 256K bench machine: 16-core GPU, 42.5 tok/s solo."],
      ["mini-m4pro-48", "Mac mini (M4 Pro, 2024) · 48 GB", false, "Same 256K package. The published sweep was the 24 GB mini."],
      ["mini-m4pro-64", "Mac mini (M4 Pro, 2024) · 64 GB", false, "64 GB, so this is Qwen4, same as every other 64 GB Mac. The published speeds were measured on the M4 Max Studio."],
      ["mbp14-m4pro-24", "MacBook Pro 14-inch (M4 Pro, 2024) · 24 GB", false, "Same 256K package as the measured M4 Pro mini."],
      ["mbp14-m4pro-48", "MacBook Pro 14-inch (M4 Pro, 2024) · 48 GB", false, "M4 Pro laptops ship at 24 or 48 GB. Same 256K package."],
      ["mbp16-m4pro-24", "MacBook Pro 16-inch (M4 Pro, 2024) · 24 GB", false, "Same 256K package as the measured M4 Pro mini."],
      ["mbp16-m4pro-48", "MacBook Pro 16-inch (M4 Pro, 2024) · 48 GB", false, "Same 256K package. The 16-inch Pro does not ship a 64 GB M4 Pro."],
    ]],
    ["M4 Max · under 64 GB", "oq", [
      ["mbp14-m4max-36", "MacBook Pro 14-inch (M4 Max, 2024) · 36 GB", false, "14-core CPU, 32-core GPU. Under the 64 GB floor, so this is the 256K Inkling package."],
      ["mbp14-m4max-48", "MacBook Pro 14-inch (M4 Max, 2024) · 48 GB", false, "16-core CPU, 40-core GPU at this memory. Still under the Qwen4 floor."],
      ["mbp16-m4max-36", "MacBook Pro 16-inch (M4 Max, 2024) · 36 GB", false, "14-core CPU, 32-core GPU. The 256K Inkling package."],
      ["mbp16-m4max-48", "MacBook Pro 16-inch (M4 Max, 2024) · 48 GB", false, "16-core CPU, 40-core GPU at this memory. Still under the Qwen4 floor."],
      ["studio-m4max-36", "Mac Studio (M4 Max, 2025) · 36 GB", false, "14-core CPU, 32-core GPU base. The 256K Inkling package."],
      ["studio-m4max-48", "Mac Studio (M4 Max, 2025) · 48 GB", false, "16-core CPU, 40-core GPU. 48 GB is still under the Qwen4 floor."],
    ]],
    ["M4 Max · 64 and 128 GB", "turbo", [
      ["studio-m4max-64", "Mac Studio (M4 Max, 2025) · 64 GB", true, "This is the Turbo bench machine. 16-core CPU, 40-core GPU."],
      ["studio-m4max-128", "Mac Studio (M4 Max, 2025) · 128 GB", false, "Same Turbo package as the 64 GB Studio. The published sweep was 64 GB."],
      ["mbp14-m4max-64", "MacBook Pro 14-inch (M4 Max, 2024) · 64 GB", false, "Same Turbo package. 40-core GPU. The sweep was the Studio, which holds speed longer than a laptop."],
      ["mbp14-m4max-128", "MacBook Pro 14-inch (M4 Max, 2024) · 128 GB", false, "Same Turbo package as the 64 GB Studio. 40-core GPU."],
      ["mbp16-m4max-64", "MacBook Pro 16-inch (M4 Max, 2024) · 64 GB", false, "Same Turbo package. 40-core GPU. The sweep was the Studio."],
      ["mbp16-m4max-128", "MacBook Pro 16-inch (M4 Max, 2024) · 128 GB", false, "Same Turbo package as the 64 GB Studio. 40-core GPU."],
    ]],
    ["M5 and M6", "auto", [
      ["air13-m5-16", "MacBook Air 13-inch (M5, 2026) · 16 GB", false, "The 8-core GPU model reads prompts slower. Choosing 24 GB or 32 GB moves this Air to the 10-core GPU."],
      ["air13-m5-24", "MacBook Air 13-inch (M5, 2026) · 24 GB", false, ""],
      ["air13-m5-32", "MacBook Air 13-inch (M5, 2026) · 32 GB", false, ""],
      ["air15-m5-16", "MacBook Air 15-inch (M5, 2026) · 16 GB", false, ""],
      ["air15-m5-24", "MacBook Air 15-inch (M5, 2026) · 24 GB", false, ""],
      ["air15-m5-32", "MacBook Air 15-inch (M5, 2026) · 32 GB", false, ""],
      ["mbp14-m5-16", "MacBook Pro 14-inch (M5, 2025) · 16 GB", false, ""],
      ["mbp14-m5-24", "MacBook Pro 14-inch (M5, 2025) · 24 GB", false, ""],
      ["mbp14-m5-32", "MacBook Pro 14-inch (M5, 2025) · 32 GB", false, ""],
      ["mini-m6-16", "Mac mini (M6, 2026) · 16 GB", false, ""],
      ["mini-m6-24", "Mac mini (M6, 2026) · 24 GB", false, ""],
      ["mini-m6-32", "Mac mini (M6, 2026) · 32 GB", false, ""],
      ["imac-m6-16", "iMac 24-inch (M6, 2026) · 16 GB", false, "The 10-core and 12-core M6 iMac both use this package at 16 GB."],
      ["imac-m6-24", "iMac 24-inch (M6, 2026) · 24 GB", false, ""],
      ["imac-m6-32", "iMac 24-inch (M6, 2026) · 32 GB", false, ""],
      ["mbp14-m6-16", "MacBook Pro 14-inch (M6, 2026) · 16 GB", false, ""],
      ["mbp14-m6-24", "MacBook Pro 14-inch (M6, 2026) · 24 GB", false, ""],
      ["mbp14-m6-32", "MacBook Pro 14-inch (M6, 2026) · 32 GB", false, ""],
      ["mini-m5pro-24", "Mac mini (M5 Pro, 2026) · 24 GB", false, ""],
      ["mini-m5pro-48", "Mac mini (M5 Pro, 2026) · 48 GB", false, ""],
      ["mini-m5pro-64", "Mac mini (M5 Pro, 2026) · 64 GB", false, ""],
      ["mbp14-m5pro-24", "MacBook Pro 14-inch (M5 Pro, 2026) · 24 GB", false, "Includes the PROLED XDR display model with this chip and memory."],
      ["mbp14-m5pro-48", "MacBook Pro 14-inch (M5 Pro, 2026) · 48 GB", false, "Includes the PROLED XDR display model with this chip and memory."],
      ["mbp14-m5pro-64", "MacBook Pro 14-inch (M5 Pro, 2026) · 64 GB", false, "Includes the PROLED XDR display model with this chip and memory."],
      ["mbp16-m5pro-24", "MacBook Pro 16-inch (M5 Pro, 2026) · 24 GB", false, "Includes the PROLED XDR display model with this chip and memory."],
      ["mbp16-m5pro-48", "MacBook Pro 16-inch (M5 Pro, 2026) · 48 GB", false, "Includes the PROLED XDR display model with this chip and memory."],
      ["mbp16-m5pro-64", "MacBook Pro 16-inch (M5 Pro, 2026) · 64 GB", false, "Includes the PROLED XDR display model with this chip and memory."],
      ["mbp14-m5max-36", "MacBook Pro 14-inch (M5 Max, 2026) · 36 GB", false, "32-core GPU. Includes the PROLED XDR display model."],
      ["mbp14-m5max-48", "MacBook Pro 14-inch (M5 Max, 2026) · 48 GB", false, "40-core GPU. Includes the PROLED XDR display model."],
      ["mbp14-m5max-64", "MacBook Pro 14-inch (M5 Max, 2026) · 64 GB", false, "40-core GPU. 64 GB, so this is Qwen4. The published speeds were measured on the M4 Max Studio."],
      ["mbp14-m5max-128", "MacBook Pro 14-inch (M5 Max, 2026) · 128 GB", false, "40-core GPU. 128 GB uses the same Qwen4 package. The published speeds were measured on the M4 Max Studio."],
      ["mbp16-m5max-36", "MacBook Pro 16-inch (M5 Max, 2026) · 36 GB", false, "32-core GPU. Includes the PROLED XDR display model."],
      ["mbp16-m5max-48", "MacBook Pro 16-inch (M5 Max, 2026) · 48 GB", false, "40-core GPU. Includes the PROLED XDR display model."],
      ["mbp16-m5max-64", "MacBook Pro 16-inch (M5 Max, 2026) · 64 GB", false, "40-core GPU. 64 GB, so this is Qwen4. The published speeds were measured on the M4 Max Studio."],
      ["mbp16-m5max-128", "MacBook Pro 16-inch (M5 Max, 2026) · 128 GB", false, "40-core GPU. 128 GB uses the same Qwen4 package. The published speeds were measured on the M4 Max Studio."],
      ["studio-m5max-36", "Mac Studio (M5 Max, 2026) · 36 GB", false, "32-core GPU."],
      ["studio-m5max-48", "Mac Studio (M5 Max, 2026) · 48 GB", false, "40-core GPU."],
      ["studio-m5max-64", "Mac Studio (M5 Max, 2026) · 64 GB", false, "40-core GPU. 64 GB, so this is Qwen4. The published speeds were measured on the M4 Max Studio."],
      ["studio-m5max-128", "Mac Studio (M5 Max, 2026) · 128 GB", false, "40-core GPU. 128 GB uses the same Qwen4 package. The published speeds were measured on the M4 Max Studio."],
      ["studio-m5ultra-96", "Mac Studio (M5 Ultra, 2026) · 96 GB", false, ""],
      ["studio-m5ultra-256", "Mac Studio (M5 Ultra, 2026) · 256 GB", false, ""],
      ["studio-m5ultra-512", "Mac Studio (M5 Ultra, 2026) · 512 GB", false, ""],
    ]],
    ["M1, M2, and M3", "auto", [
      ["air13-m1-16", "MacBook Air 13-inch (M1, 2020) · 16 GB", false, ""],
      ["air13-m2-16", "MacBook Air 13-inch (M2, 2022) · 16 GB", false, ""],
      ["air13-m2-24", "MacBook Air 13-inch (M2, 2022) · 24 GB", false, ""],
      ["air15-m2-16", "MacBook Air 15-inch (M2, 2023) · 16 GB", false, ""],
      ["air15-m2-24", "MacBook Air 15-inch (M2, 2023) · 24 GB", false, ""],
      ["air13-m3-16", "MacBook Air 13-inch (M3, 2024) · 16 GB", false, ""],
      ["air13-m3-24", "MacBook Air 13-inch (M3, 2024) · 24 GB", false, ""],
      ["air15-m3-16", "MacBook Air 15-inch (M3, 2024) · 16 GB", false, ""],
      ["air15-m3-24", "MacBook Air 15-inch (M3, 2024) · 24 GB", false, ""],
      ["mbp13-m1-16", "MacBook Pro 13-inch (M1, 2020) · 16 GB", false, ""],
      ["mbp13-m2-16", "MacBook Pro 13-inch (M2, 2022) · 16 GB", false, ""],
      ["mbp13-m2-24", "MacBook Pro 13-inch (M2, 2022) · 24 GB", false, ""],
      ["mbp14-m1pro-16", "MacBook Pro 14-inch (M1 Pro, 2021) · 16 GB", false, ""],
      ["mbp14-m1pro-32", "MacBook Pro 14-inch (M1 Pro, 2021) · 32 GB", false, ""],
      ["mbp16-m1pro-16", "MacBook Pro 16-inch (M1 Pro, 2021) · 16 GB", false, ""],
      ["mbp16-m1pro-32", "MacBook Pro 16-inch (M1 Pro, 2021) · 32 GB", false, ""],
      ["mbp14-m1max-32", "MacBook Pro 14-inch (M1 Max, 2021) · 32 GB", false, ""],
      ["mbp14-m1max-64", "MacBook Pro 14-inch (M1 Max, 2021) · 64 GB", false, ""],
      ["mbp16-m1max-32", "MacBook Pro 16-inch (M1 Max, 2021) · 32 GB", false, ""],
      ["mbp16-m1max-64", "MacBook Pro 16-inch (M1 Max, 2021) · 64 GB", false, ""],
      ["mbp14-m2pro-16", "MacBook Pro 14-inch (M2 Pro, 2023) · 16 GB", false, ""],
      ["mbp14-m2pro-32", "MacBook Pro 14-inch (M2 Pro, 2023) · 32 GB", false, ""],
      ["mbp16-m2pro-16", "MacBook Pro 16-inch (M2 Pro, 2023) · 16 GB", false, ""],
      ["mbp16-m2pro-32", "MacBook Pro 16-inch (M2 Pro, 2023) · 32 GB", false, ""],
      ["mbp14-m2max-32", "MacBook Pro 14-inch (M2 Max, 2023) · 32 GB", false, ""],
      ["mbp14-m2max-64", "MacBook Pro 14-inch (M2 Max, 2023) · 64 GB", false, ""],
      ["mbp14-m2max-96", "MacBook Pro 14-inch (M2 Max, 2023) · 96 GB", false, ""],
      ["mbp16-m2max-32", "MacBook Pro 16-inch (M2 Max, 2023) · 32 GB", false, ""],
      ["mbp16-m2max-64", "MacBook Pro 16-inch (M2 Max, 2023) · 64 GB", false, ""],
      ["mbp16-m2max-96", "MacBook Pro 16-inch (M2 Max, 2023) · 96 GB", false, ""],
      ["mbp14-m3-16", "MacBook Pro 14-inch (M3, 2023) · 16 GB", false, ""],
      ["mbp14-m3pro-18", "MacBook Pro 14-inch (M3 Pro, 2023) · 18 GB", false, ""],
      ["mbp14-m3pro-36", "MacBook Pro 14-inch (M3 Pro, 2023) · 36 GB", false, ""],
      ["mbp16-m3pro-18", "MacBook Pro 16-inch (M3 Pro, 2023) · 18 GB", false, ""],
      ["mbp16-m3pro-36", "MacBook Pro 16-inch (M3 Pro, 2023) · 36 GB", false, ""],
      ["mbp14-m3max-36", "MacBook Pro 14-inch (M3 Max, 2023) · 36 GB", false, ""],
      ["mbp14-m3max-48", "MacBook Pro 14-inch (M3 Max, 2023) · 48 GB", false, ""],
      ["mbp14-m3max-64", "MacBook Pro 14-inch (M3 Max, 2023) · 64 GB", false, ""],
      ["mbp14-m3max-96", "MacBook Pro 14-inch (M3 Max, 2023) · 96 GB", false, ""],
      ["mbp14-m3max-128", "MacBook Pro 14-inch (M3 Max, 2023) · 128 GB", false, ""],
      ["mbp16-m3max-36", "MacBook Pro 16-inch (M3 Max, 2023) · 36 GB", false, ""],
      ["mbp16-m3max-48", "MacBook Pro 16-inch (M3 Max, 2023) · 48 GB", false, ""],
      ["mbp16-m3max-64", "MacBook Pro 16-inch (M3 Max, 2023) · 64 GB", false, ""],
      ["mbp16-m3max-96", "MacBook Pro 16-inch (M3 Max, 2023) · 96 GB", false, ""],
      ["mbp16-m3max-128", "MacBook Pro 16-inch (M3 Max, 2023) · 128 GB", false, ""],
      ["mini-m1-16", "Mac mini (M1, 2020) · 16 GB", false, ""],
      ["mini-m2-16", "Mac mini (M2, 2023) · 16 GB", false, ""],
      ["mini-m2-24", "Mac mini (M2, 2023) · 24 GB", false, ""],
      ["mini-m2pro-16", "Mac mini (M2 Pro, 2023) · 16 GB", false, ""],
      ["mini-m2pro-32", "Mac mini (M2 Pro, 2023) · 32 GB", false, ""],
      ["imac-m1-16", "iMac 24-inch (M1, 2021) · 16 GB", false, ""],
      ["imac-m3-16", "iMac 24-inch (M3, 2023) · 16 GB", false, ""],
      ["imac-m3-24", "iMac 24-inch (M3, 2023) · 24 GB", false, ""],
      ["studio-m1max-32", "Mac Studio (M1 Max, 2022) · 32 GB", false, ""],
      ["studio-m1ultra-64", "Mac Studio (M1 Ultra, 2022) · 64 GB", false, ""],
      ["studio-m1ultra-128", "Mac Studio (M1 Ultra, 2022) · 128 GB", false, ""],
      ["studio-m2max-32", "Mac Studio (M2 Max, 2023) · 32 GB", false, ""],
      ["studio-m2ultra-64", "Mac Studio (M2 Ultra, 2023) · 64 GB", false, ""],
      ["studio-m2ultra-128", "Mac Studio (M2 Ultra, 2023) · 128 GB", false, ""],
      ["studio-m2ultra-192", "Mac Studio (M2 Ultra, 2023) · 192 GB", false, ""],
      ["studio-m3ultra-96", "Mac Studio (M3 Ultra, 2025) · 96 GB", false, ""],
      ["studio-m3ultra-256", "Mac Studio (M3 Ultra, 2025) · 256 GB", false, ""],
      ["studio-m3ultra-512", "Mac Studio (M3 Ultra, 2025) · 512 GB", false, ""],
      ["macpro-m2ultra-64", "Mac Pro (M2 Ultra, 2023) · 64 GB or more", false, ""],
    ]],
  ];

  function memoryGb(label) {
    const match = label.match(/(\d+)\s*GB/);
    return match ? Number(match[1]) : 0;
  }

  function tierFor(label) {
    const gb = memoryGb(label);
    if (gb >= 64) return "turbo";
    if (gb >= 24) return "oq";
    return "tg";
  }

  const TIER_GROUP = {
    tg: "16 GB · Inkling",
    oq: "24 GB · Inkling 256K",
    turbo: "64 GB · Qwen4",
  };

  const deviceList = DEVICES.flatMap(([, , rows]) => rows.map(([id, label, measured, note]) => {
    const build = tierFor(label);
    return { id, group: TIER_GROUP[build], label, measured, note, build };
  })).sort((a, b) => ["tg", "oq", "turbo"].indexOf(a.build) - ["tg", "oq", "turbo"].indexOf(b.build));

  const deviceSearch = $("#device-search");
  const deviceSelect = $("#device-select");
  const deviceCard = $("#device-card");
  const deviceCount = $("#device-count");

  function esc(value) {
    return String(value).replace(/[&<>"']/g, (ch) => ({
      "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;",
    }[ch]));
  }

  function agentPrompt(device, build) {
    const where = `this Mac (${device.label.replace(" · ", ", ")})`;
    if (build.key === "qwen4-35b-a3b-oq4e") {
      return [
        `Install Nuemac Turbo, model ${build.key}, on ${where}.`,
        "Do not pass that model to install.sh. The installer stops because the model is experimental.",
        `Follow ${TURBO_RECIPE} and the server command in ${AGENTS}.`,
        "Install oMLX 0.8.5 and xgrammar into ~/.nuemac/venv, download the pinned files in models/qwen4-35b-a3b-oq4e.conf, then start server.py with --ctx 1048576 --slots 32 --kv-bits 4.",
        "The line sudo sysctl iogpu.wired_limit_mb=60000 still needs a person.",
      ].join("\n");
    }
    const measuredLine = device.measured
      ? "This is a measured configuration."
      : "The package follows RAM, on any chip. After install, run nuemac bench. The published speeds were taken on the bench machine for this tier.";
    return [
      `Install Nuemac on ${where}.`,
      `Follow ${AGENTS}.`,
      `Run: ${INSTALL} ${build.agentFlag}`,
      measuredLine,
      `${build.wired} That sudo line still needs a person.`,
    ].join("\n");
  }

  function renderDevice(device) {
    const build = BUILDS[device.build];
    const badge = device.measured ? "Measured" : "Supported";
    const recipe = build.key === "qwen4-35b-a3b-oq4e"
      ? `<a href="recipes/qwen4-35b-a3b.md">Open the Turbo recipe</a>`
      : `<a href="${AGENTS}">Agent install notes</a>`;
    let olderNote = device.note;
    if (!device.measured && !/bench|Qwen4|256K|package/i.test(device.note)) {
      const rule = device.build === "turbo"
        ? "64 GB and above uses Qwen4 on any chip. The published speeds were measured on the 64 GB M4 Max Studio."
        : "This memory uses the package above on any chip. Run nuemac bench after it is up.";
      olderNote = [device.note, rule].filter(Boolean).join(" ");
    }
    deviceCard.innerHTML = `
      <div class="device-kicker">${esc(device.group)} <span class="ribbon-badge${device.measured ? " green" : ""}">${badge}</span></div>
      <h3>${esc(device.label)}</h3>
      <p class="device-model">${esc(build.key)} · ${esc(build.headline)}</p>
      <p>${esc(build.facts)}</p>
      <p>${esc(olderNote)} ${esc(build.wired)}</p>
      <div class="device-actions">
        <button class="btn btn-primary" type="button" data-copy="device-cmd">Copy install command</button>
        <button class="btn btn-ghost" type="button" data-copy="device-agent">Copy agent prompt</button>
        ${recipe}
      </div>
      <pre class="device-cmd" id="device-cmd">${esc(build.command)}</pre>
      <pre class="device-cmd" id="device-agent">${esc(agentPrompt(device, build))}</pre>`;
  }

  function paintDevices(preferredId) {
    const query = (deviceSearch.value || "").trim().toLowerCase();
    const visible = deviceList.filter((device) => {
      const hay = `${device.group} ${device.label} ${BUILDS[device.build].key}`.toLowerCase();
      return query.split(/\s+/).every((part) => hay.includes(part));
    });
    deviceSelect.replaceChildren();
    let currentGroup = "";
    visible.forEach((device) => {
      if (device.group !== currentGroup) {
        currentGroup = device.group;
        const group = document.createElement("optgroup");
        group.label = device.group;
        deviceSelect.appendChild(group);
      }
      const option = document.createElement("option");
      option.value = device.id;
      option.textContent = device.label;
      deviceSelect.lastElementChild.appendChild(option);
    });
    const pick = visible.find((device) => device.id === preferredId) || visible[0];
    deviceCount.textContent = visible.length
      ? `${visible.length} of ${deviceList.length} Macs`
      : "No Mac matches. Try mini, Air, Studio, or 16 GB.";
    if (!pick) {
      deviceCard.innerHTML = "<h3>No matching Mac</h3><p>Clear the search to see every supported memory configuration.</p>";
      return;
    }
    deviceSelect.value = pick.id;
    renderDevice(pick);
  }

  if (deviceSelect && deviceCard) {
    paintDevices("mini-m4-16");
    deviceSelect.addEventListener("change", () => paintDevices(deviceSelect.value));
    deviceSearch.addEventListener("input", () => paintDevices(deviceSelect.value));
  }

  applyMotion();
})();
