"use strict";
/* Densillion's web UI, core: the data stream, the sidebar routing, the header, the logs and pricing. The views register
   themselves with UI.view (ui-views.js, ui-chat.js); the request reader is monitor.js. */
(() => {
  const $ = s => document.querySelector(s);
  const num = v => typeof v === "number" && Number.isFinite(v);
  const esc = s => String(s).replace(/[&<>"']/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  const fmt = (v, d = 0) => num(v) ? v.toLocaleString("en-US", { minimumFractionDigits: d, maximumFractionDigits: d }) : "-";
  const big = v => !num(v) ? "-" : v >= 1e9 ? `${(v / 1e9).toFixed(1)}B` : v >= 1e6 ? `${(v / 1e6).toFixed(1)}M` : v >= 1e4 ? `${(v / 1e3).toFixed(0)}K` : fmt(v);
  const gib = b => num(b) ? (b / 1073741824).toFixed(1) : "-";
  const dur = ms => {
    if (!num(ms)) return "-";
    const s = Math.floor(ms / 1000), h = Math.floor(s / 3600), m = Math.floor(s % 3600 / 60);
    return h ? `${h}h ${m}m` : m ? `${m}m ${s % 60}s` : `${s}s`;
  };
  const drawn = new WeakMap();
  // A redraw changes only what differs, in place: a node the reader is scrolling sideways, selecting in or touching
  // stays the same node, so the next frame does not throw it back to the start.
  const patch = (a, b) => {
    const old = [...a.childNodes], now = [...b.childNodes];
    now.forEach((y, i) => {
      const x = old[i];
      if (!x) a.appendChild(y);
      else if (x.nodeName !== y.nodeName) a.replaceChild(y, x);
      else if (x.nodeType === 1) {
        for (const { name } of [...x.attributes]) if (!y.hasAttribute(name)) x.removeAttribute(name);
        for (const { name, value } of [...y.attributes]) if (x.getAttribute(name) !== value) x.setAttribute(name, value);
        patch(x, y);
      } else if (x.nodeValue !== y.nodeValue) x.nodeValue = y.nodeValue;
    });
    old.slice(now.length).forEach(x => a.removeChild(x));
  };
  const html = (el, h) => {
    if (!el || drawn.get(el) === h) return;
    const next = document.createElement("template");
    next.innerHTML = h;
    patch(el, next.content);
    drawn.set(el, h);
  };

  /* a line chart of `values` (oldest first; null is a gap) as an SVG that stretches to its box */
  function spark(values, { area = true, color = "var(--accent)", max = 0 } = {}) {
    const v = (values || []).slice(-60);
    const top = Math.max(max, ...v.filter(num), 1) * 1.08;
    const pts = v.map((y, i) => num(y) ? `${(v.length > 1 ? i / (v.length - 1) * 100 : 100).toFixed(2)},${(100 - y / top * 96).toFixed(2)}` : null).filter(Boolean);
    if (pts.length < 2) return `<svg class="spark" viewBox="0 0 100 100" preserveAspectRatio="none" aria-hidden="true"></svg>`;
    const fill = area ? `<polygon points="${pts[0].split(",")[0]},100 ${pts.join(" ")} ${pts[pts.length - 1].split(",")[0]},100" fill="var(--accent-tint)"/>` : "";
    return `<svg class="spark" viewBox="0 0 100 100" preserveAspectRatio="none" aria-hidden="true">${fill}<polyline points="${pts.join(" ")}" fill="none" stroke="${color}" stroke-width="1.8" vector-effect="non-scaling-stroke" stroke-linejoin="round"/></svg>`;
  }

  /* Markdown for model output. Everything is escaped before any tag is added; links are http(s) only. */
  function inline(s) {
    return String(s).split(/(`[^`\n]+`)/).map((part, i) => {
      if (i % 2) return `<code>${esc(part.slice(1, -1))}</code>`;
      return esc(part)
        .replace(/\*\*([^*\n]+)\*\*/g, "<strong>$1</strong>")
        .replace(/(^|[^*])\*([^*\s][^*\n]*)\*/g, "$1<em>$2</em>")
        .replace(/\[([^\]\n]+)\]\((https?:\/\/[^\s)]+)\)/g, '<a href="$2" target="_blank" rel="noopener noreferrer">$1</a>');
    }).join("");
  }
  function blocks(text) {
    const lines = text.split("\n"), out = [];
    let para = [], list = null;
    const flush = () => {
      if (para.length) out.push(`<p>${para.map(inline).join("<br>")}</p>`);
      if (list) out.push(`<${list.tag}>${list.items.map(x => `<li>${inline(x)}</li>`).join("")}</${list.tag}>`);
      para = []; list = null;
    };
    const cells = l => l.trim().replace(/^\||\|$/g, "").split("|").map(c => c.trim());
    for (let i = 0; i < lines.length; i++) {
      const l = lines[i];
      let m;
      if (!l.trim()) flush();
      else if ((m = l.match(/^(#{1,4})\s+(.*)$/))) { flush(); out.push(`<h${m[1].length + 2}>${inline(m[2])}</h${m[1].length + 2}>`); }
      else if (/^\s*\|.*\|\s*$/.test(l) && /^\s*\|?[\s:|-]+\|?\s*$/.test(lines[i + 1] || "") && (lines[i + 1] || "").includes("-")) {
        flush();
        const head = cells(l), rows = [];
        for (i += 2; i < lines.length && /^\s*\|.*\|\s*$/.test(lines[i]); i++) rows.push(cells(lines[i]));
        i--;
        out.push(`<table><thead><tr>${head.map(c => `<th>${inline(c)}</th>`).join("")}</tr></thead><tbody>${rows.map(r => `<tr>${r.map(c => `<td>${inline(c)}</td>`).join("")}</tr>`).join("")}</tbody></table>`);
      } else if ((m = l.match(/^\s*(?:([-*+])|\d+[.)])\s+(.*)$/))) {
        const tag = m[1] ? "ul" : "ol";
        if (para.length || (list && list.tag !== tag)) flush();
        list = list || { tag, items: [] };
        list.items.push(m[2]);
      } else if (list && /^\s{2,}/.test(l)) list.items[list.items.length - 1] += " " + l.trim();
      else { if (list) flush(); para.push(l); }
    }
    flush();
    return out.join("");
  }
  const md = src => String(src).split(/^```/m).map((part, i) => {
    if (!(i % 2)) return blocks(part);
    const nl = part.indexOf("\n");
    const lang = nl < 0 ? "" : part.slice(0, nl).trim(), code = nl < 0 ? part : part.slice(nl + 1);
    return `<pre data-lang="${esc(lang)}"><code>${esc(code.replace(/\n$/, ""))}</code></pre>`;
  }).join("");

  /* ---- the API key: shared with monitor.js through sessionStorage ---- */
  const store = {
    get: k => { try { return sessionStorage.getItem(k); } catch (_) { return null; } },
    set: (k, v) => { try { sessionStorage.setItem(k, v); } catch (_) { /* private mode */ } },
  };
  let apiKey = store.get("basalt.key") || "";
  const headers = (json = false) => ({ ...(json ? { "Content-Type": "application/json" } : {}), ...(apiKey ? { Authorization: `Bearer ${apiKey}` } : {}) });

  /* ---- views ---- */
  const TITLES = { overview: "Overview", slots: "Slots", hardware: "Hardware", requests: "Requests", logs: "Logs", chat: "Chat" };
  const views = {};
  const UI = window.UI = { $, num, esc, fmt, big, gib, dur, html, spark, md, headers, M: null, current: "overview" };
  UI.view = (name, v) => { views[name] = v; if (UI.current === name) { v.show?.(); v.draw?.(UI.M); } };
  UI.openPricing = () => openPricing();

  function route() {
    let name = location.hash.slice(1);
    if (!TITLES[name]) name = /\/api-monitor\/?$/.test(location.pathname) ? "requests" : "overview";
    UI.current = name;
    for (const k of Object.keys(TITLES)) $(`#v-${k}`).hidden = k !== name;
    document.querySelectorAll(".nav a").forEach(a => a.setAttribute("aria-current", a.dataset.v === name ? "page" : "false"));
    $("#title").textContent = TITLES[name];
    document.body.dataset.view = name;
    views[name]?.show?.();
    views[name]?.draw?.(UI.M);
    if (name === "logs") follow();
  }

  /* ---- header: model, state, unload ---- */
  let pending = null, failed = null;
  const ACT = { "v1/load": ["Loading…", "Load failed"], "v1/unload": ["Unloading…", "Unload failed"] };
  function control(path, id) {
    if (pending) return;
    const p = pending = { path, id, ok: false };
    drawHeader();
    fetch(path, { method: "POST", headers: headers(true), body: JSON.stringify({ model: id }) })
      .then(async r => {
        if (!r.ok) throw new Error(await r.json().then(j => (j.error || {}).message, () => null) || `HTTP ${r.status}`);
        p.ok = true;
      })
      .catch(e => { if (pending === p) pending = null; failed = { text: `${ACT[path][1]}: ${e.message}`, until: Date.now() + 8000 }; drawHeader(); });
  }
  function setState(s, label) { const el = $("#state"); el.dataset.s = s; if (el.textContent !== label) el.textContent = label; el.title = label; }
  function drawHeader() {
    const M = UI.M;
    if (!M) return;
    const live = M.live || {}, eng = M.engine || {}, models = M.models || [];
    if (failed && Date.now() > failed.until) failed = null;
    const WORDS = { idle: "Ready", reading: "Reading prompt", generating: "Generating", loading: "Loading", unloaded: "No model loaded", asleep: "Asleep" };
    const pct = live.state === "loading" && num(live.load?.percent) ? live.load.percent : null;
    if (failed) setState("error", failed.text);
    else if (pending) setState("loading", ACT[pending.path][0]);
    else setState(live.state || "idle", (WORDS[live.state] || live.state || "Ready") + (pct === null ? "" : ` ${pct}%`) + (live.queued > 0 ? ` · ${live.queued} queued` : ""));
    $("#pbar").hidden = pct === null;
    $("#pbar").firstElementChild.style.width = `${pct || 0}%`;

    const sel = $("#models"), many = models.length > 1;
    sel.hidden = !many; $("#model").hidden = many;
    $("#model").textContent = eng.model || "";
    if (many) {
      const sig = models.map(m => `${m.id}|${m.status?.value}|${!!m.asleep}`).join() + eng.model;
      if (sel.dataset.sig !== sig) {
        sel.dataset.sig = sig;
        sel.replaceChildren(...models.map(m => {
          const o = new Option(`${m.id}${m.status?.value === "loaded" ? (m.asleep ? " (asleep)" : "") : ` (${m.status?.value})`}`, m.id);
          o.selected = m.id === eng.model;
          return o;
        }));
      }
      sel.disabled = !!pending || models.some(m => m.status?.value === "loading");
    }
    const loaded = models.find(m => m.status?.value === "loaded" && !m.asleep) || models.find(m => m.status?.value === "loaded" && m.parked_mib == null);
    const b = $("#unload");
    b.hidden = !loaded || live.state === "loading";
    if (!b.hidden) {
      const busy = live.state === "reading" || live.state === "generating" || live.queued > 0;
      b.dataset.v = loaded.id;
      b.disabled = busy || !!pending;
      b.title = busy ? "A request is running or queued" : `Unload ${loaded.id}; the next request loads it again`;
    }
    $("#f-ctx").textContent = eng.max_context ? `${fmt(eng.max_context)} tokens` : "-";
    $("#f-up").textContent = M.totals && num(M.totals.since) ? dur(Date.now() - M.totals.since * 1000) : "-";
  }
  $("#unload").addEventListener("click", e => control("v1/unload", e.currentTarget.dataset.v));
  $("#models").addEventListener("change", e => {
    const m = (UI.M?.models || []).find(x => x.id === e.target.value);
    if (m && (m.status?.value !== "loaded" || m.asleep)) control("v1/load", m.id);
  });
  function settle(models) {
    if (!pending) return;
    const m = models.find(x => x.id === pending.id), v = m ? m.status?.value : null;
    if ((pending.path === "v1/unload" ? v !== "loaded" : v === "loading" || (v === "loaded" && !m.asleep)) || pending.ok) pending = null;
  }

  /* ---- server-sent streams over fetch, so the key stays in a header ---- */
  function stream(path, receive, status) {
    let controller, retry, watchdog, stopped = false;
    const cancel = () => { clearTimeout(retry); clearTimeout(watchdog); controller?.abort(); };
    async function connect() {
      cancel();
      if (stopped) return;
      const own = controller = new AbortController();
      const arm = () => {
        clearTimeout(watchdog);
        watchdog = setTimeout(() => { if (!stopped && controller === own && document.visibilityState === "visible") { status("offline"); connect(); } }, 25000);
      };
      arm();
      let reader;
      try {
        status("connecting");
        const r = await fetch(path(), { signal: own.signal, cache: "no-store", headers: headers() });
        if (own.signal.aborted) return;
        if (r.status === 401) { clearTimeout(watchdog); status("locked"); return; }
        if (!r.ok || !r.body) throw new Error(`HTTP ${r.status}`);
        reader = r.body.getReader();
        const decoder = new TextDecoder(), parse = createLogParser(data => { receive(data); status("live"); });
        while (!own.signal.aborted) {
          const { value, done } = await reader.read();
          if (done) throw new Error("Connection closed");
          if (!own.signal.aborted) { arm(); parse(decoder.decode(value, { stream: true })); }
        }
      } catch (e) {
        if (own.signal.aborted) return;
        clearTimeout(watchdog);
        status("offline"); retry = setTimeout(connect, 2000);
      } finally {
        if (reader) { try { await reader.cancel(); } catch (_) { /* closed */ } reader.releaseLock(); }
      }
    }
    window.addEventListener("pagehide", () => { stopped = true; cancel(); });
    window.addEventListener("pageshow", () => { if (stopped) { stopped = false; connect(); } });
    document.addEventListener("visibilitychange", () => { if (!stopped && document.visibilityState === "visible") connect(); });
    return connect;
  }
  const connectState = stream(() => "api/state/stream", data => {
    UI.M = data; settle(data.models || []); $("#auth").hidden = true;
    drawHeader();
    views[UI.current]?.draw?.(data);
  }, state => {
    if (state !== "locked" && state !== "offline") return;
    $("#auth").hidden = state !== "locked";
    UI.M = null;
    setState("offline", state === "locked" ? "Locked" : "Offline");
    views[UI.current]?.draw?.(null);
  });

  /* ---- logs ---- */
  const logEl = $("#log"), MAX_LINES = 2000;
  let lastLog = null, logInstance = null, warns = 0, stick = true;
  function follow() { if (stick) logEl.scrollTop = logEl.scrollHeight; $("#jump").hidden = stick; }
  function badge() { const w = $("#warns"); w.hidden = !warns; w.textContent = warns > 99 ? "99+" : warns; }
  function append(lines) {
    for (const l of lines) {
      const row = document.createElement("div");
      const level = /^(warn|warning|error|critical)$/i.test(l.lvl) ? (/^warn/i.test(l.lvl) ? "warn" : "error") : "info";
      row.className = `line ${level}`;
      const t = document.createElement("time"), s = document.createElement("span"), m = document.createElement("span");
      t.textContent = num(l.t) ? new Date(l.t * 1000).toLocaleTimeString([], { hour12: false }) : "";
      s.textContent = l.src || ""; s.className = "src";
      m.textContent = l.msg ?? ""; m.className = "msg";
      row.append(t, s, m);
      logEl.append(row);
      if (level !== "info") warns++;
    }
    while (logEl.childElementCount > MAX_LINES) { if (!logEl.firstElementChild.classList.contains("info")) warns--; logEl.firstElementChild.remove(); }
    badge();
    if (UI.current === "logs") follow();
  }
  const connectLogs = stream(() => "api/logs/stream" + (lastLog === null ? "" : `?after=${lastLog}&instance=${encodeURIComponent(logInstance)}`), data => {
    if (data.reset || (logInstance !== null && logInstance !== data.instance_id)) { logEl.replaceChildren(); warns = 0; lastLog = null; }
    logInstance = data.instance_id;
    if (data.dropped) append([{ t: Date.now() / 1000, src: "srv", lvl: "warn", msg: "Some log lines were dropped from the server buffer." }]);
    append((data.lines || []).filter(l => lastLog === null || l.id > lastLog));
    lastLog = data.next;
  }, state => { $("#log-status").textContent = { connecting: "Connecting", locked: "API key required", live: "Live", offline: "Disconnected; retrying" }[state]; });
  logEl.addEventListener("scroll", () => { stick = logEl.scrollHeight - logEl.scrollTop - logEl.clientHeight < 40; $("#jump").hidden = stick; });
  $("#jump").addEventListener("click", () => { stick = true; follow(); });
  $("#lfilter").addEventListener("click", e => {
    const b = e.target.closest("button[data-f]");
    if (!b) return;
    logEl.dataset.f = b.dataset.f;
    document.querySelectorAll("#lfilter button").forEach(x => x.setAttribute("aria-pressed", String(x === b)));
    follow();
  });

  $("#auth").addEventListener("submit", e => {
    e.preventDefault(); apiKey = $("#key").value.trim(); store.set("basalt.key", apiKey);
    connectState(); connectLogs();
  });

  /* ---- pricing and totals ---- */
  const rate = id => { const v = $(id).value.trim(); return v === "" ? null : Math.max(0, parseFloat(v) || 0); };
  let armed = false;
  function openPricing() {
    const t = UI.M?.totals || {};
    $("#p-in").value = t.cost_input_per_million || "";
    $("#p-out").value = t.cost_output_per_million || "";
    $("#p-cw").value = t.cost_cache_write_per_million ?? "";
    $("#p-ch").value = t.cost_cache_hit_per_million ?? "";
    $("#p-msg").textContent = "";
    armed = false; $("#p-reset").textContent = "Reset totals";
    $("#pricing-dlg").showModal();
  }
  async function post(path, body) {
    try {
      const r = await fetch(path, { method: "POST", headers: headers(true), body: JSON.stringify(body) });
      if (r.ok) return true;
      $("#p-msg").textContent = (await r.json().catch(() => ({}))).error?.message || `Error ${r.status}`;
    } catch (e) { $("#p-msg").textContent = e.message; }
    return false;
  }
  $("#p-save").addEventListener("click", async () => {
    if (await post("api/pricing", { cost_input_per_million: rate("#p-in") ?? 0, cost_output_per_million: rate("#p-out") ?? 0,
                                    cost_cache_write_per_million: rate("#p-cw"), cost_cache_hit_per_million: rate("#p-ch") })) $("#pricing-dlg").close();
  });
  $("#p-reset").addEventListener("click", async () => {
    if (!armed) { armed = true; $("#p-reset").textContent = "Click again to reset"; return; }
    if (await post("api/totals-reset", {})) $("#pricing-dlg").close();
  });

  $("#host").textContent = location.host;
  window.addEventListener("hashchange", route);
  route();
  connectState();
  connectLogs();
})();
