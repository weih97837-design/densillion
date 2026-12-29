(() => {
  "use strict";

  /* ------------------------------ helpers ------------------------------ */

  const num = (v) => (UI.num(v) ? v : null);
  const esc = (s) => UI.esc(s == null ? "" : String(s));
  const arr = (v) => (Array.isArray(v) ? v : []);
  const obj = (v) => (v && typeof v === "object" ? v : {});
  const clamp = (v, lo, hi) => (v < lo ? lo : v > hi ? hi : v);
  const pctOf = (a, b) => (UI.num(a) && UI.num(b) && b > 0 ? (a / b) * 100 : null);
  const pctS = (a, b, d) => {
    const p = pctOf(a, b);
    return p == null ? "-" : UI.fmt(p, d == null ? 0 : d) + "%";
  };
  const dash = (v, d) => (UI.num(v) ? UI.fmt(v, d) : "-");
  const big = (v) => (UI.num(v) ? UI.big(v) : "-");
  const gibS = (b) => (UI.num(b) ? UI.gib(b) + " GiB" : "-");

  function clock(epochSec) {
    if (!UI.num(epochSec)) return "-";
    const d = new Date(epochSec * 1000);
    if (isNaN(d.getTime())) return "-";
    const p = (n) => (n < 10 ? "0" + n : String(n));
    return p(d.getHours()) + ":" + p(d.getMinutes()) + ":" + p(d.getSeconds());
  }

  function pcieLabel(gen) {
    if (typeof gen === "number" && isFinite(gen)) return gen.toFixed(1);
    return String(gen);
  }

  function sparkBox(cls, data, opts) {
    if (!Array.isArray(data) || !data.length) return '<div class="' + cls + ' v-chart-empty"></div>';
    return '<div class="' + cls + '">' + UI.spark(data, opts || {}) + "</div>";
  }

  function chartBox(label, data, opts) {
    return (
      '<div class="v-chart-box"><div class="v-label">' + esc(label) + "</div>" +
      sparkBox("v-chart-sm2", data, opts) + "</div>"
    );
  }

  function segBar(parts, total) {
    let t = num(total);
    if (!(t > 0)) {
      t = 0;
      for (const p of parts) {
        const v = num(p.v);
        if (v > 0) t += v;
      }
    }
    let h = '<div class="v-bar">';
    if (t > 0) {
      for (const p of parts) {
        const v = num(p.v);
        if (!(v > 0)) continue;
        const w = clamp((v / t) * 100, 0, 100);
        h += '<span class="v-seg ' + p.cls + '" style="width:' + w.toFixed(2) + '%"></span>';
      }
    }
    return h + "</div>";
  }

  function legend(items) {
    let h = '<div class="v-legend">';
    for (const it of items) {
      h +=
        '<div><span class="v-sw ' + it.cls + '"></span><span class="v-lg">' + esc(it.label) +
        "</span><b>" + esc(it.value) + "</b></div>";
    }
    return h + "</div>";
  }

  function trackBar(p, cls) {
    const w = p == null ? 0 : clamp(p, 0, 100);
    return '<div class="v-track"><div class="v-fill ' + (cls || "") + '" style="width:' + w.toFixed(2) + '%"></div></div>';
  }

  function tier(label, detail, p, cls) {
    let h =
      '<div class="v-tier"><div class="v-tier-row"><span class="v-tn">' + esc(label) +
      '</span><span class="v-td">' + esc(detail) + "</span></div>";
    if (p != null) h += trackBar(p, cls);
    return h + "</div>";
  }

  function stat(label, valueHtml, chartHtml, sub) {
    return (
      '<div class="v-stat"><div class="v-label">' + esc(label) + '</div>' +
      '<div class="v-stat-v">' + valueHtml + "</div>" +
      (chartHtml || "") +
      (sub ? '<div class="v-stat-sub">' + esc(sub) + "</div>" : "") +
      "</div>"
    );
  }

  const STATES = {
    decoding: { word: "Generating", cls: "v-s-gen", pill: "v-pill-gen", color: "var(--accent)" },
    prefill: { word: "Reading", cls: "v-s-read", pill: "v-pill-read", color: "var(--warn)" },
    preempted: { word: "Waiting", cls: "v-s-wait", pill: "v-pill-wait", color: "var(--accent-mid)" },
    idle: { word: "Idle", cls: "v-s-idle", pill: "v-pill-idle", color: "var(--ink-3)" }
  };
  const stateOf = (s) => STATES[s && s.state] || STATES.idle;

  function gpuSummary(M) {
    const gpus = arr(obj(M && M.hardware).gpus).map(obj);
    if (!gpus.length) return null;
    let util = 0, un = 0, power = 0, limit = 0, temp = null;
    for (const g of gpus) {
      const u = num(g.util);
      if (u != null) { util += u; un++; }
      const p = num(g.power);
      if (p != null) power += p;
      const l = num(g.power_limit);
      if (l != null) limit += l;
      const t = num(g.temp);
      if (t != null && (temp == null || t > temp)) temp = t;
    }
    const st = arr(obj(M && M.hardware_static).gpus).map(obj);
    let name = gpus.length + " GPUs";
    if (gpus.length === 1) {
      const f = st.find((x) => x.index === gpus[0].index);
      if (f && f.name) name = String(f.name);
    }
    return {
      util: un ? util / un : null,
      power: power > 0 ? power : null,
      limit: limit > 0 ? limit : null,
      temp: temp,
      name: name
    };
  }

  function vramParts(g) {
    const vp = obj(g.vram_parts);
    const total = num(g.mem_total) || 0;
    const used = num(g.mem_used) || 0;
    let experts = num(vp.experts) || 0;
    let kv = num(vp.kv) || 0;
    let other = num(vp.other) || 0;
    if (experts + kv + other < used) other += used - (experts + kv + other);
    return { total: total, used: used, experts: experts, kv: kv, other: other, free: Math.max(0, total - used), split: g.vram_parts != null, hasKv: num(vp.kv) != null };
  }

  function vramBar(p) {
    if (!(p.total > 0)) return '<div class="v-note">No GPU memory reported</div>';
    return segBar(
      [
        { v: p.experts, cls: "v-seg-exp" },
        { v: p.kv, cls: "v-seg-kv" },
        { v: p.other, cls: "v-seg-oth" },
        { v: p.free, cls: "v-seg-free" }
      ],
      p.total
    );
  }

  function vramLegend(p) {
    const items = [];
    if (p.split) items.push({ label: "Experts", value: gibS(p.experts), cls: "v-seg-exp" });
    if (p.split && p.hasKv) items.push({ label: "KV cache", value: gibS(p.kv), cls: "v-seg-kv" });
    items.push({ label: p.split ? "Other" : "In use", value: gibS(p.other), cls: "v-seg-oth" });
    items.push({ label: "Free", value: gibS(p.free), cls: "v-seg-free" });
    return legend(items);
  }

  /* ------------------------------ overview ------------------------------ */

  function ringHtml(s) {
    const st = stateOf(s);
    const p = pctOf(s.ctx_used, s.n_ctx);
    const frac = p == null ? 0 : clamp(p / 100, 0, 1);
    const R = 32, C = 2 * Math.PI * R;
    const tok = st.cls === "v-s-gen" && UI.num(s.tok_s) ? UI.fmt(s.tok_s, 0) + " tok/s" : "—";
    return (
      '<div class="v-ring">' +
      '<svg viewBox="0 0 76 76" width="76" height="76" aria-hidden="true">' +
      '<circle cx="38" cy="38" r="32" fill="none" stroke="var(--track)" stroke-width="6"></circle>' +
      '<circle cx="38" cy="38" r="32" fill="none" stroke="' + st.color + '" stroke-width="6" stroke-linecap="round" ' +
      'stroke-dasharray="' + (frac * C).toFixed(1) + " " + C.toFixed(1) + '" transform="rotate(-90 38 38)"></circle>' +
      '<text x="38" y="42" text-anchor="middle" font-size="13" font-weight="600" fill="var(--ink)">' +
      Math.round(frac * 100) + "%</text></svg>" +
      '<div class="v-ring-n">Slot ' + esc(s.id == null ? "?" : s.id) + "</div>" +
      '<div class="v-ring-s ' + st.cls + '">' + esc(st.word) + "</div>" +
      '<div class="v-ring-t' + (tok === "—" ? "" : " v-on") + '">' + esc(tok) + "</div>" +
      "</div>"
    );
  }

  // the conversation cache's tier facts, from /metrics' `conversation` (the engine's CONV figures) beside the
  // configured sizes and the engine's own resolved ones: a format that starts a tier by default (32 GiB of
  // page-locked RAM, a 128 GiB disk tier) is on at those sizes even when the config never mentions the tier - the
  // INFO line's conversation_cache_mib for the RAM tier, the CONV line's disk_budget (bytes) for the disk, over the
  // seeded MiB. A tier whose every figure is missing is unknown: the page says nothing about it.
  function tierFacts(M) {
    const conv = obj(M.conversation), eng = obj(M.engine);
    const ramMib = num(eng.conversation_cache_mib) ?? num(conv.cache_mib);
    const diskCap = num(conv.disk_budget) && conv.disk_budget > 0 ? conv.disk_budget
                  : num(conv.disk_mib) && conv.disk_mib > 0 ? conv.disk_mib * 1048576 : null;
    const diskSeeded = num(conv.disk_mib) != null;
    return {
      ramKnown: ramMib != null,
      ramOff: ramMib != null && !(ramMib > 0 && (num(conv.cache_slots) ?? 4) > 0),
      ramCap: ramMib != null && ramMib > 0 ? ramMib * 1048576 : null,
      ramUsed: num(conv.bytes),
      ramParked: num(conv.parked),
      diskKnown: conv.disk_files !== undefined || diskCap != null || diskSeeded,
      diskOff: diskCap == null && diskSeeded ? conv.disk_mib <= 0 : false,
      diskCap,
      diskUsed: num(conv.disk_counted) ?? num(conv.disk_bytes),
      diskFiles: num(conv.disk_files),
    };
  }

  function memoryPanel(M) {
    const hw = obj(M.hardware);
    const gpus = arr(hw.gpus).map(obj);
    const st = arr(obj(M.hardware_static).gpus).map(obj);
    let total = 0, used = 0, experts = 0, kv = 0, other = 0;
    for (const g of gpus) {
      const t = num(g.mem_total); if (t) total += t;
      const u = num(g.mem_used); if (u) used += u;
      const vp = obj(g.vram_parts);
      const e = num(vp.experts); if (e) experts += e;
      const k = num(vp.kv); if (k) kv += k;
      const o = num(vp.other); if (o) other += o;
    }
    if (experts + kv + other < used) other += used - (experts + kv + other);
    const free = Math.max(0, total - used);

    let sub = "";
    if (gpus.length === 1) {
      const g = gpus[0];
      const f = st.find((x) => x.index === g.index) || {};
      const nm = f.name ? String(f.name) : "GPU " + (g.index == null ? "?" : g.index);
      const gen = g.pcie_gen, wid = num(g.pcie_width);
      sub = nm + (total > 0 ? " · " + UI.gib(total) + " GiB" : "") +
        (gen != null && wid != null ? " · PCIe " + pcieLabel(gen) + " x" + UI.fmt(wid, 0) : "");
    } else if (gpus.length > 1) {
      sub = gpus.length + " GPUs" + (total > 0 ? " · " + UI.gib(total) + " GiB" : "");
    }

    const p = { total: total, used: used, experts: experts, kv: kv, other: other, free: free,
      split: gpus.some((g) => g.vram_parts != null), hasKv: gpus.some((g) => num(obj(g.vram_parts).kv) != null) };

    const slots = arr(M.slots).map(obj);
    let held = 0;
    for (const s of slots) {
      const u = num(s.ctx_used);
      if (u != null && u > 0) held++;
    }
    const dc = tierFacts(M);

    let tiers = "";
    if (slots.length) {
      tiers += tier("GPU", UI.fmt(held, 0) + (held === 1 ? " live conversation" : " live conversations"), null, "");
    }
    if (dc.ramOff) tiers += tier("RAM", "off", null, "");
    else if (dc.ramKnown || UI.num(dc.ramParked) || UI.num(dc.ramUsed)) {
      const bits = [];
      if (UI.num(dc.ramParked)) bits.push(UI.fmt(dc.ramParked, 0) + " parked");
      const used = dc.ramUsed ?? 0;
      const p = pctOf(used, dc.ramCap);
      bits.push(dc.ramCap != null ? UI.gib(used) + " of " + UI.gib(dc.ramCap) + " GiB · " + UI.fmt(p, 0) + "%"
                                  : UI.gib(used) + " GiB");
      tiers += tier("RAM", bits.join(" · "), p, "v-fill-soft");
    }
    if (dc.diskOff) tiers += tier("SSD", "off", null, "");
    else if (dc.diskKnown) {
      const used = dc.diskUsed ?? 0;
      const p = pctOf(used, dc.diskCap);
      const bits = [dc.diskCap != null ? UI.gib(used) + " of " + UI.gib(dc.diskCap) + " GiB · " + UI.fmt(p, 0) + "%"
                                       : UI.gib(used) + " GiB"];
      if (UI.num(dc.diskFiles)) bits.push(UI.fmt(dc.diskFiles, 0) + (dc.diskFiles === 1 ? " file" : " files"));
      tiers += tier("SSD", bits.join(" · "), p, "v-fill-soft");
    }
    if (!tiers) tiers = '<div class="v-note">No conversation cache</div>';

    return (
      '<div class="card v-pad">' +
      '<div class="v-h">Memory' + (sub ? "<small>" + esc(sub) + "</small>" : "") + "</div>" +
      vramBar(p) + vramLegend(p) +
      '<div class="v-h v-h2">Conversation cache</div>' + tiers +
      "</div>"
    );
  }

  function requestsPanel(M) {
    // the running requests come from their slots; the finished ones, newest first, from the history
    const running = arr(M.slots).map(obj).filter((s) => s.is_processing).map((s) => ({
      time: s.started, client: s.client, slot: s.id, prompt_tokens: s.prompt_tokens, reused: s.reused,
      output_tokens: s.generated, decode_tok_s: s.state === "prefill" ? null : s.tok_s, reading: s.state === "prefill", live: true,
    }));
    const rows = running.concat(arr(M.requests).map(obj)).slice(0, Math.max(6, running.length));
    const fact = (name, value) => "<span>" + name + " <b>" + value + "</b></span>";

    // two lines each, wrapping as needed: nothing to scroll sideways to
    let body = "";
    for (const r of rows) {
      const status = r.live
        ? '<span class="v-stt ' + (r.reading ? "v-stt-read" : "v-stt-run") + '"><span class="v-dot"></span>' + (r.reading ? "Reading" : "Running") + "</span>"
        : '<span class="v-fin">' + esc(r.finish == null ? "-" : r.finish) + "</span>";
      body +=
        '<div class="v-req">' +
        '<div class="v-req-top">' +
        '<span class="v-req-time">' + (UI.num(r.time) ? esc(clock(r.time)) : "-") + "</span>" +
        '<span class="v-req-ip">' + esc(r.client == null ? "-" : r.client) + "</span>" +
        '<span class="v-req-st">' + status + "</span>" +
        "</div>" +
        '<div class="v-req-facts">' +
        fact("Slot", UI.num(r.slot) ? esc(r.slot) : "-") +
        fact("Prompt", dash(r.prompt_tokens, 0)) +
        fact("Reused", pctS(r.reused, r.prompt_tokens)) +
        fact("Output", dash(r.output_tokens, 0)) +
        fact("Tok/s", dash(r.decode_tok_s, 0)) +
        "</div></div>";
    }

    return (
      '<div class="card v-pad">' +
      '<div class="v-h">Recent requests</div>' +
      (body || '<div class="v-note">No requests yet</div>') +
      "</div>"
    );
  }

  function footerHtml(M) {
    const t = obj(M.totals);
    const parts = [];
    if (UI.num(t.since)) parts.push("Since " + esc(clock(t.since)));
    if (UI.num(t.requests)) parts.push("<b>" + UI.fmt(t.requests, 0) + "</b> requests");
    if (UI.num(t.prompt)) {
      const rp = pctOf(t.reused, t.prompt);
      parts.push("<b>" + UI.big(t.prompt) + "</b> prompt tokens" + (rp == null ? "" : " (<b>" + UI.fmt(rp, 0) + "%</b> reused)"));
    }
    if (UI.num(t.written)) parts.push("<b>" + UI.big(t.written) + "</b> output tokens");
    if (UI.num(t.cost_usd) && t.cost_usd > 0) parts.push("<b>$" + UI.fmt(t.cost_usd, 2) + "</b> spent");
    const line = parts.length ? parts.join(" · ") : "No requests recorded yet";
    return (
      '<div class="v-foot"><span class="muted">' + line + "</span>" +
      '<button class="btn" data-act="pricing">Pricing</button></div>'
    );
  }

  function overviewHtml(M) {
    const live = obj(M.live);
    const hist = obj(M.history);
    const slots = arr(M.slots).map(obj);
    const reqs = arr(M.requests).map(obj);

    /* hero */
    let heroVal = "-", heroSub = "tok/s";
    if (live.state === "generating" && UI.num(live.tok_s)) {
      heroVal = UI.fmt(live.tok_s, 0);
      heroSub = "tok/s total across slots";
    } else if (reqs.length && UI.num(reqs[0].decode_tok_s)) {
      heroVal = UI.fmt(reqs[0].decode_tok_s, 0);
      heroSub = "tok/s · last request";
    }

    let preVal = "-", preSub = "";
    if (live.state === "reading" && UI.num(live.prefill_tok_s_mean)) {
      preVal = UI.fmt(live.prefill_tok_s_mean, 0);
    } else {
      for (const r of reqs) {
        const p = num(r.prompt_tokens), u = num(r.reused), ms = num(r.prompt_ms);
        const fresh = (p == null ? 0 : p) - (u == null ? 0 : u);
        if (fresh >= 512 && ms != null && ms > 0) {
          preVal = UI.fmt(fresh / (ms / 1000), 0);
          preSub = "last read";
          break;
        }
      }
    }

    const sl = obj(live.slots);
    const totalSlots = num(sl.total), activeSlots = num(sl.active);
    const queued = num(sl.queue_depth) != null ? num(sl.queue_depth) : num(live.queued);
    let slotsVal = "-";
    if (activeSlots != null && totalSlots != null) slotsVal = UI.fmt(activeSlots, 0) + " <small>of " + UI.fmt(totalSlots, 0) + " busy</small>";
    else if (activeSlots != null) slotsVal = UI.fmt(activeSlots, 0) + " <small>busy</small>";
    const slotsSub = queued != null ? UI.fmt(queued, 0) + " queued" : "";

    const gs = gpuSummary(M);
    let gpuVal = "-", gpuSub = "";
    if (gs) {
      if (gs.util != null) gpuVal = UI.fmt(gs.util, 0) + "% <small>" + esc(gs.name) + "</small>";
      const bits = [];
      if (gs.power != null && gs.limit != null) bits.push(UI.fmt(gs.power, 0) + " W of " + UI.fmt(gs.limit, 0) + " W");
      else if (gs.power != null) bits.push(UI.fmt(gs.power, 0) + " W");
      if (gs.temp != null) bits.push(UI.fmt(gs.temp, 0) + " °C");
      gpuSub = bits.join(" · ");
    }

    const hero =
      '<section class="card v-pad v-hero">' +
      '<div class="v-hero-l">' +
      '<div class="v-label">Decode throughput · last 60 s</div>' +
      '<div class="v-big">' + heroVal + "<small>" + esc(heroSub) + "</small></div>" +
      sparkBox("v-chart", arr(hist.tok_s), { area: true, color: "var(--accent)" }) +
      "</div>" +
      '<div class="v-hero-r">' +
      stat("Prefill", preVal + " <small>tok/s</small>",
        sparkBox("v-chart-sm", arr(hist.prefill_tok_s_mean), { color: "var(--accent-mid)" }), preSub) +
      stat("Slots", slotsVal, "", slotsSub) +
      stat("GPU load", gpuVal, "", gpuSub) +
      "</div></section>";

    /* rings */
    const maxCtx = num(obj(M.engine).max_context);
    let rings;
    if (!slots.length) rings = '<div class="v-note">No model loaded</div>';
    else rings = '<div class="v-rings">' + slots.map(ringHtml).join("") + "</div>";
    const ringsCard =
      '<section class="card v-pad">' +
      '<div class="v-label">Slots · context fill' + (maxCtx != null ? " of " + UI.fmt(maxCtx, 0) : "") + "</div>" +
      rings + "</section>";

    return (
      '<div class="v-page">' + hero + ringsCard +
      '<div class="v-cols">' + memoryPanel(M) + requestsPanel(M) + "</div>" +
      footerHtml(M) + "</div>"
    );
  }

  /* ------------------------------- slots -------------------------------- */

  function slotCard(s, hist) {
    const st = stateOf(s);
    const used = num(s.ctx_used), nctx = num(s.n_ctx);
    const reused = num(s.reused) || 0;

    let bar = '<div class="v-bar v-bar-ctx">';
    if (UI.num(used) && UI.num(nctx) && nctx > 0) {
      const soft = clamp((Math.min(reused, used) / nctx) * 100, 0, 100);
      const rest = clamp(((used - Math.min(reused, used)) / nctx) * 100, 0, 100);
      if (soft > 0) bar += '<span class="v-seg v-seg-soft" style="width:' + soft.toFixed(2) + '%"></span>';
      if (rest > 0) bar += '<span class="v-seg v-seg-acc" style="width:' + rest.toFixed(2) + '%"></span>';
    }
    bar += "</div>";

    const ctxNum = UI.num(used) && UI.num(nctx) ? UI.fmt(used, 0) + " / " + UI.fmt(nctx, 0) : "-";

    const facts = [];
    if (s.path) facts.push(["Endpoint", String(s.path)]);
    if (UI.num(s.prompt_tokens)) facts.push(["Prompt", UI.fmt(s.prompt_tokens, 0) + " tokens"]);
    if (s.state === "prefill") {
      const p = pctOf(s.prefill_done, s.prompt_tokens);
      if (p != null) facts.push(["Read", UI.fmt(p, 0) + "%"]);
    }
    if (UI.num(s.generated)) {
      facts.push(["Generated", UI.fmt(s.generated, 0) + (UI.num(s.max_tokens) ? " of " + UI.fmt(s.max_tokens, 0) : "")]);
    }
    if (UI.num(s.ttft_s)) facts.push(["First token", UI.fmt(s.ttft_s, 2) + " s"]);
    const acc = pctOf(s.drafts_accepted, s.drafts_offered);
    if (acc != null) facts.push(["Drafts accepted", UI.fmt(acc, 0) + "%"]);

    const series = slotSeries(hist, s);
    const tok = UI.num(s.tok_s) ? UI.fmt(s.tok_s, 0) + " <small>tok/s</small>" : '<span class="muted">—</span>';

    return (
      '<div class="card v-pad v-slot">' +
      '<div class="v-slot-main">' +
      '<div class="v-slot-id">Slot ' + esc(s.id == null ? "?" : s.id) + "</div>" +
      '<div class="v-pill ' + st.pill + '">' + esc(st.word) + "</div>" +
      '<div class="v-ctx">' + bar + '<div class="v-ctx-num">' + esc(ctxNum) + "</div></div>" +
      '<div class="v-slot-tok' + (st.cls === "v-s-gen" && UI.num(s.tok_s) ? " v-on" : "") + '">' + tok + "</div>" +
      sparkBox("v-slot-spark", series, { color: "var(--accent-mid)" }) +
      "</div>" +
      (facts.length
        ? '<div class="v-slot-facts">' + facts.map((f) =>
            '<span class="v-fact"><span class="v-fk">' + esc(f[0]) + '</span><span class="v-fv">' + esc(f[1]) + "</span></span>"
          ).join("") + "</div>"
        : "") +
      "</div>"
    );
  }

  function slotSeries(hist, s) {
    const a = arr(hist.slot_tok_s);
    const id = num(s.id);
    if (id != null && a[id]) return arr(a[id]);
    return null;
  }

  function queueTable(q) {
    let body = "";
    for (const r0 of q) {
      const r = obj(r0);
      const waited = UI.num(r.waited_s) ? UI.dur(r.waited_s * 1000) : "-";
      body +=
        "<tr>" +
        '<td class="v-ep">' + esc(r.api == null ? "-" : r.api) + "</td>" +
        '<td class="v-n">' + dash(r.prompt_tokens, 0) + "</td>" +
        '<td class="v-n">' + esc(waited) + "</td>" +
        "</tr>";
    }
    return (
      '<div class="card v-pad">' +
      '<div class="v-h">Queue <small>' + UI.fmt(q.length, 0) + " waiting</small></div>" +
      '<div class="v-scroll"><table class="v-table"><thead><tr>' +
      "<th>API</th><th class=\"v-n\">Prompt tokens</th><th class=\"v-n\">Waited</th>" +
      '</tr></thead><tbody>' + body + "</tbody></table></div></div>"
    );
  }

  function slotsHtml(M) {
    const slots = arr(M.slots).map(obj);
    const hist = obj(M.history);
    let html = '<div class="v-page">';
    if (!slots.length) html += '<div class="card v-pad"><div class="v-note">No model loaded</div></div>';
    else for (const s of slots) html += slotCard(s, hist);
    const q = arr(obj(M.live).queue);
    if (q.length) html += queueTable(q);
    return html + "</div>";
  }

  /* ------------------------------ hardware ------------------------------ */

  function gpuCard(g, h, st, engine) {
    const idx = g.index;
    const f = st.find((x) => x.index === idx) || {};
    const name = f.name ? String(f.name) : "GPU " + (idx == null ? "?" : idx);
    const util = num(g.util), power = num(g.power), limit = num(g.power_limit), temp = num(g.temp);
    const gen = g.pcie_gen, wid = num(g.pcie_width);
    let pcie = "";
    if (gen != null && wid != null) pcie = "PCIe " + pcieLabel(gen) + " x" + UI.fmt(wid, 0);
    else if (gen != null) pcie = "PCIe " + pcieLabel(gen);
    else if (wid != null) pcie = "x" + UI.fmt(wid, 0);

    const p = vramParts(g);

    const stats = [];
    if (power != null) stats.push("<b>" + UI.fmt(power, 0) + " W</b>" + (limit != null ? " of " + UI.fmt(limit, 0) + " W" : "") + " power");
    if (temp != null) stats.push("<b>" + UI.fmt(temp, 0) + " °C</b> temperature");
    if (pcie) stats.push("<b>" + esc(pcie) + "</b>");
    if (UI.num(g.mem_total)) stats.push("<b>" + UI.gib(g.mem_total) + " GiB</b> VRAM");

    const es = num(g.expert_slots), et = num(obj(engine).expert_total);
    let expertsBlock = "";
    if (es != null || et != null) {
      const txt = es != null && et != null
        ? UI.fmt(es, 0) + " of " + UI.fmt(et, 0)
        : es != null ? UI.fmt(es, 0) : "-";
      expertsBlock =
        '<div class="v-tier"><div class="v-tier-row"><span class="v-tn">Experts in VRAM</span>' +
        '<span class="v-td">' + esc(txt) + "</span></div>" + trackBar(pctOf(es, et)) + "</div>";
    }

    return (
      '<div class="card v-pad v-gpu">' +
      '<div class="v-gpu-head"><div>' +
      '<div class="v-gpu-name">' + esc(name) + "</div>" +
      '<div class="v-label">GPU ' + esc(idx == null ? "?" : idx) + (pcie ? " · " + esc(pcie) : "") + "</div>" +
      "</div>" +
      '<div class="v-gpu-load"><div class="v-gpu-pct">' + (util == null ? "-" : UI.fmt(util, 0) + "%") + "</div>" +
      '<div class="v-label">load</div></div></div>' +
      (stats.length ? '<div class="v-gpu-stats">' + stats.map((s) => "<span>" + s + "</span>").join("") + "</div>" : "") +
      '<div class="v-charts">' +
      chartBox("Utilization", h ? arr(h.util) : null, { area: true, color: "var(--accent)" }) +
      chartBox("Power", h ? arr(h.power) : null, { color: "var(--accent-mid)" }) +
      chartBox("Temperature", h ? arr(h.temp) : null, { color: "var(--accent-soft)" }) +
      "</div>" +
      '<div class="v-h v-h2">VRAM</div>' + vramBar(p) + vramLegend(p) +
      expertsBlock +
      "</div>"
    );
  }

  function systemCard(hw, engine) {
    const cpu = num(hw.cpu);
    const rt = num(hw.ram_total), ru = num(hw.ram_used);
    const rp = obj(hw.ram_parts);
    let experts = num(rp.experts) || 0, kv = num(rp.kv) || 0, ngram = num(rp.ngram) || 0, cache = num(rp.page_cache) || 0,
      conv = num(rp.conversation) || 0, other = num(rp.other) || 0;
    if (hw.ram_parts == null) {   // no split from the server (Windows): the engine's own counts
      const eng = obj(engine);
      experts = Math.min(ru || 0, (num(eng.ram_experts_mib) || 0) * 1048576);
      kv = Math.min(Math.max(0, (ru || 0) - experts), (num(eng.ram_kv_mib) || 0) * 1048576);
      ngram = Math.min(Math.max(0, (ru || 0) - experts - kv), (num(eng.ram_ngram_mib) || 0) * 1048576);
      conv = Math.min(Math.max(0, (ru || 0) - experts - kv - ngram), num(hw.conversation_bytes) || 0);
    }
    const parts = experts + kv + ngram + conv + cache + other;
    const used = ru != null ? ru : parts;
    if (ru != null && parts < ru) other += ru - parts;
    const free = rt != null ? Math.max(0, rt - used) : 0;

    let bar;
    if (rt != null && rt > 0) {
      bar = segBar(
        [
          { v: experts, cls: "v-seg-exp" },
          { v: ngram, cls: "v-seg-ng" },
          { v: kv, cls: "v-seg-kv" },
          { v: conv, cls: "v-seg-cv" },
          { v: cache, cls: "v-seg-pc" },
          { v: other, cls: "v-seg-oth" },
          { v: free, cls: "v-seg-free" }
        ],
        rt
      );
    } else {
      bar = '<div class="v-note">No system memory reported</div>';
    }

    const items = [];
    if (hw.ram_parts != null || experts > 0) items.push({ label: "Experts", value: gibS(experts), cls: "v-seg-exp" });
    if (ngram > 0) items.push({ label: "N-gram", value: gibS(ngram), cls: "v-seg-ng" });
    if (kv > 0) items.push({ label: "KV cache", value: gibS(kv), cls: "v-seg-kv" });
    if (conv > 0) items.push({ label: "Conversation cache", value: gibS(conv), cls: "v-seg-cv" });
    if (hw.ram_parts != null) items.push({ label: "Page cache", value: gibS(cache), cls: "v-seg-pc" });
    items.push({ label: items.length ? "Other" : "In use", value: gibS(other), cls: "v-seg-oth" });
    items.push({ label: "Free", value: gibS(free), cls: "v-seg-free" });
    const legendHtml = legend(items);

    return (
      '<div class="card v-pad">' +
      '<div class="v-h">System' + (rt != null ? "<small>" + esc(UI.gib(rt)) + " GiB RAM</small>" : "") + "</div>" +
      '<div class="v-gpu-stats">' +
      (cpu != null ? "<span><b>" + UI.fmt(cpu, 0) + "%</b> CPU</span>" : "") +
      (ru != null ? "<span><b>" + UI.gib(ru) + " GiB</b> in use</span>" : "") +
      "</div>" +
      '<div class="v-h v-h2">RAM</div>' + bar + legendHtml +
      "</div>"
    );
  }

  // what is being read from disk now (model weights and the cache's files)
  function diskReads(hw) {
    const hist = arr(hw.disk_hist);
    return '<div class="v-h v-h2">Disk reads · ' + (UI.num(hw.disk_read_mb) ? UI.fmt(hw.disk_read_mb, 1) : "-") + " MB/s</div>" +
      (hist.length ? '<div class="v-chart-sm2">' + UI.spark(hist, { max: 10 }) + "</div>" : "");
  }

  // the SSD tier of the conversation cache, from /metrics' `conversation` figures (what its budget governs, the
  // files it keeps) beside its cap; the disk reads beside it stay the telemetry's own
  function ssdCard(M) {
    const hw = obj(M.hardware);
    const dc = tierFacts(M);
    if (!dc.diskKnown || dc.diskOff) {
      const word = dc.diskOff ? "off" : "No disk cache reported";
      return '<div class="card v-pad"><div class="v-h">SSD conversation cache</div><div class="v-note">' + esc(word) + "</div>" + diskReads(hw) + "</div>";
    }
    const used = dc.diskUsed ?? 0;
    const p = pctOf(used, dc.diskCap);
    const bits = [dc.diskCap != null ? UI.gib(used) + " of " + UI.gib(dc.diskCap) + " GiB used · " + UI.fmt(p, 0) + "%"
                                     : UI.gib(used) + " GiB used"];
    if (UI.num(dc.diskFiles)) bits.push(UI.fmt(dc.diskFiles, 0) + (dc.diskFiles === 1 ? " file" : " files"));

    return (
      '<div class="card v-pad">' +
      '<div class="v-h">SSD conversation cache</div>' +
      tier("Disk", bits.join(" · "), p, "v-fill-soft") +
      diskReads(hw) +
      "</div>"
    );
  }

  function hardwareHtml(M) {
    const hw = obj(M.hardware);
    const gpus = arr(hw.gpus).map(obj);
    const st = arr(obj(M.hardware_static).gpus).map(obj);
    const hist = arr(obj(M.history).gpus).map(obj);
    const engine = obj(M.engine);
    const map = new Map();
    for (const h of hist) if (h && h.index != null) map.set(h.index, h);

    let html = '<div class="v-page">';
    if (!gpus.length) html += '<div class="card v-pad"><div class="v-note">No GPU reported</div></div>';
    else {
      html += '<div class="v-gpus">';
      for (const g of gpus) html += gpuCard(g, map.get(g.index), st, engine);
      html += "</div>";
    }
    html += systemCard(hw, engine);
    html += ssdCard(M);
    return html + "</div>";
  }

  /* ------------------------------- views -------------------------------- */

  const container = (name) => document.getElementById("v-" + name);

  function bind(el, handler) {
    if (!el || el.dataset.vbound) return;
    el.dataset.vbound = "1";
    el.addEventListener("click", handler);
  }

  function offline(el) {
    UI.html(el, '<div class="v-page"><div class="card v-pad"><div class="v-note">Waiting for data…</div></div></div>');
  }

  UI.view("overview", {
    show() {
      bind(container("overview"), (e) => {
        if (!e.target || !e.target.closest) return;
        const b = e.target.closest("[data-act='pricing']");
        if (b) UI.openPricing();
      });
    },
    draw(M) {
      const el = container("overview");
      if (!el) return;
      if (!M) return offline(el);
      UI.html(el, overviewHtml(M));
    }
  });

  UI.view("slots", {
    draw(M) {
      const el = container("slots");
      if (!el) return;
      if (!M) return offline(el);
      UI.html(el, slotsHtml(M));
    }
  });

  UI.view("hardware", {
    draw(M) {
      const el = container("hardware");
      if (!el) return;
      if (!M) return offline(el);
      UI.html(el, hardwareHtml(M));
    }
  });
})();
