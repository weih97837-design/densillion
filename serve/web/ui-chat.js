(() => {
  "use strict";

  const KEY = "densillion.chat";
  const MAX_H = 200;
  const EFFORTS = ["none", "low", "medium", "high"];

  let container = null;
  let built = false;
  let root = null;
  let selEl = null, sysBtn = null, newBtn = null, sysWrap = null, sysEl = null;
  let msgsEl = null, emptyEl = null, emptyModel = null, inputEl = null, sendBtn = null;

  let online = false;
  let streaming = false;
  let aborter = null;
  let gen = 0;
  let cur = null;
  let rafId = 0;

  const state = { history: [], session_id: newId(), system: "", effort: "" };

  function newId() {
    const b = new Uint8Array(8);
    if (window.crypto && window.crypto.getRandomValues) window.crypto.getRandomValues(b);
    else for (let i = 0; i < b.length; i++) b[i] = Math.floor(Math.random() * 256);
    let s = "";
    for (let i = 0; i < b.length; i++) s += (b[i] < 16 ? "0" : "") + b[i].toString(16);
    return "web-" + s;
  }

  /* ---------- persistence ---------- */

  function load() {
    let raw = null;
    try { raw = sessionStorage.getItem(KEY); } catch (e) { return; }
    if (!raw) return;
    let o = null;
    try { o = JSON.parse(raw); } catch (e) { return; }
    if (!o || typeof o !== "object") return;
    if (Array.isArray(o.history)) {
      state.history = o.history
        .filter((m) => m && (m.role === "user" || m.role === "assistant") && typeof m.content === "string")
        .map((m) => {
          const e = { role: m.role, content: m.content };
          if (m.role === "assistant" && typeof m.reasoning_content === "string" && m.reasoning_content) {
            e.reasoning_content = m.reasoning_content;
          }
          return e;
        });
    }
    if (typeof o.session_id === "string" && o.session_id) state.session_id = o.session_id;
    if (typeof o.system === "string") state.system = o.system;
    if (EFFORTS.indexOf(o.effort) >= 0) state.effort = o.effort;
  }

  function save() {
    try {
      sessionStorage.setItem(KEY, JSON.stringify({
        history: state.history,
        session_id: state.session_id,
        system: state.system,
        effort: state.effort
      }));
    } catch (e) { /* ignore */ }
  }

  /* ---------- dom building ---------- */

  function build() {
    container = document.getElementById("v-chat");
    root = document.createElement("div");
    root.className = "c-root";
    root.innerHTML =
      '<div class="c-top">' +
        '<label class="c-field"><span class="c-lab">Reasoning</span>' +
          '<select class="c-sel">' +
            '<option value="">Default</option>' +
            '<option value="none">Off</option>' +
            '<option value="low">Low</option>' +
            '<option value="medium">Medium</option>' +
            '<option value="high">High</option>' +
          '</select>' +
        '</label>' +
        '<span class="c-spacer"></span>' +
        '<button type="button" class="btn c-sysbtn" aria-expanded="false">System prompt</button>' +
        '<button type="button" class="btn c-newbtn">New chat</button>' +
      '</div>' +
      '<div class="c-syswrap" hidden><textarea class="c-systa" rows="3" placeholder="System prompt (optional)"></textarea></div>' +
      '<div class="c-msgs"><div class="c-empty"><div class="c-empty-t">Ask something to start</div><div class="c-empty-m muted" hidden></div></div></div>' +
      '<div class="c-comp">' +
        '<textarea class="c-in" rows="1" placeholder="Message the model…"></textarea>' +
        '<button type="button" class="btn primary c-send" disabled>Send</button>' +
      '</div>';

    selEl = root.querySelector(".c-sel");
    sysBtn = root.querySelector(".c-sysbtn");
    newBtn = root.querySelector(".c-newbtn");
    sysWrap = root.querySelector(".c-syswrap");
    sysEl = root.querySelector(".c-systa");
    msgsEl = root.querySelector(".c-msgs");
    emptyEl = root.querySelector(".c-empty");
    emptyModel = root.querySelector(".c-empty-m");
    inputEl = root.querySelector(".c-in");
    sendBtn = root.querySelector(".c-send");

    selEl.addEventListener("change", () => { state.effort = selEl.value; save(); });
    sysBtn.addEventListener("click", () => {
      const willShow = sysWrap.hasAttribute("hidden");
      if (willShow) sysWrap.removeAttribute("hidden");
      else sysWrap.setAttribute("hidden", "");
      sysBtn.setAttribute("aria-expanded", willShow ? "true" : "false");
      sysBtn.classList.toggle("c-on", willShow);
      if (willShow) sysEl.focus();
    });
    sysEl.addEventListener("input", () => { state.system = sysEl.value; save(); });
    newBtn.addEventListener("click", newChat);
    sendBtn.addEventListener("click", () => { if (streaming) stop(); else send(); });
    inputEl.addEventListener("input", autoGrow);
    inputEl.addEventListener("keydown", onKey);

    built = true;
  }

  /* ---------- message nodes ---------- */

  function addUserNode(text) {
    const row = document.createElement("div");
    row.className = "c-row c-row-user";
    const b = document.createElement("div");
    b.className = "c-bubble";
    b.textContent = text;
    row.appendChild(b);
    msgsEl.appendChild(row);
    return row;
  }

  function addAsstNode() {
    const row = document.createElement("div");
    row.className = "c-row c-row-asst";
    const box = document.createElement("div");
    box.className = "c-asst";
    const det = document.createElement("details");
    det.className = "c-think";
    det.hidden = true;
    const sum = document.createElement("summary");
    sum.textContent = "Thinking";
    const pre = document.createElement("pre");
    pre.className = "c-think-body";
    det.appendChild(sum);
    det.appendChild(pre);
    const md = document.createElement("div");
    md.className = "c-md";
    const meta = document.createElement("div");
    meta.className = "c-meta";
    meta.hidden = true;
    box.appendChild(det);
    box.appendChild(md);
    box.appendChild(meta);
    row.appendChild(box);
    msgsEl.appendChild(row);
    return { row: row, det: det, pre: pre, md: md, meta: meta };
  }

  function addErrNode(text) {
    const row = document.createElement("div");
    row.className = "c-row c-row-err";
    const b = document.createElement("div");
    b.className = "c-errbox";
    b.textContent = text;
    row.appendChild(b);
    msgsEl.appendChild(row);
    return row;
  }

  function rebuild() {
    while (msgsEl.firstChild) msgsEl.removeChild(msgsEl.firstChild);
    msgsEl.appendChild(emptyEl);
    for (let i = 0; i < state.history.length; i++) {
      const m = state.history[i];
      if (m.role === "user") { addUserNode(m.content); continue; }
      const n = addAsstNode();
      if (m.reasoning_content) { n.det.hidden = false; n.pre.textContent = m.reasoning_content; }
      UI.html(n.md, m.content ? UI.md(m.content) : "");
    }
    updateEmpty();
    scrollBottom(true);
  }

  /* ---------- rendering ---------- */

  function nearBottom() {
    return msgsEl.scrollHeight - msgsEl.scrollTop - msgsEl.clientHeight < 90;
  }

  function scrollBottom(force) {
    if (force || nearBottom()) msgsEl.scrollTop = msgsEl.scrollHeight;
  }

  function schedule() {
    if (rafId) return;
    rafId = requestAnimationFrame(() => { rafId = 0; paint(); });
  }

  function paint() {
    if (!cur) return;
    const n = cur.nodes;
    const stick = nearBottom();
    if (cur.reasoning) {
      n.det.hidden = false;
      if (n.pre.textContent !== cur.reasoning) n.pre.textContent = cur.reasoning;
      if (!cur.content && !cur.opened) { n.det.open = true; cur.opened = true; }
      else if (cur.content && cur.opened) { n.det.open = false; cur.opened = false; }
    }
    UI.html(n.md, cur.content ? UI.md(cur.content) : "");
    if (stick) msgsEl.scrollTop = msgsEl.scrollHeight;
  }

  function renderFinal(c) {
    const n = c.nodes;
    if (c.reasoning) {
      n.det.hidden = false;
      n.pre.textContent = c.reasoning;
      n.det.open = false;
    }
    UI.html(n.md, c.content ? UI.md(c.content) : "");
    renderMeta(c);
  }

  function renderMeta(c) {
    const n = c.nodes;
    const u = c.usage || {};
    const t = c.timings || {};
    const d = u.prompt_tokens_details || {};
    let cached = d.cached_tokens;
    if (!UI.num(cached)) cached = t.cache_n;
    let tps = t.predicted_per_second;
    if (!UI.num(tps) && UI.num(u.completion_tokens)) {
      const secs = (Date.now() - c.t0) / 1000;
      if (secs > 0.25) tps = u.completion_tokens / secs;
    }
    // only the figures the server sent: a stopped reply usually has none
    const parts = [];
    if (c.stopped) parts.push("Stopped");
    if (UI.num(u.completion_tokens)) parts.push(UI.fmt(u.completion_tokens, 0) + " output tokens");
    if (UI.num(tps)) parts.push(UI.fmt(tps, 1) + " tok/s");
    if (UI.num(cached)) parts.push(UI.fmt(cached, 0) + " prompt tokens from cache");
    n.meta.textContent = "";
    const s = document.createElement("span");
    s.className = "c-meta-t";
    s.textContent = parts.join("  ·  ");
    const b = document.createElement("button");
    b.type = "button";
    b.className = "btn c-copy";
    b.textContent = "Copy";
    b.addEventListener("click", () => copyText(c.content, b));
    n.meta.appendChild(s);
    n.meta.appendChild(b);
    n.meta.hidden = false;
  }

  function copyText(text, btn) {
    const ok = () => {
      const old = btn.textContent;
      btn.textContent = "Copied";
      setTimeout(() => { btn.textContent = old; }, 1200);
    };
    const bad = () => {
      const old = btn.textContent;
      btn.textContent = "Copy failed";
      setTimeout(() => { btn.textContent = old; }, 1500);
    };
    const fallback = () => {
      try {
        const ta = document.createElement("textarea");
        ta.value = text || "";
        ta.setAttribute("readonly", "");
        ta.style.position = "fixed";
        ta.style.top = "-1000px";
        ta.style.opacity = "0";
        document.body.appendChild(ta);
        ta.select();
        ta.setSelectionRange(0, ta.value.length);
        document.execCommand("copy");
        document.body.removeChild(ta);
        ok();
      } catch (e) { bad(); }
    };
    if (navigator.clipboard && navigator.clipboard.writeText) {
      navigator.clipboard.writeText(text || "").then(ok, fallback);
    } else fallback();
  }

  function updateEmpty() {
    emptyEl.hidden = !(state.history.length === 0 && !streaming);
  }

  function setSendUI() {
    sendBtn.textContent = streaming ? "Stop" : "Send";
    sendBtn.classList.toggle("c-stop", streaming);
    sendBtn.disabled = streaming ? false : !online;
  }

  function autoGrow() {
    inputEl.style.height = "auto";
    const h = inputEl.scrollHeight;
    inputEl.style.height = Math.min(h, MAX_H) + "px";
  }

  /* ---------- request ---------- */

  function histEntry(m) {
    const e = { role: m.role, content: m.content || "" };
    if (m.role === "assistant" && m.reasoning_content) e.reasoning_content = m.reasoning_content;
    return e;
  }

  function buildMessages() {
    const out = [];
    if (state.system.trim()) out.push({ role: "system", content: state.system });
    for (let i = 0; i < state.history.length; i++) out.push(histEntry(state.history[i]));
    return out;
  }

  function onKey(e) {
    if (e.key !== "Enter" || e.shiftKey) return;
    if (e.isComposing || e.keyCode === 229) return;
    e.preventDefault();
    send();
  }

  async function send() {
    if (streaming) return;
    const text = inputEl.value.trim();
    if (!text) return;

    const myGen = ++gen;
    state.history.push({ role: "user", content: text });
    const userNode = addUserNode(text);
    inputEl.value = "";
    autoGrow();
    updateEmpty();
    save();

    const nodes = addAsstNode();
    cur = { nodes: nodes, content: "", reasoning: "", usage: null, timings: null, t0: Date.now(), opened: false };
    streaming = true;
    aborter = new AbortController();
    setSendUI();
    scrollBottom(true);

    const body = {
      model: UI.M && UI.M.engine ? UI.M.engine.model : undefined,
      messages: buildMessages(),
      stream: true,
      stream_options: { include_usage: true },
      session_id: state.session_id
    };
    if (state.effort) body.reasoning_effort = state.effort;

    try {
      const res = await fetch("v1/chat/completions", {
        method: "POST",
        headers: UI.headers(true),
        body: JSON.stringify(body),
        signal: aborter.signal
      });
      if (!res.ok) {
        let msg = "Request failed (" + res.status + ")";
        try {
          const j = await res.json();
          if (j && j.error && j.error.message) msg = j.error.message;
          else if (j && j.message) msg = j.message;
        } catch (e) { /* not json */ }
        throw new Error(msg);
      }
      if (!res.body) throw new Error("The server sent no response stream");
      await pump(res.body);
    } catch (err) {
      if (myGen !== gen) return;
      if (err && err.name === "AbortError") { cur.stopped = true; finish(); return; }
      fail(err, text, userNode);
      return;
    }
    if (myGen !== gen) return;
    finish();
  }

  async function pump(body) {
    const reader = body.getReader();
    const dec = new TextDecoder();
    let buf = "";
    for (;;) {
      const r = await reader.read();
      if (r.done) break;
      buf += dec.decode(r.value, { stream: true });
      let i;
      while ((i = buf.indexOf("\n\n")) >= 0) {
        const raw = buf.slice(0, i);
        buf = buf.slice(i + 2);
        if (handleEvent(raw)) return;
      }
    }
    if (buf.trim()) handleEvent(buf);
  }

  function handleEvent(raw) {
    const lines = raw.split("\n");
    for (let i = 0; i < lines.length; i++) {
      const line = lines[i];
      if (line.indexOf("data:") !== 0) continue;
      const payload = line.slice(5).trim();
      if (!payload) continue;
      if (payload === "[DONE]") return true;
      let obj = null;
      try { obj = JSON.parse(payload); } catch (e) { continue; }
      if (!obj || typeof obj !== "object") continue;
      if (obj.error) {
        const m = typeof obj.error === "string" ? obj.error : obj.error.message;
        throw new Error(m || "The server returned an error");
      }
      const ch = obj.choices && obj.choices[0];
      const d = ch && ch.delta;
      if (d && cur) {
        if (typeof d.content === "string" && d.content) cur.content += d.content;
        if (typeof d.reasoning_content === "string" && d.reasoning_content) cur.reasoning += d.reasoning_content;
      }
      if (cur && obj.usage && typeof obj.usage === "object") cur.usage = obj.usage;
      if (cur && obj.timings && typeof obj.timings === "object") cur.timings = obj.timings;
      schedule();
    }
    return false;
  }

  function pushCur() {
    const c = cur;
    const entry = { role: "assistant", content: c.content };
    if (c.reasoning) entry.reasoning_content = c.reasoning;
    state.history.push(entry);
    renderFinal(c);
  }

  function finish() {
    if (rafId) { cancelAnimationFrame(rafId); rafId = 0; }
    if (cur) {
      if (!cur.content && !cur.reasoning) cur.nodes.row.remove();
      else pushCur();
      cur = null;
    }
    streaming = false;
    aborter = null;
    setSendUI();
    updateEmpty();
    save();
    scrollBottom(true);
  }

  function fail(err, text, userNode) {
    if (rafId) { cancelAnimationFrame(rafId); rafId = 0; }
    const msg = (err && err.message) ? err.message : "Request failed";
    const partial = cur && (cur.content || cur.reasoning);
    if (partial) {
      pushCur();
      addErrNode(msg);
    } else {
      if (cur) cur.nodes.row.remove();
      const last = state.history[state.history.length - 1];
      if (last && last.role === "user") {
        state.history.pop();
        if (userNode && userNode.parentNode) userNode.parentNode.removeChild(userNode);
      }
      inputEl.value = text;
      autoGrow();
      inputEl.focus();
      addErrNode(msg);
    }
    cur = null;
    streaming = false;
    aborter = null;
    setSendUI();
    updateEmpty();
    save();
    scrollBottom(true);
  }

  function stop() {
    if (!aborter) return;
    try { aborter.abort(); } catch (e) { /* ignore */ }
  }

  function newChat() {
    gen++;
    if (aborter) { try { aborter.abort(); } catch (e) { /* ignore */ } }
    aborter = null;
    if (rafId) { cancelAnimationFrame(rafId); rafId = 0; }
    cur = null;
    streaming = false;
    state.history = [];
    state.session_id = newId();
    save();
    rebuild();
    setSendUI();
    inputEl.focus();
  }

  /* ---------- view ---------- */

  function show() {
    // built once: the messages stay in the page, so an answer that is streaming keeps its place across view changes
    if (!built) {
      build();
      container.appendChild(root);
      selEl.value = state.effort;
      sysEl.value = state.system;
      rebuild();
    }
    autoGrow();
    setSendUI();
    scrollBottom(true);
  }

  function draw(M) {
    online = M != null;
    const model = M && M.engine ? M.engine.model : null;
    const txt = typeof model === "string" && model ? "Model: " + model : "";
    if (emptyModel.textContent !== txt) emptyModel.textContent = txt;
    emptyModel.hidden = !txt;
    setSendUI();
  }

  load();
  UI.view("chat", { show: show, draw: draw });
})();
