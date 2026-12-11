const GROUPS = [
  { id: "merged", label: "Merged", sources: ["merged"] },
  { id: "climate", label: "Climate models & papers", sources: ["climatepub4kg", "crosswalk"] },
  { id: "nasa", label: "NASA observations", sources: ["nasa-gesdisc"] },
  { id: "esgf", label: "ESGF runs", sources: ["esgf"] },
];
const SOURCE_LABEL = {
  climatepub4kg: "ClimatePub4KG", crosswalk: "CF→GCMD crosswalk", "nasa-gesdisc": "NASA KG",
  esgf: "ESGF", merged: "Merged",
};
const AGENT_LABEL = { climate: "ClimatePub4KG agent", nasa: "NASA agent", esgf: "ESGF agent", merge: "Join" };

const state = { conversationId: null, tables: new Map(), visible: [], activeGroup: "merged", busy: false };
const $ = (id) => document.getElementById(id);

// ─── Rendering helpers ──────────────────────────────────────────────────────
const escapeHtml = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));

function inline(text) {
  return escapeHtml(text)
    .replace(/`([^`]+)`/g, "<code>$1</code>")
    .replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>")
    .replace(/(^|[^*])\*([^*\n]+)\*/g, "$1<em>$2</em>")
    .replace(/\[([^\]]+)\]\((https?:[^)\s]+)\)/g, '<a href="$2" target="_blank" rel="noopener">$1</a>')
    .replace(/\[(T\d+(?:\s*,\s*T\d+)*)\]/g, (_, refs) => refs.split(/\s*,\s*/)
      .map((ref) => `<button class="tref" data-table="${ref.slice(1)}">${ref}</button>`).join(" "));
}

function markdown(text) {
  const out = [];
  let list = null;
  const close = () => { if (list) { out.push(`</${list}>`); list = null; } };
  for (const raw of String(text || "").split("\n")) {
    const line = raw.trimEnd();
    let m;
    if ((m = line.match(/^#{1,4}\s+(.*)/))) { close(); out.push(`<h4>${inline(m[1])}</h4>`); }
    else if ((m = line.match(/^\s*[-*]\s+(.*)/))) { if (list !== "ul") { close(); out.push("<ul>"); list = "ul"; } out.push(`<li>${inline(m[1])}</li>`); }
    else if ((m = line.match(/^\s*\d+\.\s+(.*)/))) { if (list !== "ol") { close(); out.push("<ol>"); list = "ol"; } out.push(`<li>${inline(m[1])}</li>`); }
    else if (!line.trim()) { close(); }
    else { close(); out.push(`<p>${inline(line)}</p>`); }
  }
  close();
  return out.join("");
}

function el(tag, className, html) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (html !== undefined) node.innerHTML = html;
  return node;
}

const scrollChat = () => { const m = $("messages"); m.scrollTop = m.scrollHeight; };

// ─── Tables ─────────────────────────────────────────────────────────────────
function toCsv(table) {
  const cell = (v) => {
    const s = v === null || v === undefined ? "" : String(v);
    return /[",\n]/.test(s) ? `"${s.replace(/"/g, '""')}"` : s;
  };
  return [table.columns, ...table.rows].map((r) => r.map(cell).join(",")).join("\n");
}

function download(table) {
  const blob = new Blob([toCsv(table)], { type: "text/csv" });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = `T${table.id}_${table.source}_${table.title.replace(/[^a-z0-9]+/gi, "_").slice(0, 60)}.csv`;
  document.body.appendChild(a);
  a.click();
  setTimeout(() => { URL.revokeObjectURL(a.href); a.remove(); }, 500);
}

const groupOf = (table) => GROUPS.find((g) => g.sources.includes(table.source))?.id || "climate";

function renderTabs() {
  const tabs = $("tabs");
  tabs.innerHTML = "";
  for (const group of GROUPS) {
    const count = state.visible.filter((id) => groupOf(state.tables.get(id)) === group.id).length;
    const tab = el("button", `tab${state.activeGroup === group.id ? " active" : ""}`, `${group.label} <span>${count}</span>`);
    tab.onclick = () => { state.activeGroup = group.id; renderResults(); };
    tabs.appendChild(tab);
  }
  $("export-all").disabled = state.visible.length === 0;
}

function renderTable(table) {
  const card = el("article", "table-card");
  card.id = `table-${table.id}`;
  const head = el("div", "table-head");
  head.appendChild(el("div", "", `<span class="badge ${table.source}">${escapeHtml(SOURCE_LABEL[table.source] || table.source)}</span>
    <strong>T${table.id}</strong> ${escapeHtml(table.title)} <span class="muted">· ${table.rows.length} rows</span>`));
  const button = el("button", "ghost small", "CSV");
  button.onclick = () => download(table);
  head.appendChild(button);
  card.appendChild(head);
  if (table.note) card.appendChild(el("p", "note", escapeHtml(table.note)));

  const wrap = el("div", "table-wrap");
  const limit = 200;
  const rows = table.rows.slice(0, limit).map((r) => `<tr>${r.map((c) => {
    const s = c === null || c === undefined ? "" : String(c);
    const shown = /^https?:\/\//.test(s) ? `<a href="${escapeHtml(s)}" target="_blank" rel="noopener">${escapeHtml(s)}</a>` : escapeHtml(s);
    return `<td title="${escapeHtml(s.length > 80 ? s : "")}">${shown}</td>`;
  }).join("")}</tr>`).join("");
  wrap.innerHTML = `<table><thead><tr>${table.columns.map((c) => `<th>${escapeHtml(c)}</th>`).join("")}</tr></thead><tbody>${rows}</tbody></table>`;
  card.appendChild(wrap);
  if (table.rows.length > limit) card.appendChild(el("p", "note", `Showing ${limit} of ${table.rows.length} rows; CSV has all.`));
  if (table.query) {
    const details = el("details", "query");
    details.innerHTML = `<summary>${table.source === "esgf" ? "ESGF request" : "SPARQL (via Proto-OKN MCP)"}</summary><pre>${escapeHtml(table.query)}</pre>`;
    card.appendChild(details);
  }
  return card;
}

function renderResults() {
  renderTabs();
  const container = $("tables");
  container.innerHTML = "";
  const ids = state.visible.filter((id) => groupOf(state.tables.get(id)) === state.activeGroup);
  if (!ids.length) {
    container.appendChild(el("p", "empty", state.visible.length ? "No tables from this source for the selected answer." : "Retrieved tables appear here, grouped by source."));
    return;
  }
  for (const id of ids) container.appendChild(renderTable(state.tables.get(id)));
}

function showTables(ids, focusId) {
  state.visible = ids;
  if (focusId !== undefined) state.activeGroup = groupOf(state.tables.get(focusId));
  else if (!ids.some((id) => groupOf(state.tables.get(id)) === state.activeGroup)) {
    state.activeGroup = (GROUPS.find((g) => ids.some((id) => groupOf(state.tables.get(id)) === g.id)) || GROUPS[0]).id;
  }
  renderResults();
  if (focusId !== undefined) document.getElementById(`table-${focusId}`)?.scrollIntoView({ behavior: "smooth", block: "start" });
}

// ─── Chat ───────────────────────────────────────────────────────────────────
function addUserMessage(text) {
  $("welcome")?.remove();
  $("messages").appendChild(el("div", "msg user", escapeHtml(text)));
  scrollChat();
}

function addAssistantMessage() {
  const msg = el("div", "msg assistant");
  const trace = el("details", "trace");
  trace.open = true;
  trace.innerHTML = '<summary>Working…</summary><ol class="steps"></ol>';
  const body = el("div", "answer");
  msg.append(trace, body);
  $("messages").appendChild(msg);
  scrollChat();
  return { msg, trace, steps: trace.querySelector(".steps"), body, tableIds: [] };
}

function step(view, html, className = "") {
  const li = el("li", className, html);
  view.steps.appendChild(li);
  scrollChat();
  return li;
}

function handleEvent(view, event) {
  switch (event.type) {
    case "conversation":
      state.conversationId = event.conversation_id;
      break;
    case "plan":
      step(view, `<b>Plan</b><ol>${event.subtasks.map((s) => `<li><span class="agent ${s.agent}">${escapeHtml(AGENT_LABEL[s.agent] || s.agent)}</span> ${escapeHtml(s.goal)}</li>`).join("")}</ol>`, "plan");
      break;
    case "replan":
      step(view, `<b>Replan</b> <span class="muted">(step ${event.after_step + 1} found nothing)</span>` + (event.subtasks.length
        ? `<ol>${event.subtasks.map((s) => `<li><span class="agent ${s.agent}">${escapeHtml(AGENT_LABEL[s.agent] || s.agent)}</span> ${escapeHtml(s.goal)}</li>`).join("")}</ol>`
        : ` <span class="muted">no further route</span>`), "plan");
      break;
    case "agent_start":
      step(view, `<span class="agent ${event.agent}">${escapeHtml(AGENT_LABEL[event.agent])}</span> started`, "start");
      break;
    case "tool_call":
      view.pending = step(view, `<code>${escapeHtml(event.tool)}</code> <span class="muted">${escapeHtml(JSON.stringify(event.args)).slice(0, 220)}</span> <span class="spinner"></span>`, "call");
      break;
    case "table": {
      const t = event.table;
      state.tables.set(t.id, t);
      view.tableIds.push(t.id);
      const text = `<button class="tref" data-table="${t.id}">T${t.id}</button> ${escapeHtml(t.title)} · ${t.rows.length} rows` + (event.elapsed ? ` · ${event.elapsed}s` : "");
      if (event.agent === "merge") step(view, `<span class="agent merge">Join</span> ${text}`, "merge");
      else if (view.pending) { view.pending.querySelector(".spinner")?.remove(); view.pending.insertAdjacentHTML("beforeend", `<div>→ ${text}</div>`); view.pending = null; }
      showTables(view.tableIds);
      break;
    }
    case "tool_error":
      if (view.pending) { view.pending.querySelector(".spinner")?.remove(); view.pending.insertAdjacentHTML("beforeend", `<div class="error">→ ${escapeHtml(event.error)}</div>`); view.pending = null; }
      break;
    case "agent_done":
      break;
    case "final": {
      view.trace.open = false;
      view.trace.querySelector("summary").textContent = `Agent trace · ${view.steps.children.length} steps · ${event.elapsed}s`;
      view.body.innerHTML = markdown(event.answer);
      if (event.followups?.length) {
        const box = el("div", "followups");
        for (const q of event.followups) {
          const b = el("button", "chip", escapeHtml(q));
          b.onclick = () => ask(q);
          box.appendChild(b);
        }
        view.body.appendChild(box);
      }
      const ids = event.table_ids;
      const show = el("button", "ghost small", `Show ${ids.length} tables`);
      show.onclick = () => showTables(ids);
      view.body.appendChild(show);
      view.msg.onclick = (e) => { if (!e.target.closest("button, a, summary")) showTables(ids); };
      showTables(ids);
      break;
    }
    case "error":
      view.trace.querySelector("summary").textContent = "Failed";
      view.body.innerHTML = `<p class="error">${escapeHtml(event.message)}</p>`;
      break;
  }
}

async function ask(question) {
  if (state.busy || !question.trim()) return;
  state.busy = true;
  $("send").disabled = true;
  $("question").value = "";
  addUserMessage(question);
  const view = addAssistantMessage();
  try {
    const response = await fetch("/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question, conversation_id: state.conversationId }),
    });
    if (!response.ok) {
      const text = await response.text();
      let message = text;
      try { message = JSON.parse(text).detail || text; } catch (_) { /* not JSON */ }
      throw new Error(message);
    }
    const reader = response.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";
    for (;;) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      let newline;
      while ((newline = buffer.indexOf("\n")) >= 0) {
        const line = buffer.slice(0, newline).trim();
        buffer = buffer.slice(newline + 1);
        if (line) handleEvent(view, JSON.parse(line));
      }
    }
  } catch (err) {
    handleEvent(view, { type: "error", message: err.message || String(err) });
  } finally {
    state.busy = false;
    $("send").disabled = false;
  }
}

// ─── Wiring ─────────────────────────────────────────────────────────────────
document.addEventListener("click", (e) => {
  const ref = e.target.closest(".tref");
  if (!ref) return;
  const id = Number(ref.dataset.table);
  if (!state.tables.has(id)) return;
  if (!state.visible.includes(id)) state.visible = [...state.visible, id];
  showTables(state.visible, id);
});

$("ask").onsubmit = (e) => { e.preventDefault(); ask($("question").value); };
$("question").onkeydown = (e) => { if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); ask($("question").value); } };
$("export-all").onclick = () => state.visible.forEach((id, i) => setTimeout(() => download(state.tables.get(id)), i * 300));
$("new-chat").onclick = () => window.location.reload();

fetch("/api/examples").then((r) => r.json()).then((questions) => {
  const box = $("examples");
  for (const q of questions) {
    const b = el("button", "chip", escapeHtml(q));
    b.onclick = () => ask(q);
    box.appendChild(b);
  }
});

fetch("/api/health").then((r) => r.json()).then((h) => {
  const ok = h.mcp && !h.mcp.error;
  $("status").textContent = ok ? `${h.model} · MCP ${h.mcp.build}` : "MCP unavailable";
  $("status").classList.add(ok ? "ok" : "bad");
}).catch(() => { $("status").textContent = "server unavailable"; $("status").classList.add("bad"); });

renderResults();
