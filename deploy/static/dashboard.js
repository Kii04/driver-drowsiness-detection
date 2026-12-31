// Draws the admin and driver dashboards. All data comes from the server's JSON API.
// Text is inserted with textContent only, so stored values can never run as code in the page.
const NS = "http://www.w3.org/2000/svg";
const page = document.body.dataset.page, driver = document.body.dataset.driver;
const el = (name, attrs, text) => { const e = document.createElementNS(NS, name);
  for (const k in attrs) e.setAttribute(k, attrs[k]); if (text !== undefined) e.textContent = text; return e; };
const clear = n => { while (n.firstChild) n.removeChild(n.firstChild); };
const when = ts => new Date(ts * 1000).toLocaleString("en-MY", { timeZone: "Asia/Kuala_Lumpur", dateStyle: "medium", timeStyle: "short" });
const pct = v => v === null || v === undefined ? "–" : `${(v * 100).toFixed(1)}%`;
const fmtHours = h => h < 1 ? `${Math.round(h * 60)} min` : `${h.toFixed(1)} h`;

async function get(url) {
  const r = await fetch(url, { credentials: "same-origin" });
  if (r.status === 401) { location.href = "/login"; throw new Error("login"); }
  if (!r.ok) { const e = new Error(url); e.status = r.status; throw e; }
  return r.json();
}

function setText(id, value) { const n = document.getElementById(id); if (n) n.textContent = value; }

function fillTable(id, rows, cells, empty) {
  const body = document.getElementById(id); body.replaceChildren();
  if (!rows.length) { const c = body.insertRow().insertCell(); c.colSpan = 9; c.className = "sub"; c.textContent = empty; return; }
  rows.forEach(r => { const row = body.insertRow();
    cells(r).forEach(([value, cls, node]) => { const c = row.insertCell(); if (cls) c.className = cls;
      if (node) c.appendChild(node); else c.textContent = value; }); });
}

function badge(level, risk) {
  const s = document.createElement("span"); s.className = `badge ${level}`;
  s.textContent = risk === null || risk === undefined ? "n/a" : `${Math.round(risk * 100)}% ${level}`; return s;
}

function hoursChart(counts) {
  const svg = document.getElementById("hours"); clear(svg);
  const W = 960, H = 200, B = 26, T = 22, slot = W / 24, max = Math.max(1, ...Object.values(counts));
  const peak = Object.entries(counts).reduce((a, b) => (b[1] > a[1] ? b : a), ["0", 0]);
  for (let h = 0; h < 24; h++) {
    const v = counts[h] || 0, bh = (H - T - B) * v / max, isPeak = v > 0 && String(h) === peak[0];
    const bar = el("rect", { x: h * slot + 5, y: H - B - bh, width: slot - 10, height: Math.max(bh, 1), rx: 3,
      fill: isPeak ? "var(--accent)" : "var(--grey)", "fill-opacity": isPeak ? 1 : 0.55 });
    bar.appendChild(el("title", {}, `${String(h).padStart(2, "0")}:00 – ${v} alert${v === 1 ? "" : "s"}`)); svg.appendChild(bar);
    if (h % 3 === 0) svg.appendChild(el("text", { x: h * slot + slot / 2, y: H - 8, "text-anchor": "middle" }, `${String(h).padStart(2, "0")}:00`));
    if (v) svg.appendChild(el("text", { x: h * slot + slot / 2, y: H - B - bh - 5, "text-anchor": "middle" }, v));
  }
}

function trendChart(d) {
  const svg = document.getElementById("trend"); clear(svg);
  const W = 960, H = 260, L = 46, R = 12, T = 12, B = 28, n = d.t.length;
  if (n < 2) { svg.appendChild(el("text", { x: L, y: 40 }, "Not enough records in this session yet.")); return; }
  const vals = d.ear.concat(d.threshold).filter(v => v !== null), hi = Math.max(...vals) * 1.12;
  const x = i => L + i * (W - L - R) / (n - 1), y = v => T + (1 - v / hi) * (H - T - B);
  for (let g = 0; g <= 4; g++) { const v = hi * g / 4;
    svg.appendChild(el("line", { x1: L, x2: W - R, y1: y(v), y2: y(v), stroke: "var(--line)" }));
    svg.appendChild(el("text", { x: L - 8, y: y(v) + 4, "text-anchor": "end" }, v.toFixed(2))); }
  const line = (vs, color, dash) => svg.appendChild(el("polyline", { fill: "none", stroke: color, "stroke-width": 2,
    "stroke-dasharray": dash || "none", points: vs.map((v, i) => (v === null ? "" : `${x(i)},${y(v)}`)).join(" ") }));
  line(d.threshold, "var(--grey)", "6 4"); line(d.ear, "var(--accent)");
  d.alerts.forEach((a, i) => { if (a > 0 && d.ear[i] !== null) { const c = el("circle", { cx: x(i), cy: y(d.ear[i]), r: 4.5, fill: "var(--alert)" });
    c.appendChild(el("title", {}, `${when(d.t[i])}: ${a} alert${a > 1 ? "s" : ""}, EAR ${d.ear[i]}, PERCLOS ${pct(d.perclos[i])}`)); svg.appendChild(c); } });
  svg.appendChild(el("text", { x: L, y: H - 6 }, when(d.t[0])));
  svg.appendChild(el("text", { x: W - R, y: H - 6, "text-anchor": "end" }, when(d.t[n - 1])));
}

// ---------- admin: tabs, a short "needs attention" list, and paged tables ----------
const PAGE = 10;
const adminState = { fleet: [], events: [], driverPage: 0, eventPage: 0 };

function setupTabs() {
  const tabs = [...document.querySelectorAll(".tabs [data-tab]")];
  const show = name => {
    if (!tabs.some(t => t.dataset.tab === name)) name = "overview";
    tabs.forEach(t => t.setAttribute("aria-selected", String(t.dataset.tab === name)));
    document.querySelectorAll(".tab-panel").forEach(p => { p.hidden = p.dataset.panel !== name; });
    try { sessionStorage.setItem("adminTab", name); } catch (e) {}
  };
  tabs.forEach(t => t.addEventListener("click", () => { show(t.dataset.tab); history.replaceState(null, "", `#${t.dataset.tab}`); }));
  document.querySelectorAll("[data-goto]").forEach(b => b.addEventListener("click", () => show(b.dataset.goto)));
  let first = location.hash.slice(1);
  if (!first) { try { first = sessionStorage.getItem("adminTab") || ""; } catch (e) {} }
  show(first || "overview");
}

function pager(id, total, page, onPage) {
  const box = document.getElementById(id); box.replaceChildren();
  const pages = Math.max(1, Math.ceil(total / PAGE));
  if (total <= PAGE) { if (total) box.textContent = `${total} shown`; return; }
  const info = document.createElement("span");
  info.textContent = `${page * PAGE + 1}–${Math.min(total, (page + 1) * PAGE)} of ${total}`;
  const prev = document.createElement("button"); prev.textContent = "Previous"; prev.disabled = page === 0;
  const next = document.createElement("button"); next.textContent = "Next"; next.disabled = page >= pages - 1;
  prev.onclick = () => onPage(page - 1); next.onclick = () => onPage(page + 1);
  box.append(info, prev, next);
}

function driverName(d) {
  const name = document.createElement("span"); name.textContent = d.driver;
  if (d.replay) { const t = document.createElement("span"); t.className = "tag"; t.textContent = "replay"; name.appendChild(t); }
  return name;
}
function viewLink(d) {
  const link = document.createElement("a"); link.href = `/admin/drivers/${encodeURIComponent(d.driver)}`; link.textContent = "View"; return link;
}

function renderDrivers() {
  const q = document.getElementById("driver-search").value.trim().toLowerCase();
  const filter = document.getElementById("driver-filter").value, sort = document.getElementById("driver-sort").value;
  let rows = adminState.fleet.filter(d => d.driver.toLowerCase().includes(q));
  if (filter === "high") rows = rows.filter(d => d.level === "high");
  if (filter === "device") rows = rows.filter(d => !d.replay);
  if (filter === "replay") rows = rows.filter(d => d.replay);
  const by = { rate: (a, b) => b.alerts_per_hour - a.alerts_per_hour, risk: (a, b) => (b.risk ?? -1) - (a.risk ?? -1),
               recent: (a, b) => b.last_seen - a.last_seen, name: (a, b) => a.driver.localeCompare(b.driver, undefined, { numeric: true }) };
  rows.sort(by[sort]);
  const pages = Math.max(1, Math.ceil(rows.length / PAGE));
  adminState.driverPage = Math.min(adminState.driverPage, pages - 1);
  const start = adminState.driverPage * PAGE;
  fillTable("fleet", rows.slice(start, start + PAGE), d => [[null, null, driverName(d)], [d.sessions, "r"], [d.hours.toFixed(1), "r"],
    [d.alerts, "r"], [d.alerts_per_hour.toFixed(1), "r"], [pct(d.recent_perclos), "r"], [null, null, badge(d.level, d.risk)],
    [when(d.last_seen)], [null, "r", viewLink(d)]],
    adminState.fleet.length ? "No drivers match this search." : "No driving records yet. Start the laptop runtime (Step 9) or the benchmark replay (Step 10).");
  pager("fleet-pager", rows.length, adminState.driverPage, p => { adminState.driverPage = p; renderDrivers(); });
}

function renderEvents() {
  const rows = adminState.events, start = adminState.eventPage * PAGE;
  fillTable("events", rows.slice(start, start + PAGE), e => [[when(e.ts)], [e.driver], [pct(e.perclos), "r"], [e.longest_closure.toFixed(2), "r"], [e.alerts, "r"]], "No incidents yet.");
  pager("events-pager", rows.length, adminState.eventPage, p => { adminState.eventPage = p; renderEvents(); });
}

function renderAttention() {
  const rank = d => [d.risk ?? -1, d.alerts_per_hour];
  const top = adminState.fleet.slice().sort((a, b) => { const x = rank(a), y = rank(b); return y[0] - x[0] || y[1] - x[1]; }).slice(0, 5);
  fillTable("attention", top, d => [[null, null, driverName(d)], [null, null, badge(d.level, d.risk)], [d.alerts_per_hour.toFixed(1), "r"],
    [pct(d.recent_perclos), "r"], [when(d.last_seen)], [null, "r", viewLink(d)]], "No driving records yet.");
}

async function loadAdmin() {
  const f = await get("/api/fleet");
  setText("t-drivers", f.totals.drivers); setText("t-sessions", f.totals.sessions);
  setText("t-hours", fmtHours(f.totals.hours)); setText("t-alerts", f.totals.alerts);
  setText("n-drivers", f.drivers.length); setText("n-events", f.events.length);
  setText("updated", `Updated ${new Date().toLocaleTimeString("en-MY", { timeZone: "Asia/Kuala_Lumpur", timeStyle: "short" })}`);
  setText("model-note", f.model_note || "");
  document.getElementById("replay-note").hidden = !(f.sources.replay > 0);
  setText("sources", Object.keys(f.sources).length
    ? Object.entries(f.sources).map(([k, v]) => `${v.toLocaleString()} ${k === "replay" ? "replayed benchmark" : "device"} records`).join(" · ")
    : "No records received yet.");
  adminState.fleet = f.drivers; adminState.events = f.events.slice().reverse();
  renderAttention(); renderDrivers(); renderEvents();
  hoursChart(f.alerts_by_hour);
}

async function loadDriver(sessionId) {
  const q = `driver=${encodeURIComponent(driver)}`;
  let s;
  try { s = await get(`/api/summary?${q}${sessionId ? `&session=${encodeURIComponent(sessionId)}` : ""}`); }
  catch (e) { if (e.status === 404) { document.getElementById("empty").hidden = false; document.getElementById("content").hidden = true; return; } throw e; }
  const [f, sessions] = await Promise.all([get(`/api/forecast?${q}`), get(`/api/sessions?${q}`)]);
  document.getElementById("replay-note").hidden = !s.replay;
  const riskNode = document.getElementById("risk"); riskNode.replaceChildren(badge(f.level, f.risk));
  setText("minutes", fmtHours(s.driving_minutes / 60)); setText("sessions", s.sessions); setText("rate", s.alerts_per_hour.toFixed(1));
  setText("advice", f.advice); setText("model-note", f.model_note || "");
  const pick = document.getElementById("session-pick");
  if (pick.options.length !== sessions.length) {  // new sessions appear without reloading the page
    pick.replaceChildren();
    sessions.forEach(x => pick.add(new Option(`${when(x.start)} (${x.minutes} min, ${x.alerts} alerts)`, x.session)));
    pick.onchange = () => loadDriver(pick.value);
  }
  pick.value = s.session;
  trendChart(s.trend); hoursChart(s.alerts_by_hour);
  fillTable("session-rows", sessions, x => [[when(x.start)], [x.minutes.toFixed(1), "r"], [x.alerts, "r"], [pct(x.perclos), "r"], [x.longest_closure.toFixed(2), "r"]], "No sessions yet.");
  fillTable("events", s.events.slice().reverse(), e => [[when(e.ts)], [e.session], [pct(e.perclos), "r"], [e.longest_closure.toFixed(2), "r"], [e.alerts, "r"]], "No incidents yet.");
}

if (page === "admin") {
  setupTabs();
  ["driver-search", "driver-filter", "driver-sort"].forEach(id =>
    document.getElementById(id).addEventListener("input", () => { adminState.driverPage = 0; renderDrivers(); }));
  loadAdmin(); setInterval(loadAdmin, 15000);
}
if (page === "driver") { loadDriver(); setInterval(() => loadDriver(document.getElementById("session-pick").value), 15000); }
