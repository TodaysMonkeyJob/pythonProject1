// Client state: locations + live summaries, devices, people (names by person_id), notifications, recent events.
// Fed by REST on start and by the /ws event stream; views subscribe with on(topic, fn).

export const store = {
  locations: [],          // [{location_id, name, order, icon, rules}]
  summaries: {},          // location_id → location_summary
  devices: [],            // /api/devices
  nodeUrl: null,
  persons: {}, aliases: {},
  duplicates: [],         // F14 review queue: [{id, score, evidence, a, b}]
  merges: [],             // F14 merge history (undo)
  notifications: [],
  events: [],             // newest last, capped
  status: {},
  connected: false,
  trust: [],              // F23: /api/trust channels (device × channel)
  trustError: null,
  mode: null,             // TOD-52: /api/mode {mode, locations, labels, role, effective, fallback, history}
};
const MAX_EVENTS = 3000;
const listeners = {};

export function on(topic, fn) { (listeners[topic] ||= new Set()).add(fn); return () => listeners[topic].delete(fn); }
export function emit(topic, payload) { (listeners[topic] || []).forEach((fn) => fn(payload)); }

export async function api(method, url, body) {
  const r = await fetch(url, { method, headers: body === undefined ? {} : { "Content-Type": "application/json" },
                               body: body === undefined ? undefined : JSON.stringify(body) });
  if (!r.ok) {
    let detail = r.status + "";
    try { detail = (await r.json()).detail || detail; } catch (e) { /* not JSON */ }
    throw new Error(detail);
  }
  return r.json();
}
const get = (url) => api("GET", url);

// --- names: always resolved from person_id (a rename applies to old lines too) -------------------------------------
export const livePid = (pid) => store.aliases[pid] || pid;
export const personName = (pid, fallback) => (store.persons[livePid(pid)] || {}).display_name || fallback || "?";

// --- loading -------------------------------------------------------------------------------------------------------
export async function loadLocations() {
  const j = await get("/api/locations");
  store.locations = j.locations;
  j.locations.forEach((l) => { if (l.summary) store.summaries[l.location_id] = l.summary; });
  emit("locations");
}
export async function loadDevices() {
  const j = await get("/api/devices");
  // TOD-67: archived devices only on the Devices page; deleted ones only name their history
  store.allDevices = j.devices; store.devices = j.devices.filter((d) => !d.archived);
  store.removedDevices = j.removed || []; store.nodeUrl = j.node_url;
  emit("devices");
}
export async function loadPersons() {
  const j = await get("/api/persons");
  store.persons = {}; store.aliases = j.aliases || {};
  j.persons.forEach((p) => { store.persons[p.person_id] = p; });
  emit("persons");
}
export async function loadDuplicates() {
  const [d, m] = await Promise.all([get("/api/persons/duplicates"), get("/api/identity/merges?limit=20")]);
  store.duplicates = d.duplicates; store.merges = m.merges;
  emit("duplicates");
}
export async function loadNotifications() {
  store.notifications = (await get("/api/notifications?limit=50")).notifications;
  emit("notifications");
}
export async function loadTrust() {
  try { store.trust = (await get("/api/trust")).channels; store.trustError = null; }
  catch (e) { store.trustError = `Реєстр довіри недоступний: ${e.message}`; }
  emit("trust");
}
export const trustHistory = (channelId) => get("/api/trust/history?" + new URLSearchParams({ channel_id: channelId }))
  .then((j) => j.history);
// F25: the operator's decision on GPT's escalation above the corridor
export async function resolveEscalation(reviewId, accepted, extra = {}) {
  return api("POST", `/api/escalation/${encodeURIComponent(reviewId)}`, { accepted, ...extra });
}
export const escalationResolution = (reviewId) =>
  store.events.find((e) => e.type === "escalation_resolved" && e.payload.review_id === reviewId) || null;
export async function sendTrustFeedback(body) { const r = await api("POST", "/api/trust/feedback", body); setTimeout(loadTrust, 1500); return r; }
// Tile indicator {tau, h, explanation} or null. TOD-68: device trust (accuracy × calibration × health, every mode);
// the weakest channel of the multiagent trust registry only when there is no device trust
export function deviceTrust(deviceId) {
  const device = (store.allDevices || store.devices).find((d) => d.device_id === deviceId);
  if (device && device.trust) return { tau: device.trust.value, h: device.trust.health.value, explanation: device.trust.text };
  const rows = store.trust.filter((c) => c.device_id === deviceId);
  if (!rows.length) return null;
  return rows.reduce((a, b) => (b.tau < a.tau ? b : a));
}
export async function loadStatus() { store.status = await get("/api/status"); emit("status"); }
export async function loadMode() { store.mode = await get("/api/mode"); emit("mode"); }
export async function switchMode(mode, locationId = null) {
  const r = await api("POST", "/api/mode", { mode, location_id: locationId, confirm: true });
  setTimeout(() => loadMode().catch(() => {}), 800);
  return r;
}
export const history = (params) => get("/api/history?" + new URLSearchParams(params)).then((j) => j.events);

export const unacked = () => store.notifications.filter((n) => !n.acknowledged_at);
export const cameras = () => store.devices.filter((d) => d.kind === "camera");
export const locationOf = (id) => store.locations.find((l) => l.location_id === id);
export const stateOf = (id) => (store.summaries[id] || {}).state || "safe";

export function orderedLocations() {          // the carousel: by order; "unassigned" only when it has devices
  return store.locations.filter((l) => l.location_id !== "unassigned"
                                || store.devices.some((d) => d.location_id === "unassigned"));
}

export async function ackLocation(id) { await api("POST", `/api/locations/${encodeURIComponent(id)}/ack`); await loadNotifications(); }
export async function ackNotification(id) { await api("POST", `/api/notifications/${encodeURIComponent(id)}/ack`); await loadNotifications(); }
export async function renamePerson(pid, name) {
  await api("PATCH", `/api/persons/${encodeURIComponent(pid)}`, { display_name: name });
  if (store.persons[pid]) store.persons[pid].display_name = name;
  emit("persons");
}

// --- live events ---------------------------------------------------------------------------------------------------
let delay = 1000;
export function connect() {
  const ws = new WebSocket((location.protocol === "https:" ? "wss://" : "ws://") + location.host + "/ws");
  ws.onopen = () => { store.connected = true; delay = 1000; store.events = []; emit("connection"); };
  ws.onclose = () => { store.connected = false; emit("connection"); setTimeout(connect, delay); delay = Math.min(delay * 2, 15000); };
  ws.onmessage = (m) => { try { handle(JSON.parse(m.data)); } catch (e) { console.warn(e); } };
}

function handle(ev) {
  const p = ev.payload;
  if (ev.type === "location_summary") { store.summaries[p.location_id] = p; emit("summary", p); return; }
  store.events.push(ev);
  if (store.events.length > MAX_EVENTS) store.events.splice(0, store.events.length - MAX_EVENTS);
  emit("event", ev);
  if (ev.type === "notification") { store.notifications.unshift(p); emit("notifications"); emit("notify", p); }
  else if (ev.type === "notification_acked") loadNotifications();
  else if (ev.type === "mode_changed") loadMode().catch(() => {});
  else if (ev.type === "device_health") loadTrust();
  else if (ev.type.startsWith("device_")) loadDevices();
  else if (ev.type.startsWith("identity_")) {
    if (ev.type === "identity_renamed" && store.persons[p.person_id]) store.persons[p.person_id].display_name = p.display_name;
    loadPersons();
    loadDuplicates().catch(() => {});
    emit("persons");
  }
  else if (ev.type === "duplicate_candidate") loadDuplicates().catch(() => {});
}

export async function start() {
  await Promise.allSettled([loadLocations(), loadDevices(), loadPersons(), loadNotifications(), loadStatus(),
                            loadDuplicates(), loadTrust(), loadMode()]);
  connect();
  setInterval(() => loadStatus().catch(() => {}), 3000);
  setInterval(() => loadDevices().catch(() => {}), 10000);
  setInterval(() => loadLocations().catch(() => {}), 15000);
  setInterval(() => loadTrust(), 10000);
  setInterval(() => loadMode().catch(() => {}), 5000);      // effective mode / fallback per location
}
