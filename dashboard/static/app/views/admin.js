// Separate pages from the top bar: People (possible duplicates, rename / merge / delete, merge history with undo),
// Devices (locations, on/off, pairing, RTSP, ONVIF), Locations (create / rename / reorder / rules / delete).
import { api, loadDevices, loadDuplicates, loadLocations, loadPersons, store } from "../store.js";
import { dialog, h, hms, toast } from "../ui.js";
import { calibrationSection } from "./calibration.js";

const LLM_STATUS = { ok: "працює", auth_error: "ключ не прийнято", not_found: "немає деплойменту",
                     rate_limited: "ліміт запитів", unreachable: "недоступний", disabled: "вимкнено (немає ключів)",
                     starting: "запуск" };
const KIND = { camera: "камера", mic: "мікрофон", gas: "газ" };
const guard = (fn) => async (...args) => { try { await fn(...args); } catch (e) { alert(e.message); } };

export function renderPeople(root) {
  const list = Object.values(store.persons).sort((a, b) => (b.is_known - a.is_known) || String(b.last_seen).localeCompare(String(a.last_seen)));
  const refresh = async () => { await Promise.all([loadPersons(), loadDuplicates()]); renderPeople(root); };
  root.replaceChildren(h("div", { class: "admin" }, h("h1", {}, "Люди"),
    duplicatesSection(refresh),
    h("p", { class: "muted" }, "Клікніть ім'я, щоб перейменувати — зміниться всюди одразу."),
    h("div", { class: "cards" }, list.length ? list.map((p) => personCard(p, list, root)) : h("div", { class: "muted" }, "реєстр порожній")),
    mergeHistory(refresh)));
}

// --- F14: possible duplicates (the dedup job's review queue) ----------------------------------------------------------
const EVIDENCE = { continuity: "трек продовжився", voice: "той самий голос" };

function side(p) {
  return h("div", { class: "side" },
    h("img", { alt: p.display_name, loading: "lazy", src: `/api/persons/${encodeURIComponent(p.person_id)}/thumbnail?v=${p.face_samples}` }),
    h("b", { class: p.is_known ? "" : "muted" }, p.display_name),
    h("span", { class: "muted" }, `обличчя: ${p.face_samples}${p.voice_samples ? ` · голос: ${p.voice_samples}` : ""}`),
    h("span", { class: "muted" }, p.last_seen ? `востаннє: ${new Date(p.last_seen).toLocaleString("uk-UA")}` : "—"));
}

function duplicatesSection(refresh) {
  const items = store.duplicates;
  const cards = items.map((d) => h("div", { class: "dup" },
    h("div", { class: "pair" }, side(d.a), h("div", { class: "score", title: "схожість галерей облич" }, `${Math.round(d.score * 100)}%`), side(d.b)),
    h("div", { class: "row" }, Object.entries(EVIDENCE).filter(([k]) => d.evidence[k]).map(([, label]) => h("span", { class: "evb" }, label)),
      h("span", { class: "evb", title: "центроїди" }, `центр ${Math.round((d.evidence.centroid || 0) * 100)}%`)),
    h("div", { class: "row" },
      h("button", { onclick: guard(async () => { await api("POST", `/api/persons/duplicates/${d.id}/merge`); await refresh(); }) }, "Об'єднати"),
      h("button", { title: "більше ніколи не пропонувати цю пару", onclick: guard(async () => {
        await api("POST", `/api/persons/duplicates/${d.id}/reject`); await refresh(); }) }, "Це різні люди"))));
  return h("section", {},
    h("div", { class: "row" }, h("h2", {}, `Можливі дублікати${items.length ? ` (${items.length})` : ""}`),
      h("button", { title: "запустити пошук дублікатів зараз", onclick: guard(async () => {
        const r = await api("POST", "/api/persons/duplicates/scan"); await refresh();
        alert(`Об'єднано автоматично: ${r.merged}, на перевірку: ${r.queued}, видалено сміттєвих: ${r.deleted}`); }) }, "Перевірити зараз")),
    items.length ? h("div", { class: "dup-list" }, cards) : h("p", { class: "muted" }, "немає пар на перевірку"));
}

const MERGE_KIND = { auto_merge: "авто", review_merge: "перевірка", merge: "вручну", link_voice: "голос" };

function mergeHistory(refresh) {
  if (!store.merges.length) return null;
  return h("section", { class: "merges" }, h("h2", {}, "Історія об'єднань"),
    store.merges.map((m) => h("div", { class: "row" },
      h("span", { class: "muted" }, new Date(m.ts * 1000).toLocaleString("uk-UA")),
      h("span", {}, `${m.source_name} → ${m.target_name}`),
      h("span", { class: "evb" }, MERGE_KIND[m.action] || m.action),
      h("span", { class: "muted" }, `перенесено ${m.moved}, відкинуто ${m.dropped}${m.score ? ` · ${Math.round(m.score * 100)}%` : ""}`),
      m.undone ? h("span", { class: "muted" }, "скасовано")
        : m.undoable ? h("button", { onclick: guard(async () => {
          if (!confirm(`Скасувати об'єднання ${m.source_name} → ${m.target_name}? Обидві людини відновляться.`)) return;
          await api("POST", `/api/identity/merges/${m.event_id}/undo`); await refresh(); }) }, "Скасувати") : null)));
}

function personCard(p, list, root) {
  const name = h("div", { class: "name", title: "перейменувати" }, p.display_name);
  name.onclick = () => {
    const input = h("input", { value: p.display_name });
    input.onkeydown = guard(async (e) => {
      e.stopPropagation();
      if (e.key === "Escape") return input.replaceWith(name);
      if (e.key !== "Enter" || !input.value.trim()) return;
      await api("PATCH", `/api/persons/${encodeURIComponent(p.person_id)}`, { display_name: input.value.trim() });
      await loadPersons(); renderPeople(root);
    });
    name.replaceWith(input); input.focus(); input.select();
  };
  const merge = h("select", { onchange: guard(async (e) => {
    const target = e.target.value; if (!target) return;
    if (confirm(`${p.display_name} → ${store.persons[target].display_name}: це одна людина?`)) {
      await api("POST", `/api/persons/${encodeURIComponent(p.person_id)}/merge`, { target_id: target }); await loadPersons(); renderPeople(root);
    } else e.target.value = "";
  }) }, h("option", { value: "" }, "Об'єднати з…"), list.filter((o) => o.person_id !== p.person_id).map((o) => h("option", { value: o.person_id }, o.display_name)));
  return h("div", { class: `card${p.is_known ? "" : " unknown"}` },
    h("img", { alt: p.display_name, loading: "lazy", src: `/api/persons/${encodeURIComponent(p.person_id)}/thumbnail?v=${p.face_samples}` }),
    name, h("div", { class: "muted" }, `обличчя: ${p.face_samples} · голос: ${p.voice_samples}`),
    h("div", { class: "muted" }, p.last_seen ? `востаннє: ${new Date(p.last_seen).toLocaleString("uk-UA")} · ${p.last_location || ""}` : "—"),
    h("div", { class: "row" }, merge, h("button", { onclick: guard(async () => {
      if (!confirm(`Видалити ${p.display_name} разом з усіма зразками?`)) return;
      await api("DELETE", `/api/persons/${encodeURIComponent(p.person_id)}`); await loadPersons(); renderPeople(root);
    }) }, "Видалити")));
}

// TOD-66: a microphone's live loudness, the last recognised phrase and its signal (no silent failure)
const SIGNAL = { no_signal: "звук: немає сигналу", open_failed: "мікрофон не відкривається", starting: "звук: старт…" };
function micSound(sound) {
  if (!sound) return h("span", { class: "muted small" }, "звук: немає даних від модуля");
  if (sound.signal && sound.signal !== "ok") {
    return h("span", { class: "warn-text small", title: sound.signal_error || "" },
             SIGNAL[sound.signal] || sound.signal, sound.signal_error ? ` (${sound.signal_error})` : "");
  }
  const loud = sound.loudness_db === null || sound.loudness_db === undefined ? "—" : `${sound.loudness_db} дБ над фоном`;
  const text = sound.last_text ? ` · «${sound.last_text}» ${hms(sound.last_text_at)}` : " · мовлення ще не розпізнано";
  return h("span", { class: "small" }, `звук: ${loud}${text}`);
}

// TOD-67: devices are edited, assigned, archived, deleted or replaced here; archived ones are hidden everywhere else
const dateOf = (ts) => (ts ? new Date(ts * 1000).toLocaleDateString("uk-UA") : "—");
const patch = (d, body) => api("PATCH", `/api/devices/${encodeURIComponent(d.device_id)}`, body);

async function replaceOld(d, old) {
  if (!confirm(`«${d.name}» замінює «${old.name}» (востаннє ${dateOf(old.last_seen)})?\n\nНовий пристрій отримає локацію ` +
               `і ввімкнення старого.`)) return;
  const calibration = confirm("Перенести калібрування старого пристрою на новий? (Скасувати — новий відкалібрується сам)");
  const action = confirm("Видалити старий пристрій? (Скасувати — лише заархівувати, його можна повернути)") ? "delete" : "archive";
  const r = await api("POST", `/api/devices/${encodeURIComponent(d.device_id)}/replace`, { old_id: old.device_id, calibration, old: action });
  toast("Замінено", `${d.name} → ${r.device.location_id}; старий ${action === "delete" ? "видалено" : "в архіві"}` +
        (r.calibration ? ", калібрування перенесено" : ""), "info");
}

function deviceRow(d, root) {
  const redraw = async () => { await loadDevices(); renderDevices(root); };
  const options = [...store.locations.map((l) => h("option", { value: l.location_id, selected: l.location_id === d.location_id }, l.name)),
                   h("option", { value: "__new" }, "+ нова локація…")];
  const state = d.archived ? "в архіві" : d.status !== "online" ? `${d.status}${d.last_seen ? " · " + hms(d.last_seen) : ""}`
    : d.kind === "camera" ? (d.fps ? `${d.fps} FPS` : "старт…") : d.kind === "mic" ? (d.mic_state || "старт…") : "online";
  const actions = h("span", { class: "devactions" },
    h("button", { class: "ghost", title: "перейменувати", onclick: guard(async () => {
      const name = prompt("Нова назва пристрою", d.name); if (!name || name === d.name) return;
      await patch(d, { name }); await redraw(); }) }, "✎"),
    d.archived
      ? h("button", { class: "ghost", onclick: guard(async () => {
          await api("POST", `/api/devices/${encodeURIComponent(d.device_id)}/archive`, { archived: false }); await redraw(); }) }, "повернути")
      : h("button", { class: "ghost", title: "приховати й вимкнути, зберігши пристрій", onclick: guard(async () => {
          if (!confirm(`Заархівувати «${d.name}»? Він зникне з живого перегляду, підсистеми його не враховуватимуть.`)) return;
          await api("POST", `/api/devices/${encodeURIComponent(d.device_id)}/archive`, { archived: true }); await redraw(); }) }, "в архів"),
    h("button", { class: "ghost danger", disabled: d.status === "online", title: d.status === "online"
                  ? "пристрій підключений — від'єднайте його або заархівуйте" : "видалити (історія збереже назву)",
                  onclick: guard(async () => {
      if (!confirm(`Видалити «${d.name}»? Він зникне зі списків, локацій і перевірок; історія подій збереже його назву.`)) return;
      await api("DELETE", `/api/devices/${encodeURIComponent(d.device_id)}`); toast("Видалено", d.name, "info"); await redraw(); }) }, "видалити"),
    ...(d.replace_candidates || []).map((old) => h("button", { title: `ймовірно, новий пристрій замість «${old.name}»`,
      onclick: guard(async () => { await replaceOld(d, old); await redraw(); }) }, `замінити старий (${dateOf(old.last_seen)})`)));
  return h("div", { class: `devrow${d.status === "online" && !d.archived ? "" : " offline"}` },
    h("span", { class: `dot ${d.running ? "on" : ""}`, title: d.running ? "працює" : d.status }),
    h("span", { title: d.device_id }, d.name, d.replaces ? h("span", { class: "muted small" }, " (заміна)") : null),
    h("span", { class: "muted" }, KIND[d.kind] || d.kind), h("span", { class: "muted" }, d.transport),
    d.archived ? h("span", { class: "muted" }, "—") : h("select", { "aria-label": "локація", onchange: guard(async (e) => {
      let id = e.target.value;
      if (id === "__new") { const n = prompt("Назва локації"); if (!n) { e.target.value = d.location_id; return; }
        id = (await api("POST", "/api/locations", { name: n })).location_id; await loadLocations(); }
      await patch(d, { location_id: id }); await redraw();
    }) }, options),
    d.archived ? h("span") : h("label", { class: "muted" }, h("input", { type: "checkbox", checked: d.enabled, onchange: guard(async (e) => {
      await patch(d, { enabled: e.target.checked }); await redraw(); }) }), " увімк."),
    h("span", { class: "muted" }, state),
    actions,
    !d.archived && (d.calibration || d.trust) ? h("span", { class: "devsound small", title: d.trust ? d.trust.text : "" },
      d.calibration ? `калібрування: ${d.calibration.text}${d.calibration.date ? " " + d.calibration.date.slice(0, 10) : ""}` +
        (d.calibration.live_text ? ` (${d.calibration.live_text})` : "") : "",
      d.trust ? ` · довіра ${d.trust.value.toFixed(2).replace(".", ",")}` : " · довіра вимкнена (trust.enabled)") : null,
    d.kind === "mic" && d.status === "online" && !d.archived ? h("span", { class: "devsound" }, micSound(d.sound)) : null);
}

export function renderDevices(root) {
  const all = store.allDevices || store.devices;
  const active = all.filter((d) => !d.archived && d.location_id !== "unassigned");
  const unassigned = all.filter((d) => !d.archived && d.location_id === "unassigned");
  const archived = all.filter((d) => d.archived);
  const removed = store.removedDevices || [];
  const list = (items, empty) => h("div", { class: "devlist" }, items.length ? items.map((d) => deviceRow(d, root)) : h("div", { class: "muted" }, empty));
  const rows = [
    list(active, "пристроїв у локаціях ще немає"),
    h("h2", {}, `Нерозподілені (${unassigned.length})`),
    h("p", { class: "muted small" }, "Призначте локацію, замініть ними старий пристрій або видаліть."),
    list(unassigned, "немає"),
    archived.length ? h("details", {}, h("summary", {}, `Архів (${archived.length})`), list(archived, "")) : null,
    removed.length ? h("details", {}, h("summary", {}, `Видалені (${removed.length})`),
      h("ul", { class: "small muted" }, removed.map((r) => h("li", {},
        `${r.name} (${KIND[r.kind] || r.kind}, ${r.device_id}) — ${r.reason === "replaced" ? "замінено" : r.reason === "duplicate" ? "дублікат" : "видалено"} ` +
        `${dateOf(r.removed_at)}${r.replaced_by ? ` → ${r.replaced_by}` : ""}, ${r.removed_by}`)))) : null];
  const st = store.status || {}, fmt = (v, unit = "") => (v === null || v === undefined ? "—" : v + unit);
  const system = h("div", { class: "status-kv" }, [
    ["CPU", fmt(st.cpu_percent, "%")], ["температура CPU", fmt(st.cpu_temp_c, " °C")],
    ["RAM", st.ram_total_mb ? `${st.ram_used_mb} / ${st.ram_total_mb} MB` : "—"], ["аптайм", fmt(st.uptime_sec, " с")]
  ].map(([k, v]) => [h("span", { class: "muted" }, k), h("span", {}, v)]));
  const modules = h("div", { class: "health" }, Object.entries(st.modules || {}).map(([name, m]) =>
    h("div", { class: "row" }, h("span", { class: `dot ${m.alive ? "on" : ""}` }), h("b", {}, name),
      h("span", { class: "muted" }, m.alive ? `${m.age_sec} с тому` : `немає heartbeat ${m.age_sec} с`),
      h("span", { class: m.llm_status && m.llm_status !== "ok" ? "warn" : "" }, m.frame_fps ? `${m.frame_fps} FPS`
        : m.llm_status ? `GPT: ${LLM_STATUS[m.llm_status] || m.llm_status}${m.llm_error ? ` (${m.llm_error})` : ""} · у черзі ${m.pending ?? 0}`
        : m.mic_state || ""))));
  root.replaceChildren(h("div", { class: "admin" }, h("h1", {}, "Пристрої"),
    h("div", { class: "filters" },
      h("button", { onclick: guard(pairPhone) }, "Підключити телефон"),
      h("button", { onclick: guard(async () => {
        const url = prompt("RTSP-адреса, напр. rtsp://user:pass@192.168.0.50:554/stream1"); if (!url) return;
        await api("POST", "/api/devices/rtsp", { name: prompt("Назва камери", "IP камера") || "IP камера", url }); await loadDevices(); renderDevices(root);
      }) }, "IP-камера (RTSP)"),
      h("button", { onclick: guard(onvif) }, "Пошук ONVIF")),
    ...rows,
    h("h2", {}, "Газові сенсори"), gasSensors(),
    h("h2", {}, "Калібрування"), calibrationSection(),
    h("h2", {}, "Система"), system, h("h2", {}, "Модулі"), modules));
}

// TOD-48: gas sensors found by gas.mode drivers — unit / range / accuracy per quantity; an unknown device gets a driver
// chosen here (saved to config/sensors.yaml, the gas module detects again).
const UNIT = { vol_pct: "об. %", ppm: "ppm", mg_m3: "мг/м³", ug_m3: "мкг/м³", index: "індекс", ppb: "ppb", ohm: "Ом" };

function gasSensors() {
  const box = h("div", { class: "devlist" }, h("div", { class: "muted" }, "завантаження…"));
  api("GET", "/api/gas_sensors").then((j) => {
    const accuracy = (q) => (q.accuracy ? [q.accuracy.relative ? `±${Math.round(q.accuracy.relative * 100)} %` : null,
      q.accuracy.absolute ? `±${q.accuracy.absolute} ${UNIT[q.unit] || q.unit}` : null].filter(Boolean).join(" або ") : "точність невідома");
    const sensors = j.sensors.map((s) => h("div", { class: "devrow" }, h("span", { class: "dot on" }),
      h("span", { title: s.device_id }, s.model), h("span", { class: "muted" }, `${s.bus}${s.address != null ? " 0x" + s.address.toString(16) : ""}`),
      h("span", {}, s.quantities.map((q) => `${q.gas}: ${UNIT[q.unit] || q.unit}${q.range ? ` ${q.range[0]}–${q.range[1]}` : ""} (${accuracy(q)})`).join("; "))));
    const unknown = j.unknown.map((u) => h("div", { class: "devrow offline" }, h("span", { class: "dot" }),
      h("span", {}, `невідомий пристрій ${u.key}`), h("span", { class: "muted" }, u.reason),
      h("select", { "aria-label": `драйвер для ${u.key}`, onchange: guard(async (e) => {
        const driver = e.target.value; if (!driver) return;
        let options;
        if (driver === "mq_ads1115") {
          const text = prompt('Параметри MQ (JSON): {"channel":0,"model":"MQ-137","gas":"ammonia","curve":{"a":…,"b":…},"r0_ohm":…}');
          if (!text) { e.target.value = ""; return; }
          options = JSON.parse(text);
        }
        await api("POST", "/api/gas_sensors/choice", { key: u.key, driver, options });
        toast("Газові сенсори", `${u.key}: ${driver} збережено, пошук сенсорів…`, "safe");
      }) }, h("option", { value: "" }, "обрати драйвер…"),
        (u.candidates.length ? u.candidates : j.drivers.map((d) => d.name)).map((n) => h("option", { value: n }, n)))));
    box.replaceChildren(...sensors, ...unknown, ...(j.errors || []).map((e) => h("div", { class: "muted small" }, e)));
    if (!sensors.length && !unknown.length) box.replaceChildren(h("div", { class: "muted" }, "сенсорів не знайдено"));
  }).catch((e) => box.replaceChildren(h("div", { class: "muted" }, `немає даних: ${e.message}`)));
  return box;
}

async function pairPhone() {
  const j = await api("POST", "/api/pairing-code");
  dialog("Підключити телефон або ноутбук",
    h("p", {}, "1. На телефоні в тій самій Wi-Fi мережі відкрийте:"), h("pre", {}, store.nodeUrl || "https://<ip-хаба>:8443/node"),
    h("p", { class: "muted" }, "Браузер попередить про самопідписаний сертифікат хаба — підтвердіть."),
    h("p", {}, "2. Введіть код (10 хв):"), h("div", { class: "code" }, j.code), h("p", {}, "3. Оберіть локацію й почніть трансляцію."));
}

async function onvif() {
  const body = dialog("Пошук IP-камер (ONVIF)", h("p", { class: "muted" }, "шукаю 3 с…"));
  const j = await api("POST", "/api/devices/onvif-scan");
  body.replaceChildren(...(j.found.length ? j.found.map((f) => h("p", {}, `${f.name || "камера"} ${f.hardware || ""} — ${f.host}`))
                                          : [h("p", {}, "Нічого не знайдено.")]));
}

const OBJECT_TYPES = ["apartment", "office", "warehouse", "factory"];
const OBJECT_LABEL = { "": "—", apartment: "квартира", office: "офіс", warehouse: "склад", factory: "завод" };

export function renderLocations(root) {
  const list = store.locations;
  const rows = list.map((l, i) => {
    const icon = h("input", { value: l.icon || "", placeholder: "📦", maxlength: 4, class: "icon-input" });
    const name = h("input", { value: l.name });
    const after = h("input", { value: (l.rules || {}).unknown_person_after || "", placeholder: "20:00", title: "невідома людина підозріла після" });
    // A3 (TOD-43): activity schedule (object type preset or own windows) and the actions mode toggle
    const rules = l.rules || {};
    const kind = h("select", { title: "тип об'єкта: розклад активності за замовчуванням" },
      ["", ...OBJECT_TYPES].map((t) => h("option", { value: t, selected: (rules.object_type || "") === t }, OBJECT_LABEL[t] || "—")));
    const hours = h("input", { value: (rules.activity_hours || []).map(([a, b]) => `${a}-${b}`).join(", "),
                               placeholder: "08:00-19:00", title: "години активності (зміни через кому); порожньо = за типом об'єкта" });
    const actions = h("input", { type: "checkbox", checked: !!rules.actions_enabled,
                                 title: "розпізнавання дій (поза, дії): завантажує моделі для камер цієї локації" });
    const fixed = l.location_id === "unassigned";
    return h("div", { class: "locrow" }, icon, name, after, kind, hours, h("label", { class: "actions-toggle" }, actions, " дії"),
      h("button", { onclick: guard(async () => {
        await api("PATCH", `/api/locations/${encodeURIComponent(l.location_id)}`, { name: name.value, icon: icon.value,
          rules: { ...(l.rules || {}), unknown_person_after: after.value || null, gas_thresholds: undefined,
                   object_type: kind.value || null, activity_hours: hours.value.trim() || null, actions_enabled: actions.checked } });
        await loadLocations(); renderLocations(root);
      }) }, "Зберегти"),
      h("button", { disabled: i === 0 || fixed, title: "вище", onclick: guard(async () => {
        const ids = list.map((x) => x.location_id); [ids[i - 1], ids[i]] = [ids[i], ids[i - 1]];
        await api("POST", "/api/locations/reorder", { order: ids }); await loadLocations(); renderLocations(root);
      }) }, "↑"),
      h("button", { disabled: fixed, title: "видалити", onclick: guard(async () => {
        if (!confirm(`Видалити ${l.name}? Пристрої перейдуть у «Unassigned».`)) return;
        await api("DELETE", `/api/locations/${encodeURIComponent(l.location_id)}`); await loadLocations(); await loadDevices(); renderLocations(root);
      }) }, "✕"));
  });
  root.replaceChildren(h("div", { class: "admin" }, h("h1", {}, "Локації"),
    h("div", { class: "locrow head muted" }, "іконка", "назва", "невідомий після", "газові пороги, %", "тип об'єкта",
      "години активності", "режим дій", "", "", ""),
    rows, h("button", { onclick: guard(async () => { const n = prompt("Назва локації"); if (!n) return;
      await api("POST", "/api/locations", { name: n }); await loadLocations(); renderLocations(root); }) }, "+ локація")));
}
