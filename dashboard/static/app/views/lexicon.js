// L1 (TOD-63) page «Словник»: the danger-word lexicon (UK + EN). Search / filter, add a word or phrase to a category
// (its level comes from the category's official severity and rule; the source is required), change the level, delete,
// and try a phrase. Every change is a new version: the microphones and the HFS pick it up within a few seconds, no
// restart. Admin only for changes (the server checks).
import { api } from "../store.js";
import { clear, h, toast } from "../ui.js";

const LEVEL = { L: "L · низький", M: "M · помірний", H: "H · високий", HH: "HH · критичний" };
const AXIS = { medical: "медична (103)", crime: "злочин (КК)", civil: "ДСНС", help: "заклик", none: "без типу" };
const CONTEXT = { warehouse: "склад", school: "школа", hospital: "лікарня", police: "поліція", fire_station: "пожежна частина",
                  street: "вулиця", home: "будинок" };
const filters = { q: "", lang: "", category: "", context: "" };

export async function renderLexicon(view) {
  const page = h("section", { class: "admin rules-page lexicon-page" });
  clear(view, page);
  const table = h("div", {});
  const tester = h("div", { class: "small" });
  const head = h("div", { class: "admin-head" });
  const form = h("form", { class: "lexicon-add" });
  clear(page, head, h("p", { class: "muted small" },
    "Ступінь небезпеки d = α·S + (1 − α)·I: S — офіційний рівень події (103, КК ст. 12, ДСНС), I — інтенсивність страху / ",
    "гніву (NRC). Зміна діє без перезапуску. Джерела: docs/lexicon_sources.md."), form, tester, table);
  let data;
  let loudness = "";

  async function load() {
    const q = new URLSearchParams(Object.entries(filters).filter(([, v]) => v));
    try { data = await api("GET", `/api/lexicon?${q}`); }
    catch (e) { clear(table, h("p", { class: "muted" }, `Словник недоступний: ${e.message}`)); return; }
    drawHead();
    drawForm();
    clear(table, h("p", { class: "muted small" }, `${data.total} записів, версія ${data.version}`),
      h("table", { class: "rules-table" },
        h("thead", {}, h("tr", {}, ["лема", "як записано", "мова", "категорія", "вісь", "об'єкти", "рівень", "S", "I", "d",
                                    "джерела", "перевірив", ""].map((t) => h("th", {}, t)))),
        h("tbody", {}, data.entries.map((e) => h("tr", {},
          h("td", { class: "mono" }, e.lemma),
          h("td", {}, e.written + (e.is_phrase ? " (фраза)" : "") + (e.shout ? " (лише викрик)" : "")),
          h("td", {}, e.lang), h("td", { class: "small" }, e.category), h("td", { class: "small" }, AXIS[e.axis] || e.axis),
          h("td", { class: "small" }, (e.contexts || "").split(", ").filter(Boolean).map((c) => CONTEXT[c] || c).join(", ")),
          h("td", {}, h("select", { "aria-label": "рівень", onchange: (ev) => change(e, { level: ev.target.value }) },
            Object.entries(LEVEL).map(([k, v]) => h("option", { value: k, selected: e.level === k }, v)))),
          h("td", { class: "mono" }, e.s), h("td", { class: "mono", title: e.i_source }, e.i),
          h("td", { class: "mono" }, e.degree), h("td", { class: "small" }, e.sources),
          h("td", { class: "small" }, e.reviewed_by),
          h("td", {}, h("button", { class: "ghost", title: "видалити", onclick: () => remove(e) }, "✕")))))));
  }

  function drawHead() {
    const categories = data.categories.map((c) => c.category);
    clear(head,
      h("h2", {}, "Словник небезпечних слів"),
      h("input", { type: "search", placeholder: "пошук", value: filters.q, "aria-label": "пошук слова",
                   onchange: (e) => { filters.q = e.target.value.trim(); load(); } }),
      h("select", { "aria-label": "мова", onchange: (e) => { filters.lang = e.target.value; load(); } },
        [["", "усі мови"], ["uk", "українська"], ["en", "англійська"]].map(([k, v]) =>
          h("option", { value: k, selected: filters.lang === k }, v))),
      h("select", { "aria-label": "категорія", onchange: (e) => { filters.category = e.target.value; load(); } },
        h("option", { value: "" }, "усі категорії"),
        categories.map((c) => h("option", { value: c, selected: filters.category === c }, c))),
      h("select", { "aria-label": "об'єкт", onchange: (e) => { filters.context = e.target.value; load(); } },
        h("option", { value: "" }, "усі об'єкти"),
        data.contexts.map((c) => h("option", { value: c, selected: filters.context === c }, CONTEXT[c] || c))));
  }

  function drawForm() {
    const field = (name, attrs = {}) => h("input", { name, ...attrs });
    clear(form,
      h("b", {}, "Додати: "),
      field("word", { placeholder: "слово або фраза", required: true }),
      h("select", { name: "lang" }, h("option", { value: "uk" }, "uk"), h("option", { value: "en" }, "en")),
      h("select", { name: "category", required: true },
        data.categories.map((c) => h("option", { value: c.category }, `${c.category} (${c.level})`))),
      field("source", { placeholder: "джерело (обов'язково)", required: true }),
      field("gloss", { placeholder: "переклад англійською (для I)" }),
      h("label", { class: "small", title: "загроза лише коли слово викрикнули (гучніше за lexicon.shout_db над фоном)" },
        h("input", { type: "checkbox", name: "shout", value: "1" }), " лише викрик"),
      h("button", { type: "submit" }, "Додати"),
      h("span", { class: "muted small" }, " · перевірити фразу: "),
      h("input", { type: "search", placeholder: "напр. «Пожежа! Рятуйте»", "aria-label": "перевірити фразу",
                   onchange: (e) => test(e.target.value) }),
      h("input", { type: "number", min: 0, max: 60, placeholder: "дБ над фоном", style: { width: "8em" },
                   "aria-label": "гучність над фоном, дБ", onchange: (e) => { loudness = e.target.value; } }));
    form.onsubmit = async (e) => {
      e.preventDefault();
      const body = Object.fromEntries(new FormData(form).entries());
      body.shout = body.shout === "1";
      try {
        const entry = await api("POST", "/api/lexicon", body);
        toast("Додано", `${entry.lemma} — ${LEVEL[entry.level]}, d = ${entry.degree}`, "info");
        load();
      } catch (err) { toast("Не додано", err.message); }
    };
  }

  async function test(text) {
    if (!text.trim()) { clear(tester); return; }
    try {
      const r = await api("POST", "/api/lexicon/test", { text, loudness_db: loudness === "" ? null : Number(loudness) });
      clear(tester, h("p", {}, `слів ${r.n_total}, небезпечних ${r.n_danger}: t = ${r.t_basic}, зважена ${r.t_weighted}`
        + (r.exclaimed ? " · «!»" : "") + (r.shouted ? " · викрик" : "")),
        h("ul", {}, r.matches.map((m) => h("li", { class: "mono small" },
          `«${m.word}» → ${m.entry} (${m.category}, ${m.level}, d ${m.degree}, ${m.kind})`))));
    } catch (err) { clear(tester, h("p", { class: "muted" }, err.message)); }
  }

  async function change(entry, fields) {
    try { await api("PATCH", `/api/lexicon/${entry.id}`, fields); toast("Змінено", entry.lemma, "info"); load(); }
    catch (err) { toast("Не змінено", err.message); load(); }
  }

  async function remove(entry) {
    if (!confirm(`Видалити «${entry.written}»?`)) return;
    try { await api("DELETE", `/api/lexicon/${entry.id}`); load(); }
    catch (err) { toast("Не видалено", err.message); }
  }

  load();
}
