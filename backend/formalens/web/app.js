// FormaLens web UI. Talks to the same-origin REST API (/api/v1). No external requests.
// All document-derived text is inserted with textContent (never innerHTML).

const API = "/api/v1";
const $ = (sel) => document.querySelector(sel);

const DEFAULT_FIELDS = [
  { name: "invoice_number", type: "id", labels: ["invoice no", "invoice number", "invoice #", "inv no"] },
  { name: "invoice_date", type: "date", labels: ["invoice date", "issue date", "date of issue"] },
  { name: "due_date", type: "date", labels: ["due date", "payment due"] },
  { name: "po_number", type: "id", labels: ["po number", "purchase order", "po no", "order no"] },
  { name: "subtotal", type: "money", labels: ["subtotal", "sub total", "net amount"] },
  { name: "tax", type: "money", labels: ["vat", "sales tax", "tax"] },
  { name: "total", type: "money", labels: ["total due", "amount due", "grand total", "balance due", "total"] },
  { name: "payment_terms", type: "text", labels: ["payment terms", "terms"] },
  { name: "fiscal_period", type: "text", labels: ["fiscal year", "year ended", "period ended", "reporting period"] },
  { name: "revenue", type: "money", labels: ["total revenue", "revenue", "net sales", "turnover"] },
  { name: "net_income", type: "money", labels: ["net income", "net profit", "profit for the year"] },
];

const state = {
  apiKey: sessionGet("fl.apiKey") || "",
  ws: null,
  models: null,
  docs: [],
  doc: null,
  page: 1,
  zoom: 1,
  regions: [],
  spans: new Map(), // page -> spans
  images: new Map(), // page -> object URL
  fields: [...DEFAULT_FIELDS],
  fieldResults: [],
  evidence: [], // [{document_id, page_number, bbox, primary}]
};

// ------------------------------------------------------------------ small helpers
function sessionGet(k) { try { return sessionStorage.getItem(k); } catch { return null; } }
function sessionSet(k, v) { try { sessionStorage.setItem(k, v); } catch { /* storage unavailable */ } }
function localGet(k) { try { return localStorage.getItem(k); } catch { return null; } }
function localSet(k, v) { try { localStorage.setItem(k, v); } catch { /* storage unavailable */ } }

function h(tag, attrs = {}, ...kids) {
  const el = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (v === null || v === undefined || v === false) continue;
    if (k === "class") el.className = v;
    else if (k === "text") el.textContent = v;
    else if (k.startsWith("on")) el.addEventListener(k.slice(2), v);
    else if (k === "style") Object.assign(el.style, v);
    else el.setAttribute(k, v === true ? "" : v);
  }
  for (const kid of kids.flat()) {
    if (kid === null || kid === undefined || kid === false) continue;
    el.append(kid instanceof Node ? kid : document.createTextNode(String(kid)));
  }
  return el;
}

function fmtBytes(n) {
  if (n < 1024) return `${n} B`;
  if (n < 1024 ** 2) return `${(n / 1024).toFixed(1)} KB`;
  return `${(n / 1024 ** 2).toFixed(1)} MB`;
}
const pct = (x) => (x === null || x === undefined ? "–" : `${Math.round(x * 100)}%`);
const human = (s) => s.replace(/_/g, " ");

let toastTimer;
function toast(msg, error = false) {
  const t = $("#toast");
  t.textContent = msg;
  t.className = error ? "toast error" : "toast";
  t.hidden = false;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => { t.hidden = true; }, error ? 7000 : 3500);
}

const ERRORS = {
  unsupported_file_type: "This file type isn't supported. Use PDF, PNG, JPEG or TIFF.",
  file_too_large: "The file is larger than the server's upload limit.",
  unauthorized: "The server needs an API key. Add it under Connection.",
  rate_limited: "Too many requests. Wait a moment and try again.",
};
function explain(err) {
  for (const [code, msg] of Object.entries(ERRORS)) if (String(err).includes(code)) return msg;
  return String(err.message || err);
}

class ApiError extends Error {
  constructor(status, code, message) { super(`${message} (${code})`); this.status = status; this.code = code; }
}

async function api(path, { method = "GET", json, body, ws = true, raw = false, params } = {}) {
  const headers = {};
  if (state.apiKey) headers["X-API-Key"] = state.apiKey;
  if (ws && state.ws) headers["X-Workspace-ID"] = state.ws;
  if (json !== undefined) { headers["Content-Type"] = "application/json"; body = JSON.stringify(json); }
  const url = new URL(API + path, location.origin);
  if (params) for (const [k, v] of Object.entries(params)) url.searchParams.set(k, v);
  const r = await fetch(url, { method, headers, body });
  if (!r.ok) {
    let e = {};
    try { e = await r.json(); } catch { /* not JSON */ }
    const code = e.code || (r.status === 422 ? "validation_failed" : `http_${r.status}`);
    throw new ApiError(r.status, code, e.message || (e.detail ? JSON.stringify(e.detail) : r.statusText));
  }
  if (raw) return r;
  return r.status === 204 ? null : r.json();
}

// ------------------------------------------------------------------ workspaces
async function loadWorkspaces(selectId) {
  const list = await api("/workspaces", { ws: false });
  let items = list;
  if (!items.length) items = [await api("/workspaces", { method: "POST", json: { name: "My documents" }, ws: false })];
  const sel = $("#ws-select");
  sel.replaceChildren(...items.map((w) => h("option", { value: w.id, text: w.name })));
  const saved = selectId || localGet("fl.ws");
  state.ws = items.some((w) => w.id === saved) ? saved : items[items.length - 1].id;
  sel.value = state.ws;
  localSet("fl.ws", state.ws);
}

async function newWorkspace() {
  const name = prompt("Name the new workspace", "Finance");
  if (!name || !name.trim()) return;
  const w = await api("/workspaces", { method: "POST", json: { name: name.trim() }, ws: false });
  await loadWorkspaces(w.id);
  closeDoc();
  await loadDocs();
  toast(`Workspace "${w.name}" created`);
}

// ------------------------------------------------------------------ documents list
async function loadDocs() {
  const res = await api("/documents", { params: { limit: 200 } });
  state.docs = res.items;
  $("#doc-count").textContent = res.total ? String(res.total) : "";
  const list = $("#doc-list");
  list.replaceChildren(
    ...state.docs.map((d) =>
      h("li", {},
        h("button", {
          class: "doc-item", type: "button",
          "aria-current": state.doc && state.doc.document_id === d.document_id ? "true" : "false",
          onclick: () => openDoc(d.document_id),
        },
        h("span", { class: "name", text: d.filename, title: d.filename }),
        h("span", { class: "pages", text: `${d.page_count} p` }),
        h("span", { class: "kind", text: `${d.file_kind.toUpperCase()} · ${fmtBytes(d.size_bytes)}${d.status === "failed" ? " · failed" : ""}` }),
        ))),
  );
  if (!state.docs.length) list.replaceChildren(h("li", { class: "fine", text: "No documents yet." }));
}

// ------------------------------------------------------------------ upload
async function uploadFiles(files) {
  for (const file of files) uploadOne(file);
}

async function uploadOne(file) {
  const item = h("li", { class: "job" }, h("span", { text: file.name }), h("span", { class: "state", text: "Uploading…" }));
  $("#jobs").prepend(item);
  const setState = (txt, cls) => { item.querySelector(".state").textContent = txt; if (cls) item.classList.add(cls); };
  try {
    const fd = new FormData();
    fd.append("file", file, file.name);
    let job = await api("/documents/upload", { method: "POST", body: fd, params: { wait: "false" } });
    setState("Waiting to be read…");
    const t0 = performance.now();
    while (job.status === "queued" || job.status === "running") {
      await new Promise((r) => setTimeout(r, 700));
      job = await api(`/jobs/${job.id}`);
      const secs = Math.round((performance.now() - t0) / 1000);
      if (job.status === "running") setState(`Reading pages and running OCR… ${secs}s`);
    }
    if (job.status !== "succeeded") throw new Error(job.error || job.status);
    setState(`Read in ${((performance.now() - t0) / 1000).toFixed(1)}s`, "succeeded");
    await loadDocs();
    await openDoc(job.document_id);
    setTimeout(() => item.remove(), 6000);
  } catch (e) {
    setState(explain(e), "failed");
  }
}

// ------------------------------------------------------------------ open a document
function closeDoc() {
  for (const url of state.images.values()) URL.revokeObjectURL(url);
  Object.assign(state, { doc: null, page: 1, regions: [], spans: new Map(), images: new Map(), fieldResults: [], evidence: [], summary: null });
  $("#doc-view").hidden = true;
  $("#empty").hidden = false;
  for (const id of ["overview", "fields", "text"]) {
    $(`#tab-${id}`).replaceChildren(h("p", { class: "placeholder", text: "Open a document to see its analysis." }));
  }
}

async function openDoc(id, page = 1) {
  if (!state.doc || state.doc.document_id !== id) {
    closeDoc();
    state.doc = await api(`/documents/${id}`);
    state.regions = await api(`/documents/${id}/regions`).catch(() => []);
    $("#empty").hidden = true;
    $("#doc-view").hidden = false;
    $("#doc-name").textContent = state.doc.filename;
    $("#doc-meta").textContent =
      `${state.doc.file_kind.toUpperCase()} · ${fmtBytes(state.doc.size_bytes)} · ${state.doc.page_count} page${state.doc.page_count === 1 ? "" : "s"} · added ${new Date(state.doc.created_at).toLocaleString()}`;
    renderOverview();
    loadDocs();
    runExtraction();
    loadSummary();
  }
  await showPage(page);
}

// ------------------------------------------------------------------ page viewer
async function pageImage(n) {
  if (!state.images.has(n)) {
    const r = await api(`/documents/${state.doc.document_id}/pages/${n}/image`, { raw: true, params: { size: "retrieval" } });
    state.images.set(n, URL.createObjectURL(await r.blob()));
  }
  return state.images.get(n);
}

async function pageSpans(n) {
  if (!state.spans.has(n)) state.spans.set(n, await api(`/documents/${state.doc.document_id}/pages/${n}/text`).catch(() => []));
  return state.spans.get(n);
}

function boxEl(bbox, cls, label) {
  const [x0, y0, x1, y1] = bbox;
  return h("div", {
    class: `box ${cls || ""}`,
    style: { left: `${x0 * 100}%`, top: `${y0 * 100}%`, width: `${(x1 - x0) * 100}%`, height: `${(y1 - y0) * 100}%` },
  }, label ? h("span", { text: label }) : null);
}

async function showPage(n) {
  const doc = state.doc;
  if (!doc) return;
  state.page = Math.min(Math.max(1, n), doc.page_count);
  const p = state.page;
  $("#pg-label").textContent = `${p} / ${doc.page_count}`;
  $("#pg-prev").disabled = p <= 1;
  $("#pg-next").disabled = p >= doc.page_count;
  $("#page-status").textContent = "Loading page…";
  try {
    const [url, spans] = await Promise.all([pageImage(p), pageSpans(p)]);
    if (state.doc !== doc || state.page !== p) return;
    const img = $("#page-img");
    img.src = url;
    img.alt = `Page ${p} of ${doc.filename}`;
    $("#layer-lines").replaceChildren(
      ...spans.map((s, i) => { const b = boxEl(s.bbox, s.low_confidence ? "low" : ""); b.dataset.i = i; return b; }),
    );
    $("#layer-regions").replaceChildren(
      ...state.regions.filter((r) => r.page_number === p).map((r) => boxEl(r.bbox, "", human(r.type))),
    );
    renderFieldBoxes();
    renderEvidence();
    renderText(spans);
    const rec = doc.pages.find((x) => x.page_number === p);
    $("#page-status").textContent = rec && rec.status === "failed" ? `This page could not be read: ${rec.error || "unknown error"}` : spans.length ? "" : "No text was found on this page.";
    document.querySelectorAll("table.pages tr[data-page]").forEach((tr) => tr.setAttribute("aria-current", String(Number(tr.dataset.page) === p)));
  } catch (e) {
    $("#page-status").textContent = `Could not load page ${p}: ${explain(e)}`;
  }
}

function renderFieldBoxes() {
  const layer = $("#layer-fields");
  const els = [];
  for (const f of state.fieldResults) {
    if (f.value === null || f.page_number !== state.page) continue;
    if (f.label_bbox && f.position !== "same_span") els.push(boxEl(f.label_bbox, "label"));
    els.push(boxEl(f.bbox, f.bbox[2] > 0.85 ? "tag-left" : "", human(f.name)));
  }
  layer.replaceChildren(...els);
}

function renderEvidence() {
  $("#layer-evidence").replaceChildren(
    ...state.evidence
      .filter((e) => e.document_id === state.doc.document_id && e.page_number === state.page)
      .map((e) => boxEl(e.bbox, e.primary ? "" : "secondary")),
  );
}

function setZoom(z) {
  state.zoom = Math.min(3, Math.max(0.5, z));
  $("#sheet").style.maxWidth = `${820 * state.zoom}px`;
  $("#zoom-label").textContent = `${Math.round(state.zoom * 100)}%`;
}

// ------------------------------------------------------------------ overview tab
function renderOverview() {
  const d = state.doc;
  const pages = d.pages;
  const ocrPages = pages.filter((p) => p.ocr_engine);
  const chars = pages.reduce((a, p) => a + (p.text_char_count || 0), 0);
  const failed = pages.filter((p) => p.status === "failed");
  const notRead = pages.filter((p) => p.needs_ocr && !p.ocr_engine);
  const regionCounts = {};
  for (const r of state.regions) regionCounts[r.type] = (regionCounts[r.type] || 0) + 1;

  const out = [
    h("div", { id: "summary-slot" }, state.summary ? summaryView(state.summary) : h("p", { class: "placeholder", text: "Summarising…" })),
    h("h2", { text: "What was read" }),
    h("dl", { class: "facts" },
      h("dt", { text: "Pages" }), h("dd", { text: String(d.page_count) }),
      h("dt", { text: "Embedded text" }), h("dd", { text: `${pages.filter((p) => p.has_embedded_text).length} of ${d.page_count} pages` }),
      h("dt", { text: "OCR" }), h("dd", { text: ocrPages.length ? `${ocrPages.length} page${ocrPages.length === 1 ? "" : "s"} (${ocrPages[0].ocr_engine})` : "not needed" }),
      h("dt", { text: "Characters" }), h("dd", { text: chars.toLocaleString() }),
      h("dt", { text: "Layout regions" }), h("dd", { text: String(state.regions.length) }),
      h("dt", { text: "Fingerprint" }), h("dd", { text: `sha256 ${d.sha256 ? d.sha256.slice(0, 16) + "…" : "–"}` }),
    ),
  ];
  if (notRead.length) out.push(h("p", { class: "note", text: `${notRead.length} page(s) have no text layer and OCR is switched off on this server, so they can't be searched or asked about.` }));
  if (failed.length) out.push(h("p", { class: "note", text: `${failed.length} page(s) failed to process.` }));
  if (Object.keys(regionCounts).length) {
    out.push(h("h2", { text: "Layout regions" }),
      h("div", { class: "chips" }, ...Object.entries(regionCounts).sort((a, b) => b[1] - a[1]).map(([t, n]) => h("span", { class: "chip" }, h("b", { text: String(n) }), ` ${human(t)}`))),
      h("p", { class: "fine", text: "Regions come from a layout heuristic, not a trained model. Turn on “Layout regions” to see them on the page." }));
  }
  out.push(h("h2", { text: "Pages" }),
    h("table", { class: "pages" },
      h("thead", {}, h("tr", {}, h("th", { text: "Page" }), h("th", { text: "Text from" }), h("th", { text: "Chars" }), h("th", { text: "OCR conf." }))),
      h("tbody", {}, ...pages.map((p) => h("tr", { "data-page": p.page_number, onclick: () => showPage(p.page_number) },
        h("td", { class: "num", text: String(p.page_number) }),
        h("td", { text: p.status === "failed" ? "failed" : p.ocr_engine ? (p.has_embedded_text ? "PDF + OCR" : "OCR") : p.has_embedded_text ? "PDF text" : "none" }),
        h("td", { class: "num", text: (p.text_char_count || 0).toLocaleString() }),
        h("td", { class: "num", text: pct(p.ocr_mean_confidence) }),
      )))));
  $("#tab-overview").replaceChildren(...out);
}

// ------------------------------------------------------------------ fields tab
async function runExtraction() {
  const panel = $("#tab-fields");
  panel.replaceChildren(h("p", { class: "placeholder", text: "Looking for fields…" }));
  try {
    const res = await api(`/documents/${state.doc.document_id}/extract`, { method: "POST", json: { fields: state.fields } });
    state.fieldResults = res.fields;
    renderFields();
    renderFieldBoxes();
  } catch (e) {
    panel.replaceChildren(h("p", { class: "note", text: `Field search failed: ${explain(e)}` }));
  }
}

function renderFields() {
  const found = state.fieldResults.filter((f) => f.value !== null);
  const missing = state.fieldResults.filter((f) => f.value === null);
  const rows = found.map((f) =>
    h("div", { class: "field-row" },
      h("span", { class: "fname", text: human(f.name) }),
      h("span", { class: "fval", text: f.value }),
      h("span", { class: "fsrc" },
        `page ${f.page_number} · ${f.position === "same_span" ? "after" : f.position === "right" ? "right of" : "below"} “${f.label_text}” · ${f.source === "ocr" ? "OCR" : "PDF text"} · confidence`,
        h("span", { class: "meter", title: pct(f.confidence) }, h("i", { style: { width: pct(f.confidence) } }))),
      h("button", { class: "btn", type: "button", text: "Show", onclick: () => { checkLayer("fields"); showPage(f.page_number); } }),
    ));
  const form = h("form", { class: "add-field", onsubmit: addField },
    h("label", {}, "Field name", h("input", { name: "name", required: true, pattern: "[A-Za-z0-9_ .\\-]+", maxlength: 100, placeholder: "contract_number" })),
    h("label", {}, "Kind of value",
      h("select", { name: "type" }, ...["text", "date", "money", "number", "id"].map((t) => h("option", { value: t, text: t })))),
    h("label", { class: "wide" }, "Labels printed next to it (comma-separated)", h("input", { name: "labels", placeholder: "contract no, agreement number" })),
    h("button", { class: "btn primary", type: "submit", text: "Look for this field" }));
  $("#tab-fields").replaceChildren(
    h("h2", { text: found.length ? `Found ${found.length} of ${state.fieldResults.length} fields` : "No common fields found" }),
    ...rows,
    missing.length ? h("p", { class: "missing", text: `Not on this document: ${missing.map((f) => human(f.name)).join(", ")}.` }) : null,
    h("p", { class: "fine", text: "Values are copied exactly from the page by finding the printed label. Nothing is generated; confidence is a rough guide, not a probability." }),
    h("h2", { text: "Look for another field" }),
    form,
  );
}

function addField(ev) {
  ev.preventDefault();
  const fd = new FormData(ev.target);
  const name = String(fd.get("name")).trim().replace(/\s+/g, "_").toLowerCase();
  const labels = String(fd.get("labels") || "").split(",").map((s) => s.trim()).filter(Boolean);
  state.fields = [...state.fields.filter((f) => f.name !== name), { name, type: String(fd.get("type")), labels }];
  runExtraction();
}

// ------------------------------------------------------------------ summary
// "summary", "summery", "summarise/summarize", "overview of", "what is this about", "tl;dr", "gist", "key points"
const SUMMARY_INTENT = /\b(summ?[ae]r(y|ies|i[sz]e)?|summari[sz]e|overview|tl;?dr|gist|key points|main points|what\s+is\s+(this|it|the)(\s+(document|file|work|page|report))?\s+about)\b/i;

async function loadSummary() {
  const id = state.doc.document_id;
  try {
    const s = await api(`/documents/${id}/summary`);
    if (!state.doc || state.doc.document_id !== id) return s;
    state.summary = s;
    const slot = $("#summary-slot");
    if (slot) slot.replaceChildren(summaryView(s));
    return s;
  } catch (e) {
    const slot = $("#summary-slot");
    if (slot) slot.replaceChildren(h("p", { class: "note", text: `Summary failed: ${explain(e)}` }));
    throw e;
  }
}

function jumpTo(page, bbox) {
  state.evidence = [{ document_id: state.doc.document_id, page_number: page, bbox, primary: true }];
  checkLayer("evidence");
  showPage(page);
}

function summaryView(s) {
  const kind = s.kind ? s.kind.charAt(0).toUpperCase() + s.kind.slice(1) : "Document";
  const gist = [
    `${kind}${s.stats.pages > 1 ? `, ${s.stats.pages} pages` : ""}`,
    ...s.facts.filter((f) => ["issuer", "client", "date", "total"].includes(f.name)).map((f) => `${human(f.name)} ${f.value}`),
  ].join(" · ");
  return h("section", { class: "summary" },
    h("h2", { text: "Summary" }),
    h("p", { class: "gist", text: gist }),
    s.kind ? h("p", { class: "fine", text: `Type guessed from the words “${s.kind_evidence}” on the first page.` }) : null,
    s.facts.length ? h("dl", { class: "facts sfacts" }, ...s.facts.flatMap((f) => [
      h("dt", { text: human(f.name) }),
      h("dd", {}, h("button", { class: "linkish", type: "button", title: `Show on page ${f.page_number}`, onclick: () => jumpTo(f.page_number, f.bbox) }, f.value)),
    ])) : h("p", { class: "missing", text: "No labelled business fields were found." }),
    s.key_sentences.length ? h("div", {},
      h("h2", { text: "Key sentences" }),
      h("ul", { class: "cites" }, ...s.key_sentences.map((k) => h("li", {},
        h("button", { class: "cite", type: "button", onclick: () => jumpTo(k.page_number, k.bbox) },
          h("span", { class: "where", text: `p${k.page_number}` }), k.text))))) : null,
    ...s.notes.map((n) => h("p", { class: "note", text: n })),
    h("p", { class: "fine", text: "Built from text quoted from the document: field values by their printed labels, sentences by how central they are. Nothing is generated." }),
  );
}

// ------------------------------------------------------------------ ask tab
async function ask(ev) {
  ev.preventDefault();
  const q = $("#ask-q").value.trim();
  if (!q) return;
  const scope = $("#ask-scope").value;
  if (scope === "doc" && !state.doc) { toast("Open a document first, or ask across all documents.", true); return; }
  const btn = ev.target.querySelector("button[type=submit]");
  btn.disabled = true;
  btn.textContent = "Reading…";
  try {
    if (SUMMARY_INTENT.test(q)) {
      if (!state.doc) { toast("Open the document you want summarised first.", true); return; }
      const s = state.summary || (await loadSummary());
      $("#answers").prepend(h("article", { class: "answer" }, h("p", { class: "q", text: q }), summaryView(s)));
      return;
    }
    const res = await api("/query", {
      method: "POST",
      json: { query: q, mode: $("#ask-mode").value, top_k: 5, document_ids: scope === "doc" ? [state.doc.document_id] : null },
    });
    renderAnswer(res);
    if (!res.abstained && res.citations.length) {
      state.evidence = res.citations.map((c, i) => ({ ...c, primary: i === 0 }));
      checkLayer("evidence");
      const top = res.citations[0];
      await openDoc(top.document_id, top.page_number);
      renderEvidence();
    }
  } catch (e) {
    toast(explain(e), true);
  } finally {
    btn.disabled = false;
    btn.textContent = "Ask";
  }
}

function docName(id) {
  const d = state.docs.find((x) => x.document_id === id);
  return d ? d.filename : id.slice(0, 8);
}

function renderAnswer(res) {
  const card = h("article", { class: `answer${res.abstained ? " none" : ""}` },
    h("p", { class: "q", text: res.query }),
    h("p", { class: "a", text: res.abstained ? "Not enough of your question's words appear on any one line, so FormaLens won't state an answer." : res.answer }),
    res.abstained && res.citations.length ? h("p", { class: "how", text: "Closest lines are below. Rephrasing with the words printed on the page (e.g. “VAT” instead of “tax charged”) usually helps." }) : null,
    res.abstained ? null : h("p", { class: "how" },
      `Quoted from ${docName(res.citations[0].document_id)}, page ${res.citations[0].page_number} · not generated · confidence`,
      h("span", { class: "meter", title: pct(res.confidence) }, h("i", { style: { width: pct(res.confidence) } })),
      ` · ${Math.round(res.latency_ms)} ms`),
    res.citations.length ? h("ul", { class: "cites" }, ...res.citations.map((c, i) =>
      h("li", {}, h("button", {
        class: "cite", type: "button",
        onclick: async () => {
          state.evidence = res.citations.map((x, j) => ({ ...x, primary: j === i }));
          checkLayer("evidence");
          await openDoc(c.document_id, c.page_number);
          renderEvidence();
        },
      }, h("span", { class: "where", text: `${docName(c.document_id)} p${c.page_number}` }), c.text)))) : null,
  );
  $("#answers").prepend(card);
}

// ------------------------------------------------------------------ text tab
function renderText(spans) {
  const panel = $("#tab-text");
  if (!spans.length) { panel.replaceChildren(h("p", { class: "placeholder", text: "No text was found on this page." })); return; }
  const low = spans.filter((s) => s.low_confidence).length;
  panel.replaceChildren(
    h("h2", { text: `Page ${state.page}: ${spans.length} lines` }),
    low ? h("p", { class: "note", text: `${low} line(s) were read with low OCR confidence (marked orange). Check them against the page.` }) : null,
    h("ul", { class: "lines-list" }, ...spans.map((s, i) => h("li", {
      class: s.low_confidence ? "low" : "",
      onmouseenter: () => hoverLine(i, true),
      onmouseleave: () => hoverLine(i, false),
    }, h("span", { text: s.text }), h("span", { class: "src", text: s.source === "ocr" ? `OCR ${pct(s.confidence)}` : "PDF" })))),
  );
}

function hoverLine(i, on) {
  const b = document.querySelector(`#layer-lines .box[data-i="${i}"]`);
  if (b) b.classList.toggle("hover", on);
  if (on) checkLayer("lines");
}

// ------------------------------------------------------------------ layers, tabs, settings
function checkLayer(name) {
  const cb = document.querySelector(`input[data-layer="${name}"]`);
  if (cb && !cb.checked) { cb.checked = true; $(`#layer-${name}`).hidden = false; }
}

function selectTab(name) {
  document.querySelectorAll(".tab").forEach((t) => t.setAttribute("aria-selected", String(t.dataset.tab === name)));
  document.querySelectorAll(".tabpanel").forEach((p) => { p.hidden = p.id !== `tab-${name}`; });
}

async function loadModels() {
  try {
    state.models = await api("/models", { ws: false });
    const visual = state.models.visual_retrieval && state.models.visual_retrieval.enabled;
    for (const v of ["visual", "hybrid"]) {
      const opt = document.querySelector(`#ask-mode option[value="${v}"]`);
      opt.disabled = !visual;
      if (!visual) opt.textContent += " (off on this server)";
    }
    $("#server-info").textContent =
      `Server: OCR ${state.models.ocr.enabled ? "on" : "off"} · visual search ${visual ? "on" : "off"} · answers are quoted, not generated.`;
  } catch (e) {
    $("#server-info").textContent = explain(e);
  }
}

async function boot() {
  $("#api-key").value = state.apiKey;
  try {
    await loadModels();
    await loadWorkspaces();
    await loadDocs();
  } catch (e) {
    toast(explain(e), true);
    if (e.code === "unauthorized") $("#settings").showModal();
  }
}

// ------------------------------------------------------------------ wiring
const drop = $("#drop");
const input = $("#file-input");
drop.addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); input.click(); } });
input.addEventListener("change", () => { uploadFiles([...input.files]); input.value = ""; });
for (const t of ["dragenter", "dragover"]) drop.addEventListener(t, (e) => { e.preventDefault(); drop.classList.add("over"); });
for (const t of ["dragleave", "drop"]) drop.addEventListener(t, () => drop.classList.remove("over"));
drop.addEventListener("drop", (e) => { e.preventDefault(); e.stopPropagation(); uploadFiles([...e.dataTransfer.files]); });
document.addEventListener("dragover", (e) => e.preventDefault());
document.addEventListener("drop", (e) => { e.preventDefault(); if (e.dataTransfer.files.length) uploadFiles([...e.dataTransfer.files]); });

$("#ws-select").addEventListener("change", async (e) => {
  state.ws = e.target.value;
  localSet("fl.ws", state.ws);
  closeDoc();
  $("#answers").replaceChildren();
  await loadDocs();
});
$("#ws-new").addEventListener("click", () => newWorkspace().catch((e) => toast(explain(e), true)));
$("#settings-open").addEventListener("click", () => $("#settings").showModal());
$("#settings").addEventListener("close", () => {
  if ($("#settings").returnValue === "save") {
    state.apiKey = $("#api-key").value.trim();
    sessionSet("fl.apiKey", state.apiKey);
    boot();
  }
});

$("#pg-prev").addEventListener("click", () => showPage(state.page - 1));
$("#pg-next").addEventListener("click", () => showPage(state.page + 1));
$("#zoom-in").addEventListener("click", () => setZoom(state.zoom + 0.25));
$("#zoom-out").addEventListener("click", () => setZoom(state.zoom - 0.25));
document.addEventListener("keydown", (e) => {
  if (!state.doc || e.target.closest("input, textarea, select")) return;
  if (e.key === "ArrowRight" || e.key === "PageDown") showPage(state.page + 1);
  if (e.key === "ArrowLeft" || e.key === "PageUp") showPage(state.page - 1);
});
document.querySelectorAll("input[data-layer]").forEach((cb) =>
  cb.addEventListener("change", () => { $(`#layer-${cb.dataset.layer}`).hidden = !cb.checked; }));
document.querySelectorAll(".tab").forEach((t) => t.addEventListener("click", () => selectTab(t.dataset.tab)));
$("#ask-form").addEventListener("submit", ask);
$("#ask-q").addEventListener("keydown", (e) => { if (e.key === "Enter" && (e.ctrlKey || e.metaKey)) $("#ask-form").requestSubmit(); });
$("#doc-delete").addEventListener("click", async () => {
  const d = state.doc;
  if (!d || !confirm(`Delete “${d.filename}” and everything read from it? This can't be undone.`)) return;
  try {
    await api(`/documents/${d.document_id}`, { method: "DELETE" });
    closeDoc();
    await loadDocs();
    toast(`Deleted ${d.filename}`);
  } catch (e) { toast(explain(e), true); }
});

boot();
