// corpusq web UI. Plain DOM, no framework, no build step.
// Everything that comes from the corpus or from a model is inserted with
// textContent, never as HTML.
"use strict";

const BUDGETS = [300, 500, 750, 1000, 1500, 2000, 3000, 4000, 6000, 8000, 12000, 16000];
const EXAMPLES = [
  "What does Gandhi mean by swaraj?",
  "Why does Gandhi criticise railways?",
  "How does spinning help the poor?",
  "What is soul force?",
  "What does Gandhi advise about diet and fasting?",
];

const $ = (id) => document.getElementById(id);
const fmt = (n) => Number(n).toLocaleString("en-US");

function h(tag, attrs, ...children) {
  const el = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs || {})) {
    if (v === null || v === undefined || v === false) continue;
    if (k === "class") el.className = v;
    else if (k === "text") el.textContent = v;
    else if (k.startsWith("on")) el.addEventListener(k.slice(2), v);
    else el.setAttribute(k, v === true ? "" : v);
  }
  for (const c of children.flat()) {
    if (c === null || c === undefined || c === false) continue;
    el.append(c.nodeType ? c : document.createTextNode(String(c)));
  }
  return el;
}

function clear(el) {
  while (el.firstChild) el.removeChild(el.firstChild);
  return el;
}

async function api(path, options) {
  const res = await fetch(path, options);
  let data = null;
  try {
    data = await res.json();
  } catch (e) {
    /* not JSON */
  }
  if (!res.ok) throw new Error((data && data.error) || `Request failed (${res.status})`);
  return data;
}

const state = { stats: null, context: null, askSeq: 0, question: "" };

// ---------------------------------------------------------------- tabs ----

function showView(name) {
  for (const tab of document.querySelectorAll(".tabs button")) {
    const on = tab.dataset.view === name;
    tab.setAttribute("aria-selected", on ? "true" : "false");
    $("view-" + tab.dataset.view).hidden = !on;
  }
}
for (const tab of document.querySelectorAll(".tabs button")) {
  tab.addEventListener("click", () => showView(tab.dataset.view));
}

// -------------------------------------------------------- autocomplete ----
// Suggestions come from a prefix walk of the lexicon trie on the server.

function attachCompletions(input, list) {
  let items = [];
  let active = -1;
  let seq = 0;

  const close = () => {
    list.hidden = true;
    items = [];
    active = -1;
  };
  const pick = (word) => {
    // Replace the word being typed, keep everything before it.
    input.value = input.value.replace(/[^\s"+\-]*$/, "") + word + " ";
    close();
    input.focus();
  };
  const render = () => {
    clear(list);
    items.forEach((c, i) => {
      list.append(
        h("li", { role: "option", "aria-selected": i === active ? "true" : "false",
                  onmousedown: (e) => { e.preventDefault(); pick(c.word); } },
          h("span", { text: c.word }), h("span", { class: "count", text: fmt(c.count) })));
    });
    list.hidden = items.length === 0;
  };

  input.addEventListener("input", async () => {
    const q = input.value;
    const mine = ++seq;
    if (!/[^\s"+\-]{2,}$/.test(q)) return close();
    try {
      const data = await api("/api/suggest?k=7&q=" + encodeURIComponent(q.slice(-200)));
      if (mine !== seq) return;
      items = data.completions.filter((c) => c.word !== data.prefix);
      active = -1;
      render();
    } catch (e) {
      close();
    }
  });
  input.addEventListener("keydown", (e) => {
    if (list.hidden) return;
    if (e.key === "ArrowDown" || e.key === "ArrowUp") {
      e.preventDefault();
      active = (active + (e.key === "ArrowDown" ? 1 : -1) + items.length) % items.length;
      render();
    } else if ((e.key === "Enter" || e.key === "Tab") && active >= 0) {
      e.preventDefault();
      pick(items[active].word);
    } else if (e.key === "Escape") {
      close();
    }
  });
  input.addEventListener("blur", () => setTimeout(close, 100));
  input.form.addEventListener("submit", close);
}

// ------------------------------------------------------ shared pieces ----

function segments(parts) {
  return parts.map((s) => (s.h ? h("mark", { text: s.t }) : document.createTextNode(s.t)));
}

function whereText(p) {
  const bits = [];
  if (p.section) bits.push(p.section);
  bits.push("paragraph " + p.ordinal);
  return bits.join(" · ");
}

function queryNotes(container, query, rerun) {
  clear(container);
  for (const s of query.suggestions || []) {
    container.append(
      h("div", {}, `"${s.word}" is not in the corpus. Did you mean `,
        h("button", { class: "linkish", text: s.suggestion, onclick: () => rerun(s.word, s.suggestion) }), "?"));
  }
  const suggested = new Set((query.suggestions || []).map((s) => s.word));
  const unknown = (query.unknown || []).filter((w) => !suggested.has(w));
  if (unknown.length) container.append(h("div", { text: "Not in the corpus: " + unknown.join(", ") }));
  if (query.unsatisfiable) {
    container.append(h("div", { class: "error", text: "A required word or phrase never occurs in the corpus, so nothing can match." }));
  }
}

async function openReader(paragraphId) {
  const dialog = $("reader");
  try {
    const data = await api(`/api/paragraph?around=2&id=${paragraphId}`);
    const focus = data.paragraphs.find((p) => p.focus) || data.paragraphs[0];
    $("reader-title").textContent = focus.title + (focus.section ? " · " + focus.section : "");
    const body = clear($("reader-body"));
    for (const p of data.paragraphs) {
      body.append(h("p", { class: p.focus ? "focus" : "" }, h("span", { class: "num", text: "paragraph " + p.ordinal }), p.text));
    }
    dialog.showModal();
    const el = body.querySelector(".focus");
    if (el) el.scrollIntoView({ block: "center" });
  } catch (e) {
    alert(e.message);
  }
}
$("reader-close").addEventListener("click", () => $("reader").close());
$("reader").addEventListener("click", (e) => { if (e.target === $("reader")) $("reader").close(); });

const tooltip = $("tooltip");
function showTip(evt, value, label) {
  clear(tooltip).append(h("strong", { text: value }), label);
  tooltip.hidden = false;
  const pad = 12;
  const r = tooltip.getBoundingClientRect();
  let x = evt.clientX + pad, y = evt.clientY + pad;
  if (x + r.width > window.innerWidth - 4) x = evt.clientX - r.width - pad;
  if (y + r.height > window.innerHeight - 4) y = evt.clientY - r.height - pad;
  tooltip.style.left = Math.max(4, x) + "px";
  tooltip.style.top = Math.max(4, y) + "px";
}
function hideTip() { tooltip.hidden = true; }

// ----------------------------------------------------------------- ask ----

function budgetValue() { return BUDGETS[Number($("budget").value)]; }

function contextParams() {
  return { budget: budgetValue(), strategy: $("strategy").value, ranking: $("ask-ranking").value };
}

function renderBudget(ctx, answer) {
  const b = ctx.budget;
  const free = Math.max(0, b.token_budget - b.overhead_tokens - b.passage_tokens);
  const parts = [
    { cls: "s1", name: "Instructions and question", value: b.overhead_tokens },
    { cls: "s2", name: "Passages", value: b.passage_tokens },
    { cls: "free", name: "Unused", value: free },
  ];
  const total = parts.reduce((a, p) => a + p.value, 0) || 1;
  const bar = clear($("budget-bar"));
  bar.setAttribute("aria-label", parts.map((p) => `${p.name}: ${fmt(p.value)} tokens`).join(", "));
  for (const p of parts) {
    if (p.value <= 0) continue;
    const share = p.value / total;
    const seg = h("div", { class: "seg " + p.cls, style: `flex: ${p.value} 0 0` });
    if (share > 0.12) seg.textContent = Math.round(share * 100) + "%";  // only when it fits
    seg.addEventListener("pointermove", (e) => showTip(e, fmt(p.value) + " tokens", p.name));
    seg.addEventListener("pointerleave", hideTip);
    bar.append(seg);
  }
  const legend = clear($("budget-legend"));
  for (const p of parts) {
    legend.append(h("li", {}, h("span", { class: "key " + p.cls }), p.name + " ", h("span", { class: "value", text: fmt(p.value) })));
  }

  const share = b.corpus_tokens ? (100 * b.total_tokens / b.corpus_tokens) : 0;
  let summary = `about ${fmt(b.total_tokens)} of ${fmt(b.token_budget)} tokens · ${share.toFixed(2)}% of the ${fmt(b.corpus_tokens)}-token corpus`;
  if (answer && answer.input_tokens !== undefined) summary += ` · model counted ${fmt(answer.input_tokens)}`;
  $("budget-summary").textContent = summary;

  const pk = ctx.packing;
  const trimmed = ctx.passages.filter((p) => p.trimmed).length;
  const bits = [`${ctx.passages.length} of ${pk.retrieved} retrieved paragraphs fit`];
  if (trimmed) bits.push(`${trimmed} cut down to the sentences that match`);
  if (pk.skipped_duplicates) bits.push(`${pk.skipped_duplicates} near-duplicate skipped`);
  if (pk.skipped_too_large) bits.push(`${pk.skipped_too_large} left out for lack of room`);
  bits.push(`retrieval scanned ${fmt(ctx.stats.postings_scanned)} postings in ${Math.round(ctx.stats.parse_micros + ctx.stats.score_micros)} µs`);
  $("packing-summary").textContent = b.budget_too_small
    ? "The budget is too small to hold even the instructions and the question."
    : bits.join(" · ") + ".";
}

function renderPassages(ctx) {
  const list = clear($("passages"));
  for (const p of ctx.passages) {
    list.append(
      h("li", { class: "passage", id: "passage-" + p.label },
        h("header", {},
          h("span", { class: "label", text: `[${p.label}]` }),
          h("span", { class: "source", text: p.title }),
          h("span", { class: "where", text: whereText(p) }),
          h("span", { class: "spacer" }),
          p.trimmed ? h("span", { class: "badge", text: "trimmed" }) : null,
          h("span", { class: "badge", text: `~${fmt(p.tokens)} tokens` })),
        h("div", { class: "body", text: p.text }),
        h("div", { class: "actions" },
          h("button", { class: "linkish", text: "Read in context", onclick: () => openReader(p.id) }))));
  }
  if (!ctx.passages.length) list.append(h("li", { class: "muted", text: "No passage was retrieved for this question." }));
  $("prompt-system").textContent = ctx.system_prompt || "";
  $("prompt-user").textContent = ctx.user_prompt || "";
}

function renderAnswerText(text, labels) {
  const body = clear($("answer-body"));
  // Turn [2] or [1, 3] into buttons that jump to the passage.
  const re = /\[(\d+(?:\s*,\s*\d+)*)\]/g;
  let last = 0, m;
  while ((m = re.exec(text)) !== null) {
    body.append(text.slice(last, m.index));
    for (const n of m[1].split(",").map((s) => Number(s.trim()))) {
      if (labels.has(n)) {
        body.append(h("button", { class: "cite", text: String(n), title: "Show passage " + n, onclick: () => {
          const el = $("passage-" + n);
          if (!el) return;
          el.scrollIntoView({ behavior: "smooth", block: "center" });
          el.classList.add("flash");
          setTimeout(() => el.classList.remove("flash"), 1400);
        } }));
      } else {
        body.append(`[${n}]`);
      }
    }
    last = m.index + m[0].length;
  }
  body.append(text.slice(last));
}

async function previewContext() {
  if (!state.question) return null;
  const p = contextParams();
  const qs = new URLSearchParams({ q: state.question, budget: p.budget, strategy: p.strategy, ranking: p.ranking });
  const ctx = await api("/api/context?" + qs);
  state.context = ctx;
  $("ask-output").hidden = false;
  queryNotes($("ask-notes"), ctx.query, (bad, good) => {
    $("ask-input").value = state.question.replace(new RegExp(bad, "i"), good);
    $("ask-form").requestSubmit();
  });
  renderBudget(ctx, null);
  renderPassages(ctx);
  return ctx;
}

async function ask() {
  const question = $("ask-input").value.trim();
  if (!question) return;
  state.question = question;
  const seq = ++state.askSeq;
  const card = $("answer-card");
  const button = $("ask-button");
  button.disabled = true;
  card.classList.remove("stale");
  card.classList.add("loading");
  $("answer-meta").textContent = "";
  $("ask-examples").hidden = true;

  try {
    // 1. Retrieval and packing are instant: show them straight away.
    await previewContext();
    clear($("answer-body")).append("Reading the passages…");
    // 2. Then wait for the model.
    const data = await api("/api/ask", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question, provider: $("provider").value, ...contextParams() }),
    });
    if (seq !== state.askSeq) return;
    state.context = data.context;
    renderBudget(data.context, data.answer);
    renderPassages(data.context);
    const a = data.answer;
    const notes = $("ask-notes");
    for (const note of a.notes || []) notes.append(h("div", { text: "Note: " + note }));
    card.classList.remove("loading");
    if (!a.ok) {
      clear($("answer-body")).append(h("span", { class: "muted", text: "No answer: " + a.error }));
      return;
    }
    renderAnswerText(a.text, new Set(data.context.passages.map((p) => p.label)));
    const who = a.provider === "extractive" ? "extractive (quoted sentences, no LLM)" : `${a.provider} · ${a.model}`;
    $("answer-meta").textContent = `${who} · ${a.seconds.toFixed(1)} s` +
      (a.output_tokens !== undefined ? ` · ${fmt(a.output_tokens)} output tokens` : "");
  } catch (e) {
    if (seq !== state.askSeq) return;
    card.classList.remove("loading");
    $("ask-output").hidden = false;
    clear($("answer-body")).append(h("span", { class: "muted", text: "Something went wrong: " + e.message }));
  } finally {
    if (seq === state.askSeq) button.disabled = false;
  }
}

$("ask-form").addEventListener("submit", (e) => { e.preventDefault(); ask(); });

// Moving the budget re-packs the context immediately (no model call); the
// old answer is marked stale until the user asks again.
async function repack() {
  $("budget-value").textContent = fmt(budgetValue());
  if (!state.question) return;
  $("answer-card").classList.add("stale");
  $("answer-meta").textContent = "settings changed - press Ask to answer again";
  try {
    await previewContext();
  } catch (e) {
    $("packing-summary").textContent = e.message;
  }
}
$("budget").addEventListener("input", repack);
$("strategy").addEventListener("change", repack);
$("ask-ranking").addEventListener("change", repack);

// -------------------------------------------------------------- search ----

async function search() {
  const q = $("search-input").value.trim();
  if (!q) return;
  const qs = new URLSearchParams({ q, k: 20, ranking: $("search-ranking").value });
  if ($("search-document").value !== "") qs.set("document", $("search-document").value);
  const list = clear($("results"));
  try {
    const data = await api("/api/search?" + qs);
    queryNotes($("search-notes"), data.query, (bad, good) => {
      $("search-input").value = q.replace(new RegExp(bad, "i"), good);
      search();
    });

    const chips = clear($("search-terms"));
    for (const t of data.query.terms) {
      chips.append(h("button", { class: "chip " + t.role, title: `stem "${t.term}" · in ${fmt(t.df)} paragraphs · idf ${t.idf.toFixed(2)}`,
                                 onclick: () => lookup(t.word) },
        t.word, h("span", { class: "num", text: `idf ${t.idf.toFixed(2)}` })));
    }
    for (const w of data.query.ignored || []) {
      chips.append(h("span", { class: "chip static must_not", title: "stopword: too common to carry meaning", text: w }));
    }

    const s = data.stats;
    $("search-stats").textContent =
      `${data.hits.length} shown of ${fmt(s.candidates)} matching paragraphs (${fmt(s.paragraphs)} in the corpus) · ` +
      `${fmt(s.postings_scanned)} postings scanned · ${Math.round(s.parse_micros + s.score_micros)} µs · ${data.ranking}`;

    for (const hit of data.hits) {
      const item = h("li", { class: "result" },
        h("header", {},
          h("span", { class: "label", text: hit.rank + "." }),
          h("span", { class: "source", text: hit.title }),
          h("span", { class: "where", text: whereText(hit) }),
          h("span", { class: "spacer" }),
          h("span", { class: "badge", text: "score " + hit.score.toFixed(2) })),
        h("div", { class: "body" }, segments(hit.segments)));
      const actions = h("div", { class: "actions" },
        h("button", { class: "linkish", text: "Show all", onclick: (e) => {
          const open = item.classList.toggle("open");
          e.target.textContent = open ? "Show less" : "Show all";
        } }),
        h("button", { class: "linkish", text: "Read in context", onclick: () => openReader(hit.id) }));
      item.append(actions);
      list.append(item);
    }
    if (!data.hits.length && !data.query.unsatisfiable) list.append(h("li", { class: "muted", text: "No matching paragraphs." }));
  } catch (e) {
    clear($("search-notes")).append(h("div", { class: "error", text: e.message }));
  }
}
$("search-form").addEventListener("submit", (e) => { e.preventDefault(); search(); });
$("search-ranking").addEventListener("change", search);
$("search-document").addEventListener("change", search);

// ------------------------------------------------------------- explore ----

function tile(value, name, sub) {
  return h("div", { class: "tile" }, h("div", { class: "value", text: value }), h("div", { class: "name", text: name }),
    sub ? h("div", { class: "sub", text: sub }) : null);
}

function compact(n) {
  if (n >= 1e6) return (n / 1e6).toFixed(n >= 1e7 ? 0 : 1) + "M";
  if (n >= 1e4) return (n / 1e3).toFixed(n >= 1e5 ? 0 : 1) + "K";
  return fmt(n);
}

// Horizontal bars for one series: every bar the same hue, value at the tip.
function barList(container, rows, onName) {
  clear(container);
  const max = Math.max(...rows.map((r) => r.value), 1);
  for (const r of rows) {
    const name = onName
      ? h("button", { class: "name", text: r.name, title: "Look up " + r.name, onclick: () => onName(r.name) })
      : h("span", { class: "name", text: r.name });
    const row = h("div", { class: "row", tabindex: "0" },
      h("div", { class: "bar", style: `width: ${Math.max(0.5, (100 * r.value) / max) * 0.82}%` }),
      h("span", { class: "val", text: r.label || fmt(r.value) }));
    const tip = (e) => showTip(e, r.label || fmt(r.value), r.tip || r.name);
    row.addEventListener("pointermove", tip);
    row.addEventListener("pointerleave", hideTip);
    row.addEventListener("focus", () => {
      const b = row.getBoundingClientRect();
      tip({ clientX: b.left + 40, clientY: b.top });
    });
    row.addEventListener("blur", hideTip);
    container.append(name, row);
  }
}

// Rank-frequency scatter on log-log axes with the fitted Zipf line.
function zipfChart(container, zipf) {
  clear(container);
  const pts = zipf.points;
  if (pts.length < 2) return;
  const NS = "http://www.w3.org/2000/svg";
  const W = 560, H = 300, m = { l: 48, r: 14, t: 10, b: 38 };
  const el = (tag, attrs) => {
    const n = document.createElementNS(NS, tag);
    for (const [k, v] of Object.entries(attrs)) n.setAttribute(k, v);
    return n;
  };
  const maxRank = pts[pts.length - 1].rank, maxFreq = pts[0].frequency;
  const lx = (r) => m.l + (Math.log10(r) / Math.log10(maxRank)) * (W - m.l - m.r);
  const ly = (f) => H - m.b - (Math.log10(f) / Math.log10(maxFreq * 1.15)) * (H - m.t - m.b);
  const svg = el("svg", { viewBox: `0 0 ${W} ${H}`, role: "img",
    "aria-label": `Log-log plot of term frequency against rank. Fitted slope ${zipf.slope.toFixed(2)}.` });

  for (let p = 0; Math.pow(10, p) <= maxFreq * 1.15; p++) {
    const y = ly(Math.pow(10, p));
    svg.append(el("line", { class: "grid", x1: m.l, x2: W - m.r, y1: y, y2: y }));
    const t = el("text", { x: m.l - 8, y: y + 4, "text-anchor": "end" });
    t.textContent = compact(Math.pow(10, p));
    svg.append(t);
  }
  for (let p = 0; Math.pow(10, p) <= maxRank; p++) {
    const x = lx(Math.pow(10, p));
    const t = el("text", { x, y: H - m.b + 16, "text-anchor": "middle" });
    t.textContent = compact(Math.pow(10, p));
    svg.append(t);
  }
  svg.append(el("line", { class: "axisline", x1: m.l, x2: W - m.r, y1: H - m.b, y2: H - m.b }));
  const xt = el("text", { class: "title", x: (m.l + W - m.r) / 2, y: H - 4, "text-anchor": "middle" });
  xt.textContent = "rank (most frequent term = 1)";
  const yt = el("text", { class: "title", x: m.l - 8, y: m.t + 2, "text-anchor": "end" });
  yt.textContent = "";
  svg.append(xt, yt);

  // Fit: ln f = intercept + slope * ln r, clipped to the plot area.
  const fitF = (r) => Math.exp(zipf.intercept + zipf.slope * Math.log(r));
  const r0 = 1, r1 = maxRank;
  const clampF = (f) => Math.min(Math.max(f, 1), maxFreq * 1.15);
  svg.append(el("line", { class: "fit", x1: lx(r0), y1: ly(clampF(fitF(r0))), x2: lx(r1), y2: ly(clampF(fitF(r1))) }));

  const cross = el("line", { class: "cross", y1: m.t, y2: H - m.b, x1: 0, x2: 0, visibility: "hidden" });
  svg.append(cross);
  const dots = pts.map((p) => {
    const c = el("circle", { class: "pt", cx: lx(p.rank), cy: ly(p.frequency), r: 4 });
    svg.append(c);
    return c;
  });

  // The pointer only has to be nearest in x, not on the dot.
  let current = -1;
  const pick = (evt) => {
    const box = svg.getBoundingClientRect();
    const x = ((evt.clientX - box.left) / box.width) * W;
    let best = 0, bestD = Infinity;
    pts.forEach((p, i) => {
      const d = Math.abs(lx(p.rank) - x);
      if (d < bestD) { bestD = d; best = i; }
    });
    if (current >= 0) dots[current].classList.remove("on");
    current = best;
    dots[best].classList.add("on");
    cross.setAttribute("x1", lx(pts[best].rank));
    cross.setAttribute("x2", lx(pts[best].rank));
    cross.setAttribute("visibility", "visible");
    showTip(evt, fmt(pts[best].frequency) + " occurrences", `rank ${fmt(pts[best].rank)} · "${pts[best].word}"`);
  };
  svg.addEventListener("pointermove", pick);
  svg.addEventListener("pointerleave", () => {
    if (current >= 0) dots[current].classList.remove("on");
    current = -1;
    cross.setAttribute("visibility", "hidden");
    hideTip();
  });
  container.append(svg);
}

function renderExplore(stats) {
  const c = stats.corpus;
  const tiles = clear($("tiles"));
  tiles.append(
    tile(fmt(c.documents), "documents", `${fmt(c.paragraphs)} paragraphs`),
    tile(compact(c.words), "words", `${Math.round(c.average_paragraph_words)} per paragraph`),
    tile(fmt(c.terms), "index terms", `${fmt(c.surface_forms)} words before stemming`),
    tile(compact(c.postings), "postings", "term-paragraph pairs"),
    tile(fmt(c.vocabulary_trie_nodes), "trie nodes", `vocabulary; ${fmt(c.lexicon_trie_nodes)} in the lexicon`),
    tile((c.memory_bytes / 1048576).toFixed(1) + " MB", "in memory", `for ${(c.text_bytes / 1048576).toFixed(1)} MB of text`));

  barList($("top-terms"),
    stats.top_terms.slice(0, 18).map((t) => ({ name: t.word, value: t.cf, tip: `"${t.word}" · in ${fmt(t.df)} paragraphs · idf ${t.idf.toFixed(2)}` })),
    lookup);

  zipfChart($("zipf"), stats.zipf);
  $("zipf-caption").textContent = `log-log · fitted slope ${stats.zipf.slope.toFixed(2)} (R² ${stats.zipf.r2.toFixed(2)})`;
  const table = clear($("zipf-table"));
  table.append(h("tr", {}, h("th", { text: "Term" }), h("th", { text: "Rank" }), h("th", { text: "Occurrences" })));
  for (const p of stats.zipf.points) table.append(h("tr", {}, h("td", { text: p.word }), h("td", { text: fmt(p.rank) }), h("td", { text: fmt(p.frequency) })));

  const docs = clear($("documents"));
  for (const d of stats.documents) {
    docs.append(h("div", { class: "doc" },
      h("div", { class: "title", text: d.title }),
      h("div", { class: "meta", text: `${d.author ? d.author + " · " : ""}${fmt(d.words)} words · ${fmt(d.paragraphs)} paragraphs` }),
      h("div", { class: "chips" }, d.keywords.map((k) =>
        h("button", { class: "chip", text: k.word, title: `${fmt(k.count)} occurrences in this document`, onclick: () => lookup(k.word) })))));
  }
}

async function lookup(word) {
  showView("explore");
  $("term-input").value = word;
  const out = clear($("term-report"));
  try {
    const r = await api("/api/term?lines=30&w=" + encodeURIComponent(word));
    if (r.stopword) return out.append(h("p", { class: "muted", text: `"${r.word}" is a stopword: too common to be indexed.` }));
    if (!r.found) return out.append(h("p", { class: "muted", text: `"${r.word}" does not occur in the corpus.` }));

    out.append(h("div", { class: "facts" },
      h("span", {}, h("strong", { text: fmt(r.cf) }), " occurrences"),
      h("span", {}, "in ", h("strong", { text: fmt(r.df) }), " paragraphs"),
      h("span", {}, "idf ", h("strong", { text: r.idf.toFixed(2) })),
      h("span", {}, "stem ", h("strong", { text: r.stem }))));

    if (r.forms.length) {
      out.append(h("h3", { text: "Forms" }),
        h("div", { class: "chips" }, r.forms.map((f) => h("span", { class: "chip static" }, f.word, h("span", { class: "num", text: fmt(f.count) })))));
    }
    const rows = r.per_document.filter((d) => d.count > 0)
      .map((d) => ({ name: d.title, value: d.per_10k_words, label: d.per_10k_words.toFixed(1), tip: `${fmt(d.count)} occurrences in ${d.title}` }));
    if (rows.length) {
      const bars = h("div", { class: "bars" });
      out.append(h("h3", { text: "Occurrences per 10,000 words, by document" }), bars);
      barList(bars, rows, null);
    }
    if (r.related.length) {
      out.append(h("h3", { text: "Appears together with" }),
        h("div", { class: "chips" }, r.related.map((t) =>
          h("button", { class: "chip", text: t.word, title: `shares ${fmt(t.together)} paragraphs`, onclick: () => lookup(t.word) }))));
    }
    if (r.concordance.length) {
      const kwic = h("div", { class: "kwic" });
      for (const l of r.concordance) {
        kwic.append(h("div", { class: "line", title: l.title + " - click to read", onclick: () => openReader(l.paragraph) },
          h("span", { class: "l" }, h("span", { text: l.left })), h("span", { class: "m", text: l.match }), h("span", { class: "r", text: l.right })));
      }
      out.append(h("h3", { text: "Concordance" }), kwic);
    }
    $("term-form").scrollIntoView({ behavior: "smooth", block: "start" });
  } catch (e) {
    out.append(h("p", { class: "muted", text: e.message }));
  }
}
$("term-form").addEventListener("submit", (e) => {
  e.preventDefault();
  const w = $("term-input").value.trim();
  if (w) lookup(w);
});

// ---------------------------------------------------------------- init ----

async function init() {
  attachCompletions($("ask-input"), $("ask-completions"));
  attachCompletions($("search-input"), $("search-completions"));
  attachCompletions($("term-input"), $("term-completions"));

  const examples = $("ask-examples");
  for (const q of EXAMPLES) {
    examples.append(h("button", { class: "chip", text: q, onclick: () => { $("ask-input").value = q; ask(); } }));
  }

  try {
    const stats = await api("/api/stats");
    state.stats = stats;
    const c = stats.corpus;
    $("corpus-summary").textContent =
      `${fmt(c.documents)} documents · ${fmt(c.paragraphs)} paragraphs · ${fmt(c.words)} words · ${fmt(c.terms)} index terms`;
    $("footer-engine").textContent =
      `corpusq ${stats.version} · trie vocabulary + inverted index · IDF-weighted ranking · token estimate: ${stats.defaults.bytes_per_token} bytes per token`;

    const start = BUDGETS.indexOf(stats.defaults.budget);
    if (start >= 0) $("budget").value = start;
    $("budget-value").textContent = fmt(budgetValue());
    $("strategy").value = stats.defaults.strategy;
    $("ask-ranking").value = stats.defaults.ranking;
    $("search-ranking").value = stats.defaults.ranking;

    const provider = $("provider");
    const names = { auto: "Auto", anthropic: `Claude (${stats.llm.anthropic_model})`, ollama: `Ollama (${stats.llm.ollama_model})`,
                    extractive: "No LLM (quote sentences)" };
    const chain = stats.llm.chain;
    names.auto = `Auto: ${chain[0] === "extractive" ? "no LLM available" : chain[0]}`;
    for (const key of ["auto", "anthropic", "ollama", "extractive"]) provider.append(h("option", { value: key, text: names[key] }));
    provider.value = stats.llm.provider;

    const docSelect = $("search-document");
    docSelect.append(h("option", { value: "", text: "All documents" }));
    for (const d of stats.documents) docSelect.append(h("option", { value: d.id, text: d.title.length > 34 ? d.title.slice(0, 32) + "…" : d.title }));

    renderExplore(stats);
  } catch (e) {
    $("corpus-summary").textContent = "Could not load the corpus: " + e.message;
  }
}
init();
