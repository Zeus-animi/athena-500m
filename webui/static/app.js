"use strict";

const $ = (id) => document.getElementById(id);
const prompt = $("prompt");
const thread = $("thread");
const messages = $("messages");
const selector = $("model");
const defaultStatus = "Enter para enviar · Shift+Enter para quebrar linha";
const mobile = matchMedia("(max-width: 690px)");
const encoder = new TextEncoder();
const modelLabels = {q80: "Q80 · rápido", int8: "Q80 · rápido", fp32: "FP32 · precisão"};
let models = [];
let optionSpecs = {};
let active = null;
let comparing = false;
const drafts = {chat: "", compare: ""};

const pairSelectors = [$("compare-a"), $("compare-b")];

function pairReady() {
  const [a, b] = pairSelectors;
  return !!a.value && !!b.value && a.value !== b.value;
}

function updatePair() {
  $("comp-question").textContent = "";
  for (const slot of ["a", "b"]) {
    $("state-" + slot).textContent = "Aguardando prompt";
    $("answer-" + slot).textContent = "";
  }
  status(pairReady() ? defaultStatus : "Escolha dois modelos diferentes.");
  updateControls();
}

function switchView(compare) {
  if (active || comparing === compare) return;
  drafts[comparing ? "compare" : "chat"] = prompt.value;
  comparing = compare;
  prompt.value = drafts[compare ? "compare" : "chat"];
  $("thread").hidden = compare;
  $("comparison").hidden = !compare;
  $("model-picker").hidden = compare;
  $("chat-view").setAttribute("aria-pressed", String(!compare));
  $("compare-view").setAttribute("aria-pressed", String(compare));
  $("memory").closest("label").hidden = compare;
  $("send").textContent = compare ? "Comparar" : "Enviar";
  status(compare && !pairReady() ? "Escolha dois modelos diferentes." : defaultStatus);
  resizePrompt();
  updateControls();
}

function load(key, fallback) {
  try { return JSON.parse(localStorage.getItem(key)) ?? fallback; }
  catch { return fallback; }
}

function store(key, value) {
  try { localStorage.setItem(key, JSON.stringify(value)); }
  catch { status("O navegador não conseguiu salvar as alterações localmente.", true); }
}

let chats = load("athena_chats", []);
if (!Array.isArray(chats)) chats = [];
chats = chats.filter((chat) => chat && Array.isArray(chat.msgs) && typeof chat.title === "string");
let current = chats.find((chat) => chat.id === load("athena_current", null)) ?? chats[0] ?? null;

function status(text = defaultStatus, error = false) {
  $("status").textContent = text;
  $("status").classList.toggle("error", error);
}

function setSide(open) {
  $("side").classList.toggle("open", open);
  $("overlay").classList.toggle("open", open);
  $("menu").setAttribute("aria-expanded", String(open));
}

function updateControls() {
  selector.disabled = !!active || !models.length;
  for (const field of pairSelectors) field.disabled = !!active || models.length < 2;
  $("chat-view").disabled = !!active;
  $("compare-view").disabled = !!active;
  $("stop").hidden = !active;
  $("stop").disabled = !!active?.abort.signal.aborted;
  $("send").disabled = !!active || selector.disabled || !selector.value || (comparing && !pairReady());
  $("clearchats").disabled = (comparing && !!active) || !chats.some((chat) => chat !== active?.chat);
}

function selectChat(chat) {
  if (comparing && active) return;
  switchView(false);
  current = chat;
  store("athena_current", chat?.id ?? null);
  if (mobile.matches) setSide(false);
  render();
}

function removeChat(chat) {
  if (chat === active?.chat) return;
  chats = chats.filter((entry) => entry !== chat);
  store("athena_chats", chats);
  selectChat(chat === current ? null : current);
}

function renderChats() {
  $("chats").replaceChildren();
  for (const chat of chats) {
    const row = document.createElement("div");
    row.className = "chat-item";
    const title = document.createElement("button");
    title.className = "title";
    title.textContent = chat.title;
    title.setAttribute("aria-current", String(chat === current));
    title.onclick = () => selectChat(chat);
    const remove = document.createElement("button");
    remove.className = "remove";
    remove.textContent = "×";
    remove.setAttribute("aria-label", `Excluir conversa ${chat.title}`);
    remove.disabled = chat === active?.chat;
    remove.onclick = () => removeChat(chat);
    row.append(title, remove);
    $("chats").append(row);
  }
}

function statsText(stats) {
  const items = [];
  if (stats.model) items.push(modelLabels[stats.model] ?? stats.model);
  if (Number.isFinite(stats.tok_s)) items.push(`${stats.tok_s.toFixed(1)} tok/s`);
  if (Number.isFinite(stats.secs)) items.push(`${stats.secs.toFixed(1)} s`);
  if (stats.omitted_pairs > 0) {
    items.push(`histórico: ${stats.included_pairs}/${stats.included_pairs + stats.omitted_pairs} pares`);
  }
  if (stats.seed) items.push(`seed ${stats.seed}`);
  return items.join(" · ");
}

function messageNode(message, pending = false) {
  const row = document.createElement("article");
  const user = message.role === "user";
  row.className = user ? "user" : "bot";
  row.classList.toggle("pending", pending);
  const role = document.createElement("div");
  role.className = "role";
  role.textContent = user ? "Você" : "Athena";
  const content = document.createElement("div");
  content.className = "content";
  content.textContent = message.content;
  row.append(role, content);
  if (!user && !pending && statsText(message)) {
    const stats = document.createElement("small");
    stats.textContent = statsText(message);
    row.append(stats);
  }
  return row;
}

function render() {
  const runningHere = active && current === active.chat;
  const saved = current?.msgs ?? [];
  renderChats();
  messages.replaceChildren(...saved.map((message) => messageNode(message)));
  if (runningHere) {
    messages.append(messageNode({role: "user", content: active.text}),
                    messageNode({role: "bot", content: active.answer}, true));
  }
  messages.hidden = !(saved.length || runningHere);
  $("welcome").hidden = !messages.hidden;
  thread.scrollTop = thread.scrollHeight;
  updateControls();
}

function updatePreview(job) {
  if (current !== job.chat) return;
  const atBottom = thread.scrollHeight - thread.scrollTop - thread.clientHeight < 90;
  const box = messages.querySelector(".pending .content");
  if (box) box.textContent = job.answer;
  if (atBottom) thread.scrollTop = thread.scrollHeight;
}

function updateModel() {
  const model = models.find((entry) => entry.id === selector.value);
  if (!model) return;
  store("athena_model_v3", model.id);
  $("model-info").textContent = `${model.context} tokens de contexto`;
  $("nt").max = model.context;
  $("max_tokens").max = model.context;
  for (const key of ["nt", "max_tokens"]) {
    if (+$(key).value > model.context) $(key).value = model.context;
  }
}

function options() {
  const values = {};
  for (const key of Object.keys(optionSpecs)) {
    const input = $(key);
    const value = input.type === "checkbox" ? Number(input.checked) : Number(input.value || optionSpecs[key].default);
    if (!Number.isFinite(value) || value < +input.min || (input.max && value > +input.max) ||
        (!input.step && !Number.isInteger(value)) || (key === "nt" && value > 0 && value < 4)) {
      throw new Error(`Confira o campo ${input.closest("label").firstChild.textContent.trim()} nas configurações.`);
    }
    values[key] = value;
  }
  return values;
}

function recentHistory(chat) {
  const pairs = [];
  let previous = null;
  for (const message of chat.msgs.slice(-64)) {
    if (message.role === "user") previous = message;
    else if (previous) {
      if (typeof previous.content === "string" && typeof message.content === "string" &&
          !message.content.startsWith("[erro]")) {
        pairs.push({role: "user", content: previous.content}, {role: "assistant", content: message.content});
      }
      previous = null;
    }
  }
  while (pairs.length && encoder.encode(JSON.stringify(pairs)).length > 90000) pairs.splice(0, 2);
  return pairs;
}

async function readEvents(response, consume) {
  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  try {
    while (true) {
      const {value, done} = await reader.read();
      buffer += done ? decoder.decode() : decoder.decode(value, {stream: true});
      let end;
      while ((end = buffer.indexOf("\n\n")) !== -1) {
        const event = buffer.slice(0, end);
        buffer = buffer.slice(end + 2);
        if (event.startsWith("data: ")) consume(JSON.parse(event.slice(6)));
      }
      if (done) break;
    }
  } finally {
    await reader.cancel().catch(() => {});
    reader.releaseLock();
  }
}

async function compareModels(text, settings) {
  if (!pairReady()) return;
  const abort = new AbortController();
  const selected = pairSelectors.map((field) => models.find((model) => model.id === field.value));
  const panels = new Map([[selected[0].kind, "a"], [selected[1].kind, "b"]]);
  const waiting = new Set(panels.values());
  active = {abort};
  updateControls();
  $("comp-question").textContent = text;
  for (const kind of waiting) {
    $("state-" + kind).textContent = "Na fila";
    $("answer-" + kind).textContent = "";
  }
  let failures = 0;
  let complete = false;
  try {
    const response = await fetch("/api/compare", {
      method: "POST", signal: abort.signal, headers: {"Content-Type": "application/json"},
      body: JSON.stringify({...settings, prompt: text, models: selected.map((model) => model.id)})
    });
    if (!response.ok) {
      const error = await response.json().catch(() => ({}));
      throw new Error(error.error ?? `HTTP ${response.status}`);
    }
    await readEvents(response, (event) => {
      if (event.type === "started") {
        status(`Comparação em andamento · seed ${event.seed}`);
        return;
      }
      if (event.type === "comparison_done") { complete = true; return; }
      const slot = panels.get(event.kind);
      if (!waiting.has(slot)) return;
      const label = $("state-" + slot);
      const answer = $("answer-" + slot);
      switch (event.type) {
        case "model_start": label.textContent = "Gerando na CPU…"; break;
        case "reset": answer.textContent = ""; break;
        case "tok": answer.textContent += event.t; break;
        case "error":
          failures++;
          label.textContent = event.msg;
          answer.textContent = "";
          waiting.delete(slot);
          break;
        case "done":
          label.textContent = [statsText(event), event.output_tokens == null ? "" : `${event.output_tokens} tokens`].filter(Boolean).join(" · ");
          waiting.delete(slot);
          break;
      }
    });
    if (!complete || waiting.size) throw new Error("Conexão interrompida durante a comparação.");
    status(failures ? "Comparação encerrada com falha indicada no painel." : "Comparação concluída.", !!failures);
  } catch (error) {
    const reason = abort.signal.aborted ? "Comparação interrompida." : error.message;
    for (const kind of waiting) $("state-" + kind).textContent = reason;
    status(reason, !abort.signal.aborted);
  } finally {
    active = null;
    updateControls();
  }
}

async function send(event) {
  event.preventDefault();
  const text = prompt.value.trim();
  if (!text || active || selector.disabled || !selector.value) return;
  if (encoder.encode(text).length > 16384) {
    status("A mensagem excede 16 KiB.", true);
    return;
  }

  let settings;
  try { settings = options(); }
  catch (error) { status(error.message, true); return; }
  if (comparing) { await compareModels(text, settings); return; }
  const chat = current ?? {id: Date.now(), title: text.slice(0, 60), msgs: []};
  if (!current) {
    chats.unshift(chat);
    current = chat;
  }
  const model = models.find((entry) => entry.id === selector.value);
  const job = {chat, text, answer: "", abort: new AbortController()};
  active = job;
  prompt.value = "";
  resizePrompt();
  render();
  status("Preparando o contexto na CPU…");

  try {
    const response = await fetch("/api/chat", {
      method: "POST", signal: job.abort.signal, headers: {"Content-Type": "application/json"},
      body: JSON.stringify({...settings, model: model.id, prompt: text, chat_id: chat.id,
                           chat_title: chat.title, history: settings.memory ? recentHistory(chat) : []})
    });
    if (!response.ok) {
      const error = await response.json().catch(() => ({}));
      throw new Error(error.error ?? `Falha do servidor (HTTP ${response.status}).`);
    }
    let done = null;
    await readEvents(response, (event) => {
      if (event.type === "error") throw new Error(event.msg);
      if (event.type === "done") done = event;
      if (event.type === "tok" || event.type === "reset") {
        job.answer = event.type === "reset" ? "" : job.answer + event.t;
        status(event.type === "reset" ? "Refazendo a resposta…" : "Gerando resposta na CPU…");
        updatePreview(job);
      }
    });
    if (!done) throw new Error("A conexão terminou antes da resposta. Envie a mensagem novamente.");
    const answer = job.answer.trim();
    if (!answer) throw new Error("A Athena não gerou texto. Aumente o limite ou reformule a mensagem.");
    const stats = {model: model.label, tok_s: done.tok_s, secs: done.secs, seed: done.seed,
                   included_pairs: done.included_pairs, omitted_pairs: done.omitted_pairs};
    chat.msgs.push({role: "user", content: text}, {role: "bot", content: answer, ...stats});
    store("athena_chats", chats.filter((entry) => entry.msgs.length));
    store("athena_current", current?.id ?? null);
    status(statsText(stats));
  } catch (error) {
    if (current === chat && !prompt.value) prompt.value = text;
    status(job.abort.signal.aborted ? "Geração interrompida." : error.message, !job.abort.signal.aborted);
  } finally {
    active = null;
    resizePrompt();
    render();
  }
}

function resizePrompt() {
  prompt.style.height = "auto";
  prompt.style.height = `${Math.min(prompt.scrollHeight, 160)}px`;
}

async function init() {
  render();
  try {
    const response = await fetch("/api/models");
    if (!response.ok) throw new Error(`HTTP ${response.status}`);
    const data = await response.json();
    models = data.models;
    optionSpecs = data.options;
    $("admin").hidden = !data.admin;
    const saved = load("athena_settings", {});
    for (const [key, spec] of Object.entries(optionSpecs)) {
      const field = $(key);
      const value = typeof saved?.[key] === "number" && saved[key] >= spec.min && saved[key] <= spec.max
        ? saved[key] : spec.default;
      if (field.type === "checkbox") field.checked = !!value;
      else field.value = value;
      if (field.type === "number") {
        field.min = spec.min;
        field.max = spec.max;
      }
    }
    for (const field of [selector, ...pairSelectors]) {
      field.replaceChildren(...models.map((model) => new Option(model.label, model.id)));
    }
    if (!models.length) {
      selector.add(new Option("Nenhum modelo", ""));
      selector.value = "";
      status("Nenhum modelo disponível. Confira as pastas modelos-v2, modelos-v3 e modelos-v4.", true);
      return;
    }
    const savedModel = load("athena_model_v3", "");
    const preferred = data.initial_model || savedModel;
    if (models.some((model) => model.id === preferred)) selector.value = preferred;
    pairSelectors[0].value = selector.value;
    const second = models.find((model) => model.id !== selector.value &&
      model.id.split("/")[0] === selector.value.split("/")[0]) ?? models.find((model) => model.id !== selector.value);
    if (second) pairSelectors[1].value = second.id;
    selector.disabled = false;
    updateModel();
    updateControls();
  } catch (error) {
    selector.options[0] = new Option("Indisponível", "");
    status(`Falha ao carregar a Athena. ${error.message}`, true);
  }
}

$("chat-view").onclick = () => switchView(false);
$("compare-view").onclick = () => switchView(true);
selector.onchange = updateModel;
for (const field of pairSelectors) field.onchange = updatePair;
$("composer").onsubmit = send;
$("stop").onclick = () => {
  active?.abort.abort();
  updateControls();
};
$("newchat").onclick = () => {
  if (active && comparing) return;
  selectChat(null);
  prompt.value = "";
  resizePrompt();
  prompt.focus();
};
$("clearchats").onclick = () => {
  if (!confirm("Excluir as conversas salvas neste navegador?")) return;
  chats = active ? [active.chat] : [];
  store("athena_chats", chats.filter((chat) => chat.msgs.length));
  selectChat(active?.chat ?? null);
};
$("menu").onclick = () => setSide(!$("side").classList.contains("open"));
$("overlay").onclick = () => setSide(false);
$("settings").onclick = () => $("settings-dialog").showModal();
$("close-settings").onclick = () => {
  try {
    store("athena_settings", options());
    $("settings-dialog").close();
  } catch (error) {
    const bad = $("settings-dialog").querySelector(":invalid");
    if (bad) bad.reportValidity();
    else {
      $("nt").setCustomValidity(error.message);
      $("nt").reportValidity();
      $("nt").setCustomValidity("");
    }
  }
};
prompt.addEventListener("keydown", (event) => {
  if (event.key === "Enter" && !event.shiftKey && !event.isComposing) {
    event.preventDefault();
    $("composer").requestSubmit();
  }
});
prompt.addEventListener("input", resizePrompt);
$("welcome").addEventListener("click", (event) => {
  const suggestion = event.target.closest("button[data-prompt]");
  if (!suggestion) return;
  prompt.value = suggestion.dataset.prompt;
  resizePrompt();
  prompt.focus();
});
init();
