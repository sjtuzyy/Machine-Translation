"use strict";

const byId = (id) => document.getElementById(id);
const source = byId("source");
const target = byId("target");
const auto = byId("auto");
const modelEngine = byId("model-engine");
const useBuiltinGlossary = byId("use-builtin-glossary");
const customGlossary = byId("custom-glossary");
const textAcademic = byId("text-academic");
const textSpelling = byId("text-spelling");
const translateButton = byId("translate");
const textStatus = byId("text-status");
const matchedTerms = byId("matched-terms");
const wordWarnings = byId("word-warnings");
const suggestionPanel = byId("spelling-suggestions");
const suggestionChoices = byId("suggestion-choices");
const copyButton = byId("copy");
const maxChars = 20000;
const chCount = (text) => Array.from(text).length;
const languageSelect = byId("ui-language");
const preferenceKey = "translationStudio.uiLanguage";
function initialLanguage() {
  const requested = new URL(location.href).searchParams.get("lang");
  if (requested === "en" || requested === "zh") return requested;
  try {
    return localStorage.getItem(preferenceKey) === "en" ? "en" : "zh";
  } catch {
    return "zh";
  }
}
let uiLanguage = initialLanguage();
const textForUI = (zh, en) => uiLanguage === "en" ? en : zh;
// Keep both versions on the displayed node so switching also updates existing
// feedback, including spelling details the user has already expanded.
function label(element, zh, en) {
  element.dataset.zh = zh;
  element.dataset.en = en;
  element.textContent = textForUI(zh, en);
}

function updateInterface() {
  document.documentElement.lang = textForUI("zh-CN", "en");
  languageSelect.value = uiLanguage;
  for (const node of document.querySelectorAll("[data-en]")) {
    node.dataset.zh ??= node.textContent;
    node.textContent = textForUI(node.dataset.zh, node.dataset.en);
  }
  for (const attr of ["title", "aria-label", "placeholder"]) {
    for (const node of document.querySelectorAll("[data-en-" + attr + "]")) {
      const original = "data-zh-" + attr;
      if (!node.hasAttribute(original)) node.setAttribute(original, node.getAttribute(attr) || "");
      node.setAttribute(attr, textForUI(node.getAttribute(original), node.getAttribute("data-en-" + attr)));
    }
  }
  updateLanguages();
  updateControls();
  updateDocument();
}

languageSelect.addEventListener("change", () => {
  uiLanguage = languageSelect.value;
  try { localStorage.setItem(preferenceKey, uiLanguage); } catch { /* Storage can be disabled. */ }
  const url = new URL(location.href);
  url.searchParams.set("lang", uiLanguage);
  history.replaceState(history.state, "", url);
  updateInterface();
});
let direction = "zh-en";
let pendingText = null;
let typingTimer;
let copyTimer;
let composing = false;

function status(element, zh = "", en = "", error = false) {
  label(element, zh, en);
  element.classList.toggle("error", error);
}

function updateControls() {
  const count = chCount(source.value);
  byId("source-count").textContent = count.toLocaleString(document.documentElement.lang) + textForUI(" / 20,000 字符", " / 20,000 characters");
  byId("source-count").classList.toggle("error", count > maxChars);
  const targetCount = chCount(target.value);
  byId("target-count").textContent = targetCount.toLocaleString(document.documentElement.lang) + textForUI(" 字符", targetCount === 1 ? " character" : " characters");
  translateButton.disabled = !source.value.trim() || count > maxChars || !!pendingText;
  translateButton.querySelector("span").textContent = pendingText ? textForUI("翻译中…", "Translating…") : textForUI("翻译", "Translate");
  byId("clear").disabled = count === 0;
  copyButton.disabled = !target.value;
}

function updateLanguages() {
  const [from, to] = direction.split("-");
  const languages = { zh: textForUI("中文", "Chinese"), en: textForUI("英语", "English") };
  byId("source-code").textContent = from.toUpperCase();
  byId("target-code").textContent = to.toUpperCase();
  byId("source-lang").textContent = languages[from];
  byId("target-lang").textContent = languages[to];
  source.lang = from;
  target.lang = to;
  textSpelling.closest("label").hidden = from !== "en";
  source.placeholder = textForUI("在这里输入" + languages[from] + "…", "Enter " + languages[from] + " text here…");
}

function resetCopy() {
  clearTimeout(copyTimer);
  label(byId("copy-label"), "复制译文", "Copy translation");
  byId("copy-icon").setAttribute("href", "#i-copy");
}

function clearWordFeedback() {
  matchedTerms.replaceChildren();
  wordWarnings.replaceChildren();
  suggestionPanel.hidden = true;
  suggestionChoices.replaceChildren();
}

function showMatchedTerms(panel, terms) {
  panel.replaceChildren();
  if (!Array.isArray(terms) || !terms.length) return;
  const heading = document.createElement("span");
  heading.className = "term-label";
  label(heading, "命中术语参考：", "Matched glossary terms");
  panel.append(heading);
  const shown = terms.slice(0, 12);
  for (const item of shown) {
    const chip = document.createElement("span");
    chip.className = "term-chip";
    chip.textContent = item.source + " → " + item.target;
    panel.append(chip);
  }
  if (terms.length > shown.length) {
    const more = document.createElement("span");
    label(more, "等共 " + terms.length + " 项", terms.length + " terms in total");
    panel.append(more);
  }
}

function showWordWarnings(panel, warnings, trainingVocabularyAvailable) {
  panel.replaceChildren();
  const warningsByKind = {
    possible_typo: ["可能是拼写错误。", "Check the spelling of "],
    unseen: ["未在本模型的英文训练语料中出现，可能是专名、术语或拼写错误。",
      "Unseen in the model’s English training data (possibly names, terms or misspellings): "],
  };
  for (const [kind, [zh, en]] of Object.entries(warningsByKind)) {
    const words = [...new Set(warnings.filter(item => item.kind === kind).map(item => item.word))];
    if (!words.length) continue;
    const first = words.slice(0, 4);
    const zhPreview = first.map(word => "「" + word + "」").join("、") + zh;
    const enPreview = en + first.map(word => "“" + word + "”").join(", ") + ".";
    if (words.length <= 4) {
      const line = document.createElement("p");
      label(line, zhPreview, enPreview);
      panel.append(line);
      continue;
    }
    const details = document.createElement("details");
    const summary = document.createElement("summary");
    const more = words.length - 4;
    label(summary, zhPreview + "（另有 " + more + " 个词）", enPreview + " (" + more + " more)");
    const rest = document.createElement("p");
    label(rest, words.slice(4).join("、"), words.slice(4).join(", "));
    details.append(summary, rest);
    panel.append(details);
  }
  if (trainingVocabularyAvailable === false) {
    const note = document.createElement("p");
    label(note, "当前权重缺少可核验的训练词表，仅检查常见错拼。",
      "The training vocabulary is unavailable for this model. Only common misspellings were checked.");
    panel.append(note);
  }
}

function showSuggestions(suggestions, original) {
  const suggestion = suggestions?.[0];
  if (!suggestion || !suggestion.candidates?.length || source.value !== original) return;
  const { word, start, end, candidates } = suggestion;
  const characters = Array.from(original);
  if (characters.slice(start, end).join("") !== word) return;
  const before = characters.slice(0, start).join("");
  label(byId("suggestion-prompt"), "译文使用了原拼写「" + word + "」。选择替换词重新翻译：",
    "The translation used the original spelling “" + word + "”. Choose a replacement to translate again.");
  for (const candidate of candidates) {
    const button = document.createElement("button");
    button.type = "button";
    button.lang = "en";
    button.textContent = candidate;
    button.addEventListener("click", () => {
      if (source.value !== original || direction !== "en-zh" || !textSpelling.checked) return;
      source.setRangeText(candidate, before.length, before.length + word.length, "end");
      source.focus();
      invalidateText();
      translateText();
    });
    suggestionChoices.append(button);
  }
  suggestionPanel.hidden = false;
}

function invalidateText() {
  clearTimeout(typingTimer);
  pendingText?.abort();
  pendingText = null;
  target.value = "";
  clearWordFeedback();
  resetCopy();
  status(textStatus);
  updateControls();
  if (chCount(source.value) > maxChars) {
    status(textStatus, "单次最多可翻译 20,000 个字符，请分段输入。", "Enter up to 20,000 characters at a time.", true);
  } else if (auto.checked && !composing && source.value.trim()) {
    typingTimer = setTimeout(translateText, 700);
  }
}

function bilingualError(zh, en) {
  const error = new Error(textForUI(zh, en));
  error.messages = [zh, en];
  return error;
}

async function serverError(response) {
  const payload = await response.json().catch(() => null);
  return bilingualError(
    payload?.error_zh || "请求失败（HTTP " + response.status + "）。请重试。",
    payload?.error_en || "Request failed (HTTP " + response.status + "). Please try again."
  );
}

function showError(element, error) {
  if (error.messages) status(element, ...error.messages, true);
  else if (error instanceof TypeError) status(element, "连接失败，请确认翻译服务正在运行。",
    "Could not connect. Check that the translation service is running.", true);
  else status(element, "服务返回的数据格式有误，请重试。", "Could not read the server response. Please try again.", true);
}

async function translateText() {
  clearTimeout(typingTimer);
  if (pendingText || composing || !source.value.trim() || chCount(source.value) > maxChars) return;
  const controller = new AbortController();
  pendingText = controller;
  const original = source.value;
  const correctSpelling = direction === "en-zh" && textSpelling.checked;
  clearWordFeedback();
  status(textStatus, "正在翻译…", "Translating…");
  updateControls();
  try {
    const response = await fetch("/api/translate", {
      method: "POST",
      headers: { "Content-Type": "application/json", "Accept-Language": document.documentElement.lang },
      body: JSON.stringify({
        text: original,
        direction,
        engine: modelEngine.value,
        correct_spelling: correctSpelling,
        academic_mode: textAcademic.checked,
        use_builtin_glossary: useBuiltinGlossary.checked,
        custom_glossary: customGlossary.value,
      }),
      signal: controller.signal,
    });
    if (!response.ok) throw await serverError(response);
    const result = await response.json();
    if (controller !== pendingText) return;
    if (typeof result.translation !== "string") throw bilingualError("服务返回的译文格式有误，请重试。",
      "The server returned an invalid translation. Please try again.");
    target.value = result.translation;
    const changes = Object.entries(result.corrections || {});
    let zhMessage = result.translation ? "翻译完成。" : "模型未生成译文，请尝试调整原文。";
    let enMessage = result.translation ? "Translation complete." : "The model returned no translation. Try rephrasing the source.";
    if (changes.length) {
      const examples = changes.slice(0, 3).map(([original, corrected]) => original + " → " + corrected);
      zhMessage += " 已纠正 " + changes.length + " 种拼写（" + examples.join("、") + (changes.length > 3 ? "等）。" : "）。");
      enMessage += " Spelling corrections (" + changes.length + "): " + examples.join(", ") + (changes.length > 3 ? ", …" : "") + ".";
    }
    status(textStatus, zhMessage, enMessage);
    showMatchedTerms(matchedTerms, result.matched_terms || []);
    if (direction === "en-zh") {
      showWordWarnings(wordWarnings, result.word_warnings || [], result.training_vocabulary_available);
    }
    if (correctSpelling) showSuggestions(result.spelling_suggestions, original);
  } catch (error) {
    if (controller !== pendingText || error.name === "AbortError") return;
    target.value = "";
    clearWordFeedback();
    showError(textStatus, error);
  } finally {
    if (pendingText === controller) {
      pendingText = null;
      updateControls();
    }
  }
}

source.addEventListener("compositionstart", () => {
  composing = true;
  invalidateText();
});
source.addEventListener("compositionend", () => { composing = false; invalidateText(); });
source.addEventListener("input", invalidateText);
textSpelling.addEventListener("change", invalidateText);
textAcademic.addEventListener("change", invalidateText);
modelEngine.addEventListener("change", invalidateText);
useBuiltinGlossary.addEventListener("change", invalidateText);
customGlossary.addEventListener("input", invalidateText);
source.addEventListener("keydown", (event) => {
  if ((event.ctrlKey || event.metaKey) && event.key === "Enter" && !event.isComposing) {
    event.preventDefault();
    translateText();
  }
});
auto.addEventListener("change", () => {
  clearTimeout(typingTimer);
  if (auto.checked && !target.value) translateText();
});
translateButton.addEventListener("click", translateText);
byId("clear").addEventListener("click", () => {
  source.value = "";
  invalidateText();
  source.focus();
});
byId("swap").addEventListener("click", () => {
  if (target.value) source.value = target.value;
  direction = direction === "zh-en" ? "en-zh" : "zh-en";
  updateLanguages();
  invalidateText();
});
copyButton.addEventListener("click", async () => {
  const text = target.value;
  if (!text) return;
  try {
    if (navigator.clipboard?.writeText) await navigator.clipboard.writeText(text);
    else {
      target.select();
      if (!document.execCommand("copy")) throw new Error("Copy unavailable");
      copyButton.focus();
    }
    if (text !== target.value) return;
    resetCopy();
    label(byId("copy-label"), "已复制", "Copied");
    byId("copy-icon").setAttribute("href", "#i-check");
    copyTimer = setTimeout(resetCopy, 1800);
  } catch {
    if (text !== target.value) return;
    target.focus();
    target.select();
    status(textStatus, "译文已选中，请按 Ctrl+C 或 ⌘C 复制。",
      "Translation selected. Press Ctrl+C or ⌘C to copy.");
  }
});

const picker = byId("file");
const dropzone = byId("dropzone");
const docStatus = byId("doc-status");
const docMatchedTerms = byId("doc-matched-terms");
const docWarnings = byId("doc-word-warnings");
const docDirection = byId("doc-direction");
const docOutputMode = byId("doc-output-mode");
const docAcademic = byId("doc-academic");
const docSpelling = byId("doc-spelling");
const exportButton = byId("export");
let selectedFile = null;
let exporting = false;
let dragDepth = 0;

function updateDocument() {
  byId("file-name").textContent = selectedFile ? selectedFile.name : textForUI("点击选择或拖入文档", "Choose a document or drop it here");
  byId("file-hint").textContent = selectedFile
    ? (selectedFile.size / 1024 / 1024).toFixed(2) + textForUI(" MiB · 点击更换文档", " MiB · Click to replace")
    : textForUI("PDF、DOCX、DOC · 最大 20 MiB", "PDF, DOCX, DOC · Up to 20 MiB");
  docSpelling.closest("label").hidden = docDirection.value !== "en-zh";
  const isPdf = !selectedFile || /\.pdf$/i.test(selectedFile.name);
  docOutputMode.hidden = !isPdf;
  dropzone.disabled = docDirection.disabled = docOutputMode.disabled = docAcademic.disabled = docSpelling.disabled = picker.disabled = exporting;
  exportButton.disabled = exporting || !selectedFile;
  exportButton.querySelector("span").textContent = exporting ? textForUI("正在处理…", "Processing…") : textForUI("翻译并下载", "Translate & download");
  byId("doc-progress").hidden = !exporting;
}

function documentHint() {
  if (selectedFile && /\.doc$/i.test(selectedFile.name)) {
    status(docStatus, "DOC 译文将保存为 DOCX 格式。", "Your translated DOC file will be saved as DOCX.");
  } else status(docStatus);
}

function selectFiles(files) {
  if (exporting || !files.length) return;
  docMatchedTerms.replaceChildren();
  docWarnings.replaceChildren();
  const file = files[0];
  let error;
  if (files.length !== 1) error = ["请每次选择一份文档。", "Choose one document at a time."];
  else if (!/\.(pdf|docx?)$/i.test(file.name)) error = ["请选择 PDF、DOCX 或 DOC 文档。", "Choose a PDF, DOCX or DOC file."];
  else if (file.size > 20 * 1024 * 1024) error = ["文档超过 20 MiB，请选择较小的文件。", "This document exceeds 20 MiB. Choose a smaller file."];
  else if (!file.size) error = ["这个文件是空的，请重新选择。", "This file is empty. Choose another file."];
  selectedFile = error ? null : file;
  if (error) status(docStatus, ...error, true);
  else documentHint();
  updateDocument();
}

dropzone.addEventListener("click", () => picker.click());
picker.addEventListener("change", () => { selectFiles(picker.files); picker.value = ""; });
function updateDocumentOptions() {
  docWarnings.replaceChildren();
  if (selectedFile) documentHint();
  updateDocument();
}
docDirection.addEventListener("change", updateDocumentOptions);
docSpelling.addEventListener("change", updateDocumentOptions);
dropzone.addEventListener("dragenter", (event) => {
  event.preventDefault();
  dragDepth++;
  if (!exporting) dropzone.classList.add("dragging");
});
dropzone.addEventListener("dragover", (event) => event.preventDefault());
dropzone.addEventListener("dragleave", (event) => {
  event.preventDefault();
  if (--dragDepth <= 0) dropzone.classList.remove("dragging");
});
dropzone.addEventListener("drop", (event) => {
  event.preventDefault();
  dragDepth = 0;
  dropzone.classList.remove("dragging");
  selectFiles(event.dataTransfer.files);
});

function downloadName(disposition, fallback) {
  const encoded = /filename\*\s*=\s*UTF-8'[^']*'([^;]+)/i.exec(disposition);
  let name = fallback;
  if (encoded) {
    try { name = decodeURIComponent(encoded[1].trim().replace(/^"|"$/g, "")); } catch { /* Keep fallback. */ }
  } else {
    const plain = /filename\s*=\s*(?:"([^"]+)"|([^;]+))/i.exec(disposition);
    if (plain) name = (plain[1] || plain[2]).trim();
  }
  return name.split(/[\\/]/).pop() || fallback;
}

exportButton.addEventListener("click", async () => {
  if (!selectedFile || exporting) return;
  const body = new FormData();
  body.append("file", selectedFile);
  body.append("direction", docDirection.value);
  body.append("engine", modelEngine.value);
  body.append("correct_spelling", String(docDirection.value === "en-zh" && docSpelling.checked));
  body.append("academic_mode", String(docAcademic.checked));
  body.append("output_mode", docOutputMode.value);
  body.append("use_builtin_glossary", String(useBuiltinGlossary.checked));
  body.append("custom_glossary", customGlossary.value);
  exporting = true;
  docMatchedTerms.replaceChildren();
  docWarnings.replaceChildren();
  updateDocument();
  status(docStatus, "正在翻译文档，较长的文件可能需要一些时间…", "Translating your document. Longer files may take a while…");
  try {
    const headers = { "Accept-Language": document.documentElement.lang, Accept: "multipart/form-data" };
    const response = await fetch("/api/document", { method: "POST", body, headers });
    if (!response.ok) throw await serverError(response);
    let file, name, metadata;
    if (response.headers.get("Content-Type")?.startsWith("multipart/form-data")) {
      const parts = await response.formData();
      file = parts.get("document");
      metadata = JSON.parse(parts.get("metadata"));
      if (!(file instanceof Blob) || typeof metadata?.download_name !== "string") {
        throw bilingualError("服务返回的文档格式有误，请重试。", "The server returned an invalid document. Please try again.");
      }
      name = metadata.download_name;
    } else {
      file = await response.blob();
      const fallback = selectedFile.name.replace(/(\.[^.]+)$/, "_" + docDirection.value.split("-")[1] + "$1").replace(/\.doc$/i, ".docx");
      name = downloadName(response.headers.get("Content-Disposition") || "", fallback);
    }
    const url = URL.createObjectURL(file);
    const link = document.createElement("a");
    link.href = url;
    link.download = name;
    document.body.append(link);
    link.click();
    link.remove();
    setTimeout(() => URL.revokeObjectURL(url), 60000);
    const corrected = Number(response.headers.get("X-Spelling-Corrections"));
    status(docStatus, "已开始下载「" + name + "」。" + (corrected > 0 ? " 已纠正 " + corrected + " 种拼写。" : ""),
      "Download started for “" + name + "”." + (corrected > 0 ? " Spelling corrections: " + corrected + "." : ""));
    if (metadata) {
      showMatchedTerms(docMatchedTerms, metadata.matched_terms || []);
      if (docDirection.value === "en-zh") {
        showWordWarnings(docWarnings, metadata.word_warnings || [], metadata.training_vocabulary_available);
      }
    }
  } catch (error) {
    showError(docStatus, error);
  } finally {
    exporting = false;
    updateDocument();
  }
});

resetCopy();
updateInterface();
