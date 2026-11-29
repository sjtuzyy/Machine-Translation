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
const languages = { zh: "中文", en: "英语" };
let direction = "zh-en";
let pendingText = null;
let typingTimer;
let copyTimer;
let composing = false;

function status(element, message = "", error = false) {
  element.textContent = message;
  element.classList.toggle("error", error);
}

function updateControls() {
  const count = chCount(source.value);
  byId("source-count").textContent = count.toLocaleString() + " / 20,000 字符";
  byId("source-count").classList.toggle("error", count > maxChars);
  byId("target-count").textContent = chCount(target.value).toLocaleString() + " 字符";
  translateButton.disabled = !source.value.trim() || count > maxChars || !!pendingText;
  translateButton.querySelector("span").textContent = pendingText ? "翻译中…" : "翻译";
  byId("clear").disabled = count === 0;
  copyButton.disabled = !target.value;
}

function updateLanguages() {
  const [from, to] = direction.split("-");
  byId("source-code").textContent = from.toUpperCase();
  byId("target-code").textContent = to.toUpperCase();
  byId("source-lang").textContent = languages[from];
  byId("target-lang").textContent = languages[to];
  source.lang = from;
  target.lang = to;
  textSpelling.closest("label").hidden = from !== "en";
  source.placeholder = "在这里输入" + languages[from] + "…";
}

function resetCopy() {
  clearTimeout(copyTimer);
  byId("copy-label").textContent = "复制译文";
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
  const label = document.createElement("span");
  label.className = "term-label";
  label.textContent = "命中术语参考：";
  panel.append(label);
  const shown = terms.slice(0, 12);
  for (const item of shown) {
    const chip = document.createElement("span");
    chip.className = "term-chip";
    chip.textContent = item.source + " → " + item.target;
    panel.append(chip);
  }
  if (terms.length > shown.length) {
    const more = document.createElement("span");
    more.textContent = "等共 " + terms.length + " 项";
    panel.append(more);
  }
}

function showWordWarnings(panel, warnings, trainingVocabularyAvailable) {
  panel.replaceChildren();
  const labels = {
    possible_typo: "可能是拼写错误。",
    unseen: "未在本模型的英文训练语料中出现，可能是专名、术语或拼写错误。",
  };
  for (const [kind, label] of Object.entries(labels)) {
    const words = [...new Set(warnings.filter(item => item.kind === kind).map(item => item.word))];
    if (!words.length) continue;
    const preview = words.slice(0, 4).map(word => "「" + word + "」").join("、") + label;
    if (words.length <= 4) {
      const line = document.createElement("p");
      line.textContent = preview;
      panel.append(line);
      continue;
    }
    const details = document.createElement("details");
    const summary = document.createElement("summary");
    summary.textContent = preview + "（另有 " + (words.length - 4) + " 个词）";
    const rest = document.createElement("p");
    rest.textContent = words.slice(4).join("、");
    details.append(summary, rest);
    panel.append(details);
  }
  if (trainingVocabularyAvailable === false) {
    const note = document.createElement("p");
    note.textContent = "当前权重缺少可核验的训练词表，仅检查常见错拼。";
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
  byId("suggestion-prompt").textContent = "译文使用了原拼写「" + word + "」。选择替换词重新翻译：";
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
    status(textStatus, "单次最多可翻译 20,000 个字符，请分段输入。", true);
  } else if (auto.checked && !composing && source.value.trim()) {
    typingTimer = setTimeout(translateText, 700);
  }
}

async function serverError(response) {
  const payload = await response.json().catch(() => null);
  return new Error(payload?.error || "请求失败（HTTP " + response.status + "）。请重试。");
}

async function translateText() {
  clearTimeout(typingTimer);
  if (pendingText || composing || !source.value.trim() || chCount(source.value) > maxChars) return;
  const controller = new AbortController();
  pendingText = controller;
  const original = source.value;
  const correctSpelling = direction === "en-zh" && textSpelling.checked;
  clearWordFeedback();
  status(textStatus, "正在翻译…");
  updateControls();
  try {
    const response = await fetch("/api/translate", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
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
    if (typeof result.translation !== "string") throw new Error("服务返回的译文格式有误，请重试。");
    target.value = result.translation;
    const changes = Object.entries(result.corrections || {});
    let message = result.translation ? "翻译完成。" : "模型未生成译文，请尝试调整原文。";
    if (changes.length) {
      const examples = changes.slice(0, 3).map(([original, corrected]) => original + " → " + corrected);
      message += " 已纠正 " + changes.length + " 种拼写（" + examples.join("、") + (changes.length > 3 ? "等）。" : "）。");
    }
    status(textStatus, message);
    showMatchedTerms(matchedTerms, result.matched_terms || []);
    if (direction === "en-zh") {
      showWordWarnings(wordWarnings, result.word_warnings || [], result.training_vocabulary_available);
    }
    if (correctSpelling) showSuggestions(result.spelling_suggestions, original);
  } catch (error) {
    if (controller !== pendingText || error.name === "AbortError") return;
    target.value = "";
    clearWordFeedback();
    status(textStatus, error instanceof TypeError ? "连接失败，请确认翻译服务正在运行。" : error.message, true);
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
    byId("copy-label").textContent = "已复制";
    byId("copy-icon").setAttribute("href", "#i-check");
    copyTimer = setTimeout(resetCopy, 1800);
  } catch {
    if (text !== target.value) return;
    target.focus();
    target.select();
    status(textStatus, "译文已选中，请按 Ctrl+C 或 ⌘C 复制。");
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
const fileHint = byId("file-hint").textContent;
let selectedFile = null;
let exporting = false;
let dragDepth = 0;

function updateDocument() {
  byId("file-name").textContent = selectedFile ? selectedFile.name : "点击选择或拖入文档";
  byId("file-hint").textContent = selectedFile
    ? (selectedFile.size / 1024 / 1024).toFixed(2) + " MB · 点击更换文档" : fileHint;
  docSpelling.closest("label").hidden = docDirection.value !== "en-zh";
  const isPdf = !selectedFile || /\.pdf$/i.test(selectedFile.name);
  docOutputMode.hidden = !isPdf;
  dropzone.disabled = docDirection.disabled = docOutputMode.disabled = docAcademic.disabled = docSpelling.disabled = picker.disabled = exporting;
  exportButton.disabled = exporting || !selectedFile;
  exportButton.querySelector("span").textContent = exporting ? "正在处理…" : "翻译并下载";
  byId("doc-progress").hidden = !exporting;
}

function selectFiles(files) {
  if (exporting || !files.length) return;
  docMatchedTerms.replaceChildren();
  docWarnings.replaceChildren();
  const file = files[0];
  let error = "";
  if (files.length !== 1) error = "请每次选择一份文档。";
  else if (!/\.(pdf|docx?)$/i.test(file.name)) error = "请选择 PDF、DOCX 或 DOC 文档。";
  else if (file.size > 20 * 1024 * 1024) error = "文档超过 20 MB，请选择较小的文件。";
  else if (!file.size) error = "这个文件是空的，请重新选择。";
  selectedFile = error ? null : file;
  status(docStatus, error || (/\.doc$/i.test(file.name) ? "DOC 译文将保存为 DOCX 格式。" : ""), !!error);
  updateDocument();
}

dropzone.addEventListener("click", () => picker.click());
picker.addEventListener("change", () => { selectFiles(picker.files); picker.value = ""; });
function updateDocumentOptions() {
  docWarnings.replaceChildren();
  if (selectedFile) status(docStatus, /\.doc$/i.test(selectedFile.name) ? "DOC 译文将保存为 DOCX 格式。" : "");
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
  status(docStatus, "正在翻译文档，较长的文件可能需要一些时间…");
  try {
    const headers = { Accept: "multipart/form-data" };
    const response = await fetch("/api/document", { method: "POST", body, headers });
    if (!response.ok) throw await serverError(response);
    let file, name, metadata;
    if (response.headers.get("Content-Type")?.startsWith("multipart/form-data")) {
      const parts = await response.formData();
      file = parts.get("document");
      metadata = JSON.parse(parts.get("metadata"));
      if (!(file instanceof Blob) || typeof metadata?.download_name !== "string") {
        throw new Error("服务返回的文档格式有误，请重试。");
      }
      name = metadata.download_name;
    } else {
      file = await response.blob();
      const fallback = selectedFile.name.replace(/(\.[^.]+)$/, "_译文$1").replace(/\.doc$/i, ".docx");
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
    status(docStatus, "已开始下载「" + name + "」。" + (corrected > 0 ? " 已纠正 " + corrected + " 种拼写。" : ""));
    if (metadata) {
      showMatchedTerms(docMatchedTerms, metadata.matched_terms || []);
      if (docDirection.value === "en-zh") {
        showWordWarnings(docWarnings, metadata.word_warnings || [], metadata.training_vocabulary_available);
      }
    }
  } catch (error) {
    status(docStatus, error instanceof TypeError ? "连接失败，请确认翻译服务正在运行。" : error.message, true);
  } finally {
    exporting = false;
    updateDocument();
  }
});

updateLanguages();
updateControls();
updateDocument();
