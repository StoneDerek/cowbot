"use strict";

const form = document.getElementById("questionForm");
const inputBox = document.getElementById("inputBox");
const sendButton = document.getElementById("sendButton");
const clearButton = document.getElementById("clearButton");
const messages = document.getElementById("messages");

// Only plain formatting is kept from an answer. Images are left out because loading one
// would contact whatever address the answer names.
const ALLOWED = {
  ALLOWED_TAGS: [
    "a", "blockquote", "br", "code", "del", "em", "h1", "h2", "h3", "h4", "h5", "h6", "hr",
    "li", "ol", "p", "pre", "strong", "table", "tbody", "td", "th", "thead", "tr", "ul",
  ],
  ALLOWED_ATTR: ["href", "start"],
  RETURN_DOM_FRAGMENT: true,
};
const CONNECTION_ERROR = "Couldn't get an answer. Check that CowBot is still running, then try again.";

let waiting = false;

function setWaiting(value) {
  waiting = value;
  sendButton.disabled = value;
  clearButton.disabled = value;
}

function fitInput() {
  inputBox.style.height = "auto";
  inputBox.style.height = `${inputBox.scrollHeight + inputBox.offsetHeight - inputBox.clientHeight}px`;
}

function addMessage(className, text) {
  const item = document.createElement("li");
  item.className = className;
  item.textContent = text;
  messages.append(item);
  item.scrollIntoView({ block: "end" });
  return item;
}

function showLatestQuestion() {
  [...messages.querySelectorAll(".user")].at(-1)?.scrollIntoView({ block: "start" });
}

function openInNewTab(link) {
  link.target = "_blank";
  link.rel = "noopener noreferrer";
}

function addAnswer(text, sources) {
  const item = addMessage("bot", "");
  item.append(DOMPurify.sanitize(marked.parse(text), ALLOWED));
  item.querySelectorAll("a").forEach(openInNewTab);

  const pages = sources.filter((source) => source.url.startsWith("https://"));
  if (pages.length > 0) {
    const list = document.createElement("div");
    list.className = "sources";
    list.append("Pages searched:");
    for (const source of pages) {
      const link = document.createElement("a");
      link.href = source.url;
      link.textContent = source.title;
      openInNewTab(link);
      const entry = document.createElement("span");
      entry.append(link, ` (checked ${source.checked})`);
      list.append(entry);
    }
    item.append(list);
  }
}

async function postJson(url, body) {
  const response = await fetch(url, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  if (!response.ok) throw new Error(`HTTP ${response.status}`);
  return response.json();
}

async function send() {
  const question = inputBox.value.trim();
  if (waiting || !question) return;

  setWaiting(true);
  messages.querySelectorAll(".error").forEach((item) => item.remove());
  const asked = addMessage("user", question);
  const progress = addMessage("progress", "Looking through the pages...");
  inputBox.value = "";
  fitInput();

  let answer;
  try {
    answer = await postJson("/ask", { question });
  } catch {
    answer = { status: "error", text: CONNECTION_ERROR };
  }
  progress.remove();
  if (answer.status === "error") {
    // Give the question back so it can be sent again without retyping.
    asked.remove();
    addMessage("error", answer.text);
    inputBox.value = [question, inputBox.value].filter(Boolean).join("\n");
    fitInput();
  } else {
    addAnswer(answer.text, answer.sources);
    showLatestQuestion();
  }
  setWaiting(false);
}

async function clearChat() {
  setWaiting(true);
  try {
    await postJson("/clear", {});
    messages.replaceChildren();
  } catch {
    addMessage("error", "Couldn't clear the chat. Check that CowBot is still running, then try again.");
  }
  setWaiting(false);
}

async function loadHistory() {
  const response = await fetch("/history");
  if (!response.ok) return;
  for (const turn of await response.json()) {
    addMessage("user", turn.question);
    addAnswer(turn.answer, turn.sources);
  }
  showLatestQuestion();
}

inputBox.addEventListener("input", fitInput);
inputBox.addEventListener("keydown", (event) => {
  // isComposing: Enter is choosing a character in a Chinese, Japanese or Korean keyboard.
  if (event.key === "Enter" && !event.shiftKey && !event.isComposing) {
    event.preventDefault();
    send();
  }
});
form.addEventListener("submit", (event) => {
  event.preventDefault();
  send();
});
clearButton.addEventListener("click", clearChat);
setWaiting(true);
loadHistory().finally(() => setWaiting(false));
