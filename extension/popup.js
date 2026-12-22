const SERVER = "http://127.0.0.1:7864";
const log = document.getElementById("log");
const modelSelect = document.getElementById("model");
const questionInput = document.getElementById("question");
const turns = [];

function addLine(className, text) {
  const line = document.createElement("p");
  line.className = className;
  line.textContent = text; // never innerHTML: page and model text is untrusted
  log.append(line);
  log.scrollTop = log.scrollHeight;
  return line;
}

async function loadModels() {
  const response = await fetch(`${SERVER}/models`);
  if (!response.ok) throw new Error("The server can't reach Ollama. Is it running?");
  const { models, default: defaultModel } = await response.json();
  modelSelect.replaceChildren(...models.map((name) => new Option(name)));
  const saved = localStorage.getItem("model");
  modelSelect.value = models.includes(saved) ? saved : defaultModel;
}

async function getPageText() {
  const [tab] = await chrome.tabs.query({ active: true, currentWindow: true });
  const [{ result }] = await chrome.scripting.executeScript({
    target: { tabId: tab.id },
    func: () => document.body.innerText.trim(),
  });
  if (!result) throw new Error("This page has no readable text.");
  return result;
}

// Sends the page to the server, shows the reply as it arrives and returns the full text.
async function run(path, extra = {}) {
  const status = addLine("note", "Reading the page...");
  const content = await getPageText();
  const response = await fetch(SERVER + path, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ content, model: modelSelect.value, ...extra }),
  });
  if (!response.ok) throw new Error(`The server returned an error (${response.status}).`);

  let answer = null;
  const handle = (event) => {
    if (event.type === "error") throw new Error(event.text);
    if (event.type === "status") status.textContent = event.text;
    if (event.type === "search") {
      answer?.remove(); // text written before a search is not the answer
      answer = null;
      addLine("note", `Searched the page for "${event.query}"`);
    }
    if (event.type === "text") {
      answer ??= addLine("answer", "");
      answer.textContent += event.text;
      log.scrollTop = log.scrollHeight;
    }
  };

  const reader = response.body.pipeThrough(new TextDecoderStream()).getReader();
  let buffer = "";
  for (;;) {
    const { value, done } = await reader.read();
    if (done) break;
    const lines = (buffer + value).split("\n");
    buffer = lines.pop();
    lines.forEach((line) => handle(JSON.parse(line)));
  }
  status.remove();
  if (!answer) throw new Error("The model returned no text. Try again or pick another model.");
  return answer.textContent;
}

async function withButtonsDisabled(task) {
  const buttons = document.querySelectorAll("button");
  buttons.forEach((button) => (button.disabled = true));
  try {
    await task();
  } catch (error) {
    const offline = error instanceof TypeError && error.message === "Failed to fetch";
    addLine("error", offline ? "Can't reach the server. Start it, then reopen this popup." : error.message);
  } finally {
    buttons.forEach((button) => (button.disabled = false));
  }
}

modelSelect.addEventListener("change", () => localStorage.setItem("model", modelSelect.value));

document.getElementById("summarize").addEventListener("click", () =>
  withButtonsDisabled(() => run("/summarize")),
);

document.getElementById("ask").addEventListener("submit", (event) => {
  event.preventDefault();
  const question = questionInput.value;
  questionInput.value = "";
  addLine("question", question);
  withButtonsDisabled(async () => {
    const answer = await run("/ask", { question, history: turns });
    turns.push({ role: "user", content: question }, { role: "assistant", content: answer });
  });
});

withButtonsDisabled(loadModels);
