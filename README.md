# Qwen Web Summarizer

A Chrome/Edge extension that summarizes the page you are reading and answers questions about it. Everything runs on your own computer: the models run in [Ollama](https://ollama.com), and no API key is needed.

It started from DataCamp's [Qwen-Agent tutorial](https://www.datacamp.com/tutorial/qwen-agent).

## How it works

```mermaid
flowchart TD
    popup["Extension popup<br/>reads the page text"] --> server["FastAPI server<br/>backend/app.py"]
    server -->|"Summarize"| long{"Longer than<br/>2,000 tokens?"}
    server -->|"Ask"| first["Search the page<br/>with the question"]

    subgraph summary["Summary"]
        long -->|"Yes"| split["Split into sections"]
        split --> notes["Agent summarizes<br/>each section"]
        notes -->|"Join the section summaries"| long
        long -->|"No"| final["Agent writes<br/>the summary"]
    end

    subgraph question["Page question"]
        first --> qa["Agent reads the passages,<br/>question and recent chat"]
        qa --> enough{"Search again?"}
        enough -->|"Yes"| tool["search_page tool<br/>with new keywords"]
        tool --> qa
        enough -->|"No"| answer["Agent writes<br/>the answer"]
    end

    final --> stream["Text streams back<br/>to the popup"]
    answer --> stream
```

Every agent step is a Qwen-Agent `Assistant` calling the model you picked in Ollama.

## Run it

You need Python 3.12, Ollama running, and at least one chat model that supports tools. The default is `qwen3.5:9b`; change `DEFAULT_MODEL` in `backend/agent.py` if you don't have it.

```powershell
uv venv --python 3.12 .venv
uv pip install --python .venv\Scripts\python.exe -r requirements.txt
.venv\Scripts\python.exe -m uvicorn backend.app:app --port 7864
```

Then load the extension:

1. Open `chrome://extensions` (or `edge://extensions`) and turn on Developer mode.
2. Click **Load unpacked** and choose the `extension` folder.
3. Open an article and click the extension's icon.

The popup lists every model installed in Ollama and remembers your choice. The first answer from a model is slow, because Ollama has to load it.

## What was added to the tutorial

| Addition | Why |
| --- | --- |
| Real streaming | The tutorial waits for the whole answer. Here the text appears as the model writes it. |
| Questions about the page | The agent has a `search_page` tool that ranks passages with TF-IDF. |
| Long pages | Pages are split into 2,000-token sections, summarized one by one, then combined. |
| Model picker | Switch between the models installed in Ollama. |
| Tests | They cover splitting, search, streaming and errors, and need no model. |

## Design decisions

- **The first search always runs.** With search left to the model, `qwen2` skipped it once and made up an answer. The server now attaches matching passages to every question, and the agent can call `search_page` again with other keywords.
- **Sections are small.** Ollama gave these models a 4,096-token window on an 8 GB GPU, so input and output have to fit in that together.
- **No `code_interpreter`.** The tutorial enables it, but summarizing doesn't need it, and it would let text on a web page influence code run on your computer.
- **Few permissions.** The extension reads a page only when you click its icon, and can only contact the local server.

## Limits

- Search matches words, not meaning, so a question worded very differently from the page can miss.
- Closing the popup clears the conversation.
- Small models make mistakes. Check anything important against the page.

## Tests

```powershell
.venv\Scripts\python.exe -m pytest
```
