import json

import pytest
from fastapi.testclient import TestClient
from qwen_agent.utils.tokenization_qwen import count_tokens

from backend import agent
from backend.app import app

client = TestClient(app)


def fake_assistant(outputs):
    class Fake:
        def __init__(self, **kwargs):
            pass

        def run(self, messages):
            yield from outputs

    return Fake


def assistant(text, **extra):
    return {"role": "assistant", "content": text, **extra}


@pytest.mark.parametrize("text", ["A short sentence. " * 500, "x" * 5000, "line\n" * 2000])
def test_split_text_respects_limit_and_keeps_everything(text):
    chunks = agent.split_text(text, 100)
    assert all(count_tokens(c) <= 110 for c in chunks)
    assert "".join("".join(chunks).split()) == "".join(text.split())


def test_split_text_of_blank_page_is_empty():
    assert agent.split_text(" \n ", 100) == []


def test_search_page_finds_the_matching_passage():
    page = "Filler about the weather. " * 200 + "The bridge was painted teal. " + "More filler here. " * 200
    result = agent.SearchPage(page).call({"query": "bridge teal"})
    assert "painted teal" in result


def test_search_page_says_when_nothing_matches():
    assert agent.SearchPage("Only cats.").call({"query": "bridge"}).startswith("No passage")


def test_run_agent_turns_cumulative_output_into_deltas(monkeypatch):
    call = assistant("", function_call={"name": "search_page", "arguments": '{"query": "teal"}'})
    result = {"role": "function", "content": "passage"}
    outputs = [[call], [call, result], [call, result, assistant("It is")], [call, result, assistant("It is teal.")]]
    monkeypatch.setattr(agent, "Assistant", fake_assistant(outputs))
    assert list(agent.run_agent("m", "s", [])) == [
        {"type": "search", "query": "teal"},
        {"type": "text", "text": "It is"},
        {"type": "text", "text": " teal."},
    ]


def test_long_page_is_read_to_the_end(monkeypatch):
    prompts = []

    def fake_run(model, system, messages, tools=()):
        prompts.append(messages[0]["content"])
        yield {"type": "text", "text": "note"}

    monkeypatch.setattr(agent, "run_agent", fake_run)
    events = list(agent.summarize("Some filler words. " * 2000 + "THE END", "m"))
    assert len(prompts) > 2
    assert "THE END" in prompts[-2]  # last section, just before the combining step
    assert events[-1] == {"type": "text", "text": "note"}


def test_errors_are_reported_in_the_stream(monkeypatch):
    def broken(*args):
        raise RuntimeError("model not found")
        yield

    monkeypatch.setattr(agent, "summarize", broken)
    response = client.post("/summarize", json={"content": "hi"})
    assert json.loads(response.text) == {"type": "error", "text": "model not found"}


def test_question_is_required():
    assert client.post("/ask", json={"content": "hi"}).status_code == 422


def test_question_always_comes_with_matching_passages(monkeypatch):
    seen = []
    monkeypatch.setattr(agent, "run_agent", lambda model, system, messages, tools: seen.extend(messages) or [])
    page = "Filler words here. " * 500 + "The bridge is teal."
    list(agent.answer(page, "What colour is the bridge?", [], "m"))
    assert "bridge is teal" in seen[-1]["content"]


def test_search_page_prefers_rare_words_and_matches_word_endings():
    common = "What is the colour of the sky over the bridge, the river and the town? " * 10
    page = common * 10 + "\nPainting it red takes years.\n" + common * 10
    assert "Painting it red" in agent.SearchPage(page).call({"query": "is the bridge painted?"})


def test_search_page_works_on_a_one_passage_page():
    assert "teal" in agent.SearchPage("The bridge is teal.").call({"query": "bridge"})
