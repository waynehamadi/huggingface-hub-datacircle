"""Offline tests: the tools against a stand-in for Datacircle's API on 127.0.0.1, by run(), call() and call_all() on
huggingface_hub's own tool calls, sent by InferenceClient's chat_completion (plain and streamed), its alias
chat.completions.create and AsyncInferenceClient's chat_completion to a stand-in chat server through base_url."""

import asyncio
import json
import os
import sys
import time

import pytest

sys.path.insert(0, os.path.dirname(__file__))
import stand_in  # noqa: E402

from huggingface_hub import AsyncInferenceClient, InferenceClient  # noqa: E402

from huggingface_hub_datacircle import (  # noqa: E402
    TOOL_NAMES,
    acall,
    acall_all,
    call,
    call_all,
    collect_tool_calls,
    datacircle_tools,
    run,
)
from huggingface_hub_datacircle import _api  # noqa: E402

PLAN = {"api": "Employee email", "rank": 1, "provider": "Hunter", "plan": "Starter", "score": 80.1, "perThousand": 4.9,
        "page": "https://datacircle.dev/x", "terms": "long", "aggregators": ["a"]}
SEEN = []
BUSY = []
MODEL = "meta-llama/Llama-3.3-70B-Instruct"


def api(path, query, headers):
    SEEN.append((path, query, headers.get("User-Agent"), headers.get("Accept-Encoding")))
    if path == "/v1/plans" and query.get("query") == "busy" and not BUSY:
        BUSY.append(1)
        return 429, {"error": "slow down"}, {"Retry-After": "1"}
    if path == "/v1/apis":
        return 200, [{"api": "Employee email", "slug": "email-finder", "plans": 9, "providers": 3, "extra": 1},
                     {"api": "Employee profile", "slug": "linkedin-profile", "plans": 4, "providers": 2}], {}
    if path == "/v1/apis/email-finder/best":
        return 200, {"api": "Employee email", "slug": "email-finder", "total": 1, "plans": [PLAN]}, {}
    if path.startswith("/v1/apis/"):
        return 404, {"error": "no API has the slug nope", "slugs": ["email-finder", "linkedin-profile"]}, {}
    if path == "/v1/plans" and query.get("query") == "down":
        return 503, {"error": "down for a minute"}, {}
    if path == "/v1/plans":
        return 200, {"total": 1, "offset": 0, "plans": [PLAN]}, {}
    if path == "/v1/providers/bright-data":
        return 200, {"provider": "Bright Data", "slug": "bright-data", "website": "https://brightdata.com",
                     "apis": [{"api": "Employee email", "slug": "email-finder", "rank": 7, "sheetPage": "s",
                               "plans": [dict(PLAN, rank=9, plan="B"), dict(PLAN, rank=7, plan="A")]}]}, {}
    return 404, {"error": "no provider has this slug"}, {}


@pytest.fixture(scope="module", autouse=True)
def server():
    made = stand_in.start(api)
    before = _api.BASE_URL
    _api.BASE_URL = f"http://127.0.0.1:{made.server_address[1]}/v1"
    yield f"http://127.0.0.1:{made.server_address[1]}"
    _api.BASE_URL = before
    made.shutdown()


@pytest.fixture
def client(server):
    return InferenceClient(base_url=server, api_key="test")


def calls_made(name, arguments):
    SEEN.clear()
    return json.loads(run(name, arguments)), list(SEEN)


def field(item, key):
    """A field of a dict or of huggingface_hub's types, by attribute: 0.24 warns on a dict's read of its types."""
    return getattr(item, key) if hasattr(item, key) else item[key]


def add_two_numbers(a, b):
    return int(a) + int(b)


ADD = {"type": "function", "function": {"name": "add_two_numbers", "description": "Adds two numbers.", "parameters": {
    "type": "object", "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}}, "required": ["a", "b"]}}}


def test_definitions():
    tools = datacircle_tools()
    assert [tool["function"]["name"] for tool in tools] == TOOL_NAMES == [
        "datacircle_list_apis", "datacircle_best_plans", "datacircle_search_plans", "datacircle_provider"]
    for tool in tools:
        assert tool["type"] == "function" and "https://datacircle.dev" in tool["function"]["description"]
        assert tool["function"]["parameters"]["type"] == "object"
    search = tools[2]["function"]["parameters"]["properties"]
    assert search["sort"]["enum"] == ["score", "provider", "price"] and search["limit"]["maximum"] == 50
    assert tools[1]["function"]["parameters"]["required"] == ["slug"]
    assert [tool["function"]["name"] for tool in datacircle_tools(["datacircle_provider"])] == ["datacircle_provider"]
    tools[0]["function"]["description"] = "changed"
    assert datacircle_tools()[0]["function"]["description"] != "changed"
    with pytest.raises(ValueError):
        datacircle_tools(["nope"])
    with pytest.raises(TypeError):
        datacircle_tools("datacircle_provider")
    from huggingface_hub import ChatCompletionInputTool
    for tool in tools:
        assert ChatCompletionInputTool.parse_obj_as_instance(tool).function.name == tool["function"]["name"]


def test_each_tool_calls_the_api_gzipped():
    answer, seen = calls_made("datacircle_list_apis", {"query": "profile", "limit": 1})
    assert answer == {"total": 1, "apis": [{"api": "Employee profile", "slug": "linkedin-profile", "plans": 4, "providers": 2}]}
    assert seen == [("/v1/apis", {}, "huggingface-hub-datacircle/0.1.0", "gzip")]
    answer, seen = calls_made("datacircle_best_plans", '{"slug": "Email Finder", "limit": 3}')
    assert seen[0][:2] == ("/v1/apis/email-finder/best", {"limit": "3"})
    assert answer["plans"] == [{key: PLAN[key] for key in ("api", "rank", "provider", "plan", "score", "perThousand", "page")}]
    answer, seen = calls_made("datacircle_search_plans", {"api": "email-finder", "query": "hunter", "sort": "price",
                                                          "limit": "2", "offset": 1, "unknown": 1})
    assert seen[0][:2] == ("/v1/plans", {"api": "email-finder", "query": "hunter", "sort": "price", "limit": "2", "offset": "1"})
    answer, seen = calls_made("datacircle_provider", {"slug": "Bright Data"})
    assert seen[0][0] == "/v1/providers/bright-data"
    assert answer["apis"] == [{"api": "Employee email", "slug": "email-finder", "rank": 7, "plans": 2,
                               "best": {"plan": "A", "score": 80.1, "perThousand": 4.9, "page": "https://datacircle.dev/x"}}]


def test_refusals_in_the_apis_words():
    answer, _ = calls_made("datacircle_best_plans", {"slug": "nope"})
    assert "404" in answer["error"] and "email-finder, linkedin-profile" in answer["error"]
    answer, _ = calls_made("datacircle_search_plans", {"query": "down"})
    assert "503" in answer["error"] and "down for a minute" in answer["error"]
    answer, seen = calls_made("datacircle_best_plans", {"slug": "email-finder", "limit": 51})
    assert answer == {"error": "limit must be from 1 to 50, not 51"} and seen == []
    answer, seen = calls_made("datacircle_search_plans", '{"sort": "cheapest"}')
    assert "sort must be score, provider or price" in answer["error"] and seen == []
    assert "no JSON object" in json.loads(run("datacircle_provider", "{oops"))["error"]
    assert "Give a provider's slug" in json.loads(run("datacircle_provider", None))["error"]
    with pytest.raises(ValueError):
        run("nope", {})
    started = time.monotonic()
    answer, seen = calls_made("datacircle_search_plans", {"query": "busy"})
    assert answer["total"] == 1 and len(seen) == 2 and time.monotonic() - started >= 1


def test_call_on_huggingface_hubs_tool_calls():
    from huggingface_hub import ChatCompletionOutputMessage
    message = ChatCompletionOutputMessage.parse_obj_as_instance({"role": "assistant", "content": None, "tool_calls": [
        {"id": "call_1", "type": "function", "function": {"name": "datacircle_best_plans", "arguments": '{"slug": "email-finder"}'}},
        {"id": "call_2", "type": "function", "function": {"name": "add_two_numbers", "arguments": '{"a": 1, "b": 2}'}},
        # huggingface_hub before 0.25 and some servers give the arguments as an object
        {"id": "call_3", "type": "function", "function": {"name": "datacircle_provider", "arguments": {"slug": "bright-data"}}}]})
    first = call(message.tool_calls[0])
    assert first["role"] == "tool" and first["tool_call_id"] == "call_1" and first["name"] == "datacircle_best_plans"
    assert json.loads(first["content"])["plans"][0]["provider"] == "Hunter"
    assert call(message.tool_calls[1]) is None
    messages = call_all(message)
    assert [m["tool_call_id"] for m in messages] == ["call_1", "call_3"]
    assert json.loads(messages[1]["content"])["slug"] == "bright-data"
    assert call_all(message.tool_calls[2:])[0]["name"] == "datacircle_provider" and call_all(None) == []
    assert asyncio.run(acall(message.tool_calls[1])) is None
    assert [m["tool_call_id"] for m in asyncio.run(acall_all(message))] == ["call_1", "call_3"]


def stream_turn(chunks):
    content, calls = "", []
    for chunk in chunks:
        delta = chunk.choices[0].delta
        content += delta.content or ""
        collect_tool_calls(calls, delta.tool_calls)
    return content, calls


def chat_loop(client, question, tools, stream=False, alias=False):
    """The README's loop: ask, run each call (ours with call(), the app's own itself), ask again, till an answer."""
    messages = [{"role": "user", "content": question}]
    ask = client.chat.completions.create if alias else client.chat_completion
    for _ in range(4):
        if stream:
            content, calls = stream_turn(ask(model=MODEL, messages=messages, tools=tools, stream=True))
            message = {"role": "assistant", "content": content, "tool_calls": calls}
        else:
            message = ask(model=MODEL, messages=messages, tools=tools).choices[0].message
            content, calls = message.content, message.tool_calls or []
        if not calls:
            return content
        messages.append(message)
        for tool_call in calls:
            result = call(tool_call)
            if result is None:
                function = field(tool_call, "function")
                result = {"role": "tool", "tool_call_id": field(tool_call, "id"), "name": field(function, "name"),
                          "content": str(add_two_numbers(**json.loads(field(function, "arguments"))))}
            messages.append(result)
    raise AssertionError("no answer after 4 turns")


QUESTION = ('CALL datacircle_best_plans {"slug": "email-finder", "limit": 1}\nCALL add_two_numbers {"a": 1, "b": 2}\n'
            'CALL datacircle_list_apis {"query": "profile"}')


@pytest.mark.parametrize("stream,alias", [(False, False), (True, False), (False, True), (True, True)])
def test_chat_beside_an_apps_own_tool(client, stream, alias):
    stand_in.REQUESTS.clear()
    answer = chat_loop(client, QUESTION, [*datacircle_tools(), ADD], stream, alias)
    assert answer.startswith("DONE ") and '"Hunter"' in answer and "| 3 |" in answer and "linkedin-profile" in answer
    sent = stand_in.REQUESTS
    assert [r["wrong"] for r in sent] == [None, None] and all(bool(r["body"].get("stream")) == stream for r in sent)
    assert all(r["path"] == "/v1/chat/completions" and r["authorization"] == "Bearer test" for r in sent)
    assert [tool["function"]["name"] for tool in sent[0]["body"]["tools"]] == TOOL_NAMES + ["add_two_numbers"]
    assert sent[0]["body"]["tools"][2]["function"]["parameters"] == datacircle_tools()[2]["function"]["parameters"]
    tool_messages = [m for m in sent[1]["body"]["messages"] if m["role"] == "tool"]
    assert [m["name"] for m in tool_messages] == ["datacircle_best_plans", "add_two_numbers", "datacircle_list_apis"]


def test_a_refusal_goes_back_to_the_model(client):
    stand_in.REQUESTS.clear()
    answer = chat_loop(client, 'CALL datacircle_best_plans {"slug": "nope"}', datacircle_tools())
    assert "no API has the slug nope" in answer and "email-finder, linkedin-profile" in answer


@pytest.mark.parametrize("stream", [False, True])
def test_async_client_runs_the_calls_at_once(server, stream):
    stand_in.REQUESTS.clear()
    client = AsyncInferenceClient(base_url=server, api_key="test")

    async def turn(messages):
        if not stream:
            return (await client.chat_completion(messages, model=MODEL, tools=datacircle_tools())).choices[0].message
        content, calls = "", []
        async for chunk in await client.chat_completion(messages, model=MODEL, tools=datacircle_tools(), stream=True):
            content += chunk.choices[0].delta.content or ""
            collect_tool_calls(calls, chunk.choices[0].delta.tool_calls)
        return {"role": "assistant", "content": content, "tool_calls": calls}

    async def main():
        messages = [{"role": "user", "content": 'CALL datacircle_best_plans {"slug": "email-finder"}\n'
                                                'CALL datacircle_provider {"slug": "Bright Data"}'}]
        message = await turn(messages)
        messages.append(message)
        messages.extend(await acall_all(message))
        answer = await turn(messages)
        if hasattr(client, "close"):
            await client.close()
        return field(answer, "content")
    answer = asyncio.run(main())
    assert answer.startswith("DONE ") and "Hunter" in answer and "bright-data" in answer
    assert [r["wrong"] for r in stand_in.REQUESTS] == [None, None]


def test_collect_tool_calls_from_pieces():
    calls = []
    collect_tool_calls(calls, [{"index": 0, "id": "call_1", "function": {"name": "datacircle_provider", "arguments": '{"sl'}}])
    collect_tool_calls(calls, [{"index": 0, "function": {"arguments": 'ug": "bright-data"}'}},
                               {"index": 1, "id": "call_2", "function": {"name": "add_two_numbers", "arguments": {"a": 1}}}])
    collect_tool_calls(calls, None)
    collect_tool_calls(calls, {"index": 1, "id": None, "function": {"name": None, "arguments": ""}})  # one piece, as 0.24 gives
    assert json.loads(json.dumps(calls)) == calls == [
        {"id": "call_1", "type": "function", "function": {"name": "datacircle_provider", "arguments": '{"slug": "bright-data"}'}},
        {"id": "call_2", "type": "function", "function": {"name": "add_two_numbers", "arguments": '{"a": 1}'}}]
    assert [json.loads(m["content"])["slug"] for m in call_all(calls)] == ["bright-data"]
    whole = []
    collect_tool_calls(whole, [{"index": 0, "id": "call_a", "function": {"name": "datacircle_provider", "arguments": "{}"}}])
    collect_tool_calls(whole, [{"index": 0, "id": "call_b", "function": {"name": "datacircle_list_apis", "arguments": "{}"}}])
    assert [made["id"] for made in whole] == ["call_a", "call_b"]
