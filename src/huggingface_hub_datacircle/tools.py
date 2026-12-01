"""Tools for huggingface_hub's InferenceClient on Datacircle's open API, https://api.datacircle.dev/v1: no key, no account.

datacircle_tools() gives the four as tool definitions for client.chat_completion(tools=...), its stream=True and its
alias client.chat.completions.create, and AsyncInferenceClient's, beside an app's own; call() and call_all() run the
tool calls the model returns into the tool messages to send back, acall() and acall_all() in a thread for an event
loop, and collect_tool_calls() gathers a stream's calls. A tool makes one HTTPS GET and gives the model the API's answer
as JSON text. A refusal (an unknown slug, an argument out of range, the API out of reach) is the JSON text
{"error": the API's words}, so the model can call again and the chat goes on. Not every model keeps to a tool's
schema, so each tool checks its arguments before any call.
"""

import asyncio
import copy
import json
import urllib.parse
from typing import Any, Dict, List, Mapping, Optional, Sequence

from huggingface_hub_datacircle import _api


def _text(answer: Any) -> str:
    return json.dumps(answer, ensure_ascii=False)


def _best(plans: Any) -> Optional[Dict[str, Any]]:
    """A provider's best plan on an API: its lowest rank, a plan with no score having none."""
    ranked = sorted(plans, key=lambda plan: plan.get("rank") if isinstance(plan.get("rank"), (int, float)) else float("inf"))
    return _api.brief(ranked[0], ["plan", "score", "perThousand", "page"]) if ranked else None


def _list_apis(query: Any = None, limit: Any = None) -> Dict[str, Any]:
    count = _api.whole("limit", limit, 1, 200) or 20
    apis = _api.get("/apis")
    words = [word for word in str(query or "").lower().replace("-", " ").split() if word]
    held = []
    for index, api in enumerate(apis):
        name = f"{api.get('api', '')} {str(api.get('slug', '')).replace('-', ' ')}".lower()
        matched = sum(word in name for word in words)
        if matched or not words:
            held.append((-matched, index, api))
    found = [_api.brief(api, _api.API_KEYS) for _, _, api in sorted(held, key=lambda h: h[:2])]
    return {"total": len(found), "apis": found[:count]}


def _best_plans(slug: Any = None, limit: Any = None) -> Dict[str, Any]:
    made = _api.slug(slug)
    if not made:
        raise _api.DatacircleError("Give an API's slug, like 'email-finder': datacircle_list_apis gives every slug")
    answer = _api.get(f"/apis/{urllib.parse.quote(made)}/best", {"limit": _api.whole("limit", limit, 1, 50)})
    return {**answer, "plans": [_api.brief(plan) for plan in answer.get("plans") or []]}


def _search_plans(api: Any = None, query: Any = None, sort: Any = None, limit: Any = None, offset: Any = None) -> Dict[str, Any]:
    order = str(sort).strip().lower() if sort not in (None, "") else None
    if order is not None and order not in ("score", "provider", "price"):
        raise _api.DatacircleError(f"sort must be score, provider or price, not {sort!r}")
    params = {"api": api, "query": query, "sort": order, "limit": _api.whole("limit", limit, 1, 50),
              "offset": _api.whole("offset", offset, 0)}
    answer = _api.get("/plans", params)
    return {**answer, "plans": [_api.brief(plan) for plan in answer.get("plans") or []]}


def _provider(slug: Any = None) -> Dict[str, Any]:
    made = _api.slug(slug)
    if not made:
        raise _api.DatacircleError("Give a provider's slug or name, like 'bright-data' or 'Bright Data'")
    answer = _api.get(f"/providers/{urllib.parse.quote(made)}")
    apis = [{**_api.brief(entry, ["api", "slug", "rank", "bestPage"]), "plans": len(entry.get("plans") or []),
             "best": _best(entry.get("plans") or [])} for entry in answer.get("apis") or []]
    return {**answer, "apis": apis}


_PRICE = "perThousand is a plan's price of 1,000 items in dollars, pay the plan's whole price in its currency."
_LIMIT = {"type": "integer", "minimum": 1, "maximum": 50, "description": "How many plans to give, 1 to 50. 10 when left out."}

# Each tool: what the model reads of it, and the function that answers it. The schemas use only what every server behind
# chat_completion takes (Inference Providers, TGI, vLLM, llama.cpp, an OpenAI-compatible base_url): type, description,
# enum, minimum, maximum, required.
_TOOLS: Dict[str, Dict[str, Any]] = {
    "datacircle_list_apis": {
        "run": _list_apis,
        "description": "Lists the GTM APIs on Datacircle's sheet (https://datacircle.dev), with each API's slug, how many plans "
                       "and providers it has and its best plan. Call it to find an API's slug when you don't know it. Gives "
                       "total, the APIs found, and apis, up to limit of them.",
        "parameters": {"type": "object", "properties": {
            "query": {"type": "string", "description": "Words of the API's name or slug, like 'email' or 'linkedin profile'. "
                                                       "The APIs that hold the most of them come first, in the sheet's order "
                                                       "when left out."},
            "limit": {"type": "integer", "minimum": 1, "maximum": 200,
                      "description": "How many APIs to give, 1 to 200. 20 when left out, of about 170."}}},
    },
    "datacircle_best_plans": {
        "run": _best_plans,
        "description": "Gives an API's plans best first by their score out of 100 on Datacircle's benchmark "
                       "(https://datacircle.dev), each with its rank, provider, plan, $ per 1,000 calls and its page: the "
                       "best providers of an API. " + _PRICE,
        "parameters": {"type": "object", "properties": {
            "slug": {"type": "string", "description": "The API's slug, like 'email-finder' or 'linkedin-profile', as "
                                                      "datacircle_list_apis gives it."},
            "limit": _LIMIT}, "required": ["slug"]},
    },
    "datacircle_search_plans": {
        "run": _search_plans,
        "description": "Searches every plan on Datacircle's sheet (https://datacircle.dev), or one API's, by provider or plan "
                       "name, sorted by score, provider or price. Gives total, offset and up to limit plans. " + _PRICE,
        "parameters": {"type": "object", "properties": {
            "api": {"type": "string", "description": "Only this API's plans, by its name or slug, like 'email-finder'. A "
                                                     "provider's name goes in query, never here. Every API when left out."},
            "query": {"type": "string", "description": "Words that must all appear in the provider's or plan's name, like "
                                                       "'bright data'."},
            "sort": {"type": "string", "enum": ["score", "provider", "price"],
                     "description": "score (best first, the default), provider (A to Z) or price ($ per 1,000, lowest first)."},
            "limit": _LIMIT,
            "offset": {"type": "integer", "minimum": 0, "description": "How many found plans to skip first. 0 when left out."}}},
    },
    "datacircle_provider": {
        "run": _provider,
        "description": "Gives each API one provider sells and its rank on each on Datacircle's benchmark "
                       "(https://datacircle.dev), with its best plan there.",
        "parameters": {"type": "object", "properties": {
            "slug": {"type": "string", "description": "The provider's slug, like 'bright-data', or its name, like 'Bright "
                                                      "Data', which is made a slug."}}, "required": ["slug"]},
    },
}
TOOL_NAMES = list(_TOOLS)


def _names(tool_names: Optional[Sequence[str]]) -> List[str]:
    if isinstance(tool_names, str):
        raise TypeError("tool_names is a list of names, like ['datacircle_best_plans']")
    for name in tool_names or []:
        if name not in _TOOLS:
            raise ValueError(f"Datacircle has no tool {name!r}: its tools are {', '.join(TOOL_NAMES)}")
    return TOOL_NAMES if tool_names is None else list(tool_names)


def datacircle_tools(tool_names: Optional[Sequence[str]] = None) -> List[Dict[str, Any]]:
    """The tools for client.chat_completion(messages, model=..., tools=datacircle_tools()), its stream=True, its alias
    client.chat.completions.create and AsyncInferenceClient's, or beside one's own: tools=[*datacircle_tools(), my_tool].
    tool_names keeps some of them only, in their order here; all four when left out. Each is a new dict, so an app may
    change its copy."""
    return [{"type": "function", "function": {"name": name, "description": _TOOLS[name]["description"],
                                              "parameters": copy.deepcopy(_TOOLS[name]["parameters"])}}
            for name in _names(tool_names)]


def run(name: str, arguments: Any = None) -> str:
    """What a tool gives the model for these arguments, as JSON text: the API's answer, or {"error": its words}.
    arguments is a mapping or its JSON text (huggingface_hub before 0.25 and some servers give a mapping); the ones the
    tool doesn't take are left out, and null ones too."""
    if name not in _TOOLS:
        raise ValueError(f"Datacircle has no tool {name!r}: its tools are {', '.join(TOOL_NAMES)}")
    if isinstance(arguments, bytes):
        arguments = arguments.decode("utf-8", "replace")
    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments) if arguments.strip() else {}
        except ValueError:
            return _text({"error": f"the arguments are no JSON object: {arguments[:200]!r}"})
    if arguments is not None and not isinstance(arguments, Mapping):
        return _text({"error": f"the arguments are no JSON object: {str(arguments)[:200]!r}"})
    given = dict(arguments or {})
    taken = _TOOLS[name]["parameters"]["properties"]
    try:
        return _text(_TOOLS[name]["run"](**{key: given.get(key) for key in taken}))
    except _api.DatacircleError as error:
        return _text({"error": str(error)})


def _field(item: Any, key: str) -> Any:
    """A field of a dict, or of huggingface_hub's types (dicts too, read by attribute: 0.24 warns on a dict's read)."""
    if type(item) is dict or not hasattr(item, key):
        return item.get(key) if isinstance(item, Mapping) else None
    return getattr(item, key)


def _named(tool_call: Any) -> Optional[str]:
    """The tool's name in a tool call (huggingface_hub's ChatCompletionOutputToolCall, or a dict of its shape): when it
    is one of ours."""
    name = _field(_field(tool_call, "function"), "name")
    return name if name in _TOOLS else None


def call(tool_call: Any) -> Optional[Dict[str, str]]:
    """The tool message for one tool call the model returned (one of response.choices[0].message.tool_calls, or a dict
    of its shape), to append to the messages: {"role": "tool", "tool_call_id": its id, "name": the tool's name,
    "content": the JSON text}, as huggingface_hub's own MCP agent sends one. None when the call is for a tool that is
    not one of these four, so the app runs its own."""
    name = _named(tool_call)
    if name is None:
        return None
    return {"role": "tool", "tool_call_id": _field(tool_call, "id"), "name": name,
            "content": run(name, _field(_field(tool_call, "function"), "arguments"))}


def _calls(message_or_calls: Any) -> Sequence[Any]:
    """A reply's tool calls, from its message (or a dict of its shape) or from the list itself."""
    if message_or_calls is None:
        return []
    if isinstance(message_or_calls, (list, tuple)):
        return message_or_calls
    return _field(message_or_calls, "tool_calls") or []


def call_all(message_or_calls: Any) -> List[Dict[str, str]]:
    """The tool messages for the calls of these four tools in a reply (its message, or its tool_calls), in their order.
    Calls of other tools are left out, for the app to run."""
    return [message for message in (call(tool_call) for tool_call in _calls(message_or_calls)) if message is not None]


async def acall(tool_call: Any) -> Optional[Dict[str, str]]:
    """call() for AsyncInferenceClient: its HTTPS GET runs in a thread, so the event loop goes on."""
    if _named(tool_call) is None:
        return None
    return await asyncio.to_thread(call, tool_call)


async def acall_all(message_or_calls: Any) -> List[Dict[str, str]]:
    """call_all() for AsyncInferenceClient: the calls run at once, their messages in the calls' order."""
    messages = await asyncio.gather(*(acall(tool_call) for tool_call in _calls(message_or_calls)))
    return [message for message in messages if message is not None]


class _Gathered(dict):
    """A tool call gathered from a stream: a plain dict to the JSON that is sent, its index in the stream kept aside, as a
    server that takes OpenAI's shape refuses an index in an assistant message's tool_calls."""

    index: Any = None


def collect_tool_calls(calls: List[Dict[str, Any]], delta_tool_calls: Any) -> List[Dict[str, Any]]:
    """Adds a stream chunk's tool calls (chunk.choices[0].delta.tool_calls) to calls and gives calls back. A server sends
    a call in pieces, its id and name on the first and the call's index on each, and the pieces of an index make one call;
    huggingface_hub before 0.25 gives one piece where later ones give a list. Each call is a dict {"id", "type":
    "function", "function": {"name", "arguments"}}, for the assistant message's tool_calls and for call_all()."""
    if delta_tool_calls is None:
        return calls
    pieces = [delta_tool_calls] if isinstance(delta_tool_calls, Mapping) or not isinstance(delta_tool_calls, (list, tuple)) \
        else delta_tool_calls
    for delta in pieces:
        index, given = _field(delta, "index"), _field(delta, "id")
        given = given if isinstance(given, str) and given not in ("", "null") else None
        function = _field(delta, "function")
        name, arguments = _field(function, "name"), _field(function, "arguments")
        if isinstance(arguments, Mapping):
            arguments = json.dumps(arguments, ensure_ascii=False)
        held = next((made for made in reversed(calls) if index is not None and getattr(made, "index", None) == index), None)
        if held is None or (given and held["id"] and given != held["id"]):
            held = _Gathered(id=given, type="function", function={"name": "", "arguments": ""})
            held.index = index if index is not None else len(calls)
            calls.append(held)
        held["id"] = held["id"] or given
        held["function"]["name"] = held["function"]["name"] or name or ""
        if isinstance(arguments, str):
            held["function"]["arguments"] += arguments
    return calls


__all__: List[str] = ["TOOL_NAMES", "acall", "acall_all", "call", "call_all", "collect_tool_calls", "datacircle_tools", "run"]
