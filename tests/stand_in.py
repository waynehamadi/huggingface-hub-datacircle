"""A stand-in on 127.0.0.1 for a chat server as huggingface_hub's InferenceClient calls one through base_url (an
OpenAI-compatible POST .../chat/completions: TGI, vLLM, llama.cpp, Inference Providers' router), and for Datacircle's
API when asked.

The chat runs a script: the first user text holds one or more lines `CALL <tool> <json arguments>`, and the model asks
for those tools at once; once every call has its result, it answers `DONE <each result's first 300 characters>`. As
OpenAI's API does, a request is refused with a 400 when a tool message's tool_call_id is no call of the assistant
message before it, when a reply's calls are not each answered, or when a message holds a key OpenAI's shape has not
(an index in a tool call). A stream gives each call in pieces: its id and name first, then its arguments in two, the
call's index on each. Every request is kept in REQUESTS: its path, its body and what was refused in it (None when
nothing). Datacircle's answers are sent gzipped when the request asks for it.
"""

import gzip
import json
import re
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Callable, Dict, List, Optional, Tuple

REQUESTS: List[Dict[str, Any]] = []
KEYS = {"system": {"role", "content", "name"}, "user": {"role", "content", "name"},
        "assistant": {"role", "content", "name", "tool_calls", "refusal", "reasoning", "tool_call_id"},
        "tool": {"role", "content", "tool_call_id", "name"}}
CALL_KEYS = {"id", "type", "function"}


def text_of(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return " ".join(part.get("text", "") for part in content if isinstance(part, dict))
    return ""


def script(texts: List[str]) -> List[Tuple[str, Dict[str, Any]]]:
    for text in texts:
        found = re.findall(r"CALL (\w+) (\{.*?\})\s*$", text, re.M)
        if found:
            return [(name, json.loads(arguments)) for name, arguments in found]
    return []


def done(results: List[str]) -> str:
    return "DONE " + " | ".join(result[:300] for result in results)


def chat_view(body: Dict[str, Any]) -> Tuple[List[str], List[Dict[str, Any]], Optional[str]]:
    """The user's texts, the tool messages, and what an OpenAI-compatible server would refuse in the messages."""
    users, results, ids, answered, wrong = [], [], [], [], None
    for number, message in enumerate(body.get("messages", [])):
        role = message.get("role")
        extra = set(message) - KEYS.get(role, set())
        if wrong is None and (role not in KEYS or extra):
            wrong = f"messages[{number}]: role {role!r}, keys not allowed: {sorted(extra)}"
        if role != "tool" and ids and len(answered) != len(ids) and wrong is None:
            wrong = f"messages[{number}]: {len(ids)} tool calls, {len(answered)} tool messages"
        if role == "assistant":
            calls = message.get("tool_calls") or []
            for tool_call in calls:
                extra = set(tool_call) - CALL_KEYS
                if wrong is None and extra:
                    wrong = f"messages[{number}].tool_calls: keys not allowed: {sorted(extra)}"
                arguments = (tool_call.get("function") or {}).get("arguments")
                if wrong is None and not isinstance(arguments, str):
                    wrong = f"messages[{number}].tool_calls: arguments must be a string, not {arguments!r}"
            ids, answered = [tool_call.get("id") for tool_call in calls], []
        elif role == "tool":
            given = message.get("tool_call_id")
            results.append({"tool_call_id": given, "name": message.get("name"), "content": text_of(message.get("content"))})
            answered.append(given)
            if wrong is None and given not in ids:
                wrong = f"messages[{number}]: tool_call_id {given} is no call of the assistant message before it"
        elif role == "user":
            users.append(text_of(message.get("content")))
    if ids and len(answered) != len(ids) and wrong is None:
        wrong = f"{len(ids)} tool calls, {len(answered)} tool messages"
    return users, results, wrong


class Handler(BaseHTTPRequestHandler):
    api: Optional[Callable[[str, Dict[str, str], Dict[str, str]], Tuple[int, Any, Dict[str, str]]]] = None

    def log_message(self, *args: Any) -> None:
        pass

    def send(self, status: int, body: Any, content_type: str = "application/json", headers: Optional[Dict[str, str]] = None,
             squeeze: bool = False) -> None:
        data = body.encode() if isinstance(body, str) else json.dumps(body).encode()
        headers = dict(headers or {})
        if squeeze:
            data, headers["Content-Encoding"] = gzip.compress(data), "gzip"
        self.send_response(status)
        for key, value in {"Content-Type": content_type, "Content-Length": str(len(data)), **headers}.items():
            self.send_header(key, value)
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self) -> None:
        from urllib.parse import parse_qs, urlparse
        url = urlparse(self.path)
        if type(self).api is None or not url.path.startswith("/v1/"):
            return self.send(404, {"error": "no such path"})
        query = {key: values[0] for key, values in parse_qs(url.query).items()}
        status, body, headers = type(self).api(url.path, query, dict(self.headers))
        self.send(status, body, headers=headers, squeeze="gzip" in (self.headers.get("Accept-Encoding") or ""))

    def do_POST(self) -> None:
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
        seen = {"path": self.path, "body": body, "wrong": None, "authorization": self.headers.get("Authorization")}
        REQUESTS.append(seen)
        if self.path.endswith("/chat/completions"):
            return self.chat(body, seen)
        self.send(404, {"error": {"message": f"unknown path {self.path}"}})

    def chat(self, body: Dict[str, Any], seen: Dict[str, Any]) -> None:
        users, results, wrong = chat_view(body)
        if wrong is not None:
            seen["wrong"] = wrong
            return self.send(400, {"error": {"message": wrong, "type": "invalid_request_error"}})
        calls = script(users)
        answer = done([result["content"] for result in results]) if len(results) >= len(calls) else None
        rid, now = "chatcmpl-" + uuid.uuid4().hex, int(time.time())
        usage = {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}
        tool_calls = [{"id": "call_" + uuid.uuid4().hex[:24], "type": "function",
                       "function": {"name": name, "arguments": json.dumps(arguments)}} for name, arguments in calls]
        if not body.get("stream"):
            message = {"role": "assistant", "content": answer, **({} if answer else {"tool_calls": tool_calls})}
            return self.send(200, {"id": rid, "object": "chat.completion", "model": body.get("model"), "usage": usage,
                                   "created": now, "system_fingerprint": "stand-in",
                                   "choices": [{"index": 0, "message": message, "logprobs": None,
                                                "finish_reason": "stop" if answer else "tool_calls"}]})

        def chunk(delta: Dict[str, Any], finish: Optional[str]) -> str:
            return "data: " + json.dumps({"id": rid, "object": "chat.completion.chunk", "created": now, "model": body.get("model"),
                                          "system_fingerprint": "stand-in",
                                          "choices": [{"index": 0, "delta": delta, "logprobs": None, "finish_reason": finish}]}) + "\n\n"
        events = [chunk({"role": "assistant", "content": ""}, None)]
        if answer:
            events += [chunk({"role": "assistant", "content": answer[:20]}, None),
                       chunk({"role": "assistant", "content": answer[20:]}, "stop")]
        else:
            for index, tool_call in enumerate(tool_calls):
                arguments = tool_call["function"]["arguments"]
                half = len(arguments) // 2
                events.append(chunk({"role": "assistant", "tool_calls": [{"index": index, "id": tool_call["id"], "type": "function",
                                                     "function": {"name": tool_call["function"]["name"], "arguments": ""}}]}, None))
                events.append(chunk({"role": "assistant", "tool_calls": [{"index": index, "function": {"arguments": arguments[:half]}}]}, None))
                events.append(chunk({"role": "assistant", "tool_calls": [{"index": index, "function": {"arguments": arguments[half:]}}]}, None))
            events.append(chunk({"role": "assistant"}, "tool_calls"))
        self.send(200, "".join(events) + "data: [DONE]\n\n", "text/event-stream")


def start(api: Optional[Callable[..., Tuple[int, Any, Dict[str, str]]]] = None) -> ThreadingHTTPServer:
    """The stand-in, serving on a free port of 127.0.0.1 in a thread; api answers GET /v1/... when given."""
    handler = type("StandIn", (Handler,), {"api": staticmethod(api) if api else None})
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server
