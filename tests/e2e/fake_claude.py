"""A stand-in for the Claude API, so the containers can run a whole agent run with no key.

It answers POST /v1/messages with a fixed script: plan two steps, call `calculator`, ask for
`send_email`, finish. Each reply depends only on the request, so a retried call gets the same one.
"""

from __future__ import annotations

import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

PORT = 9000
API_KEY = "fake-key-for-the-container-test"
EMAIL = {
    "to": "ops@example.com",
    "subject": "17% of 2,340",
    "body": "17% of 2,340 is 397.8.",
}


def _text(payload: dict[str, Any]) -> tuple[list[dict[str, Any]], str]:
    return [{"type": "text", "text": json.dumps(payload)}], "end_turn"


def _tool(name: str, tool_input: dict[str, Any], tool_use_id: str):
    block = {"type": "tool_use", "id": tool_use_id, "name": name, "input": tool_input}
    return [block], "tool_use"


def reply(request: dict[str, Any]) -> tuple[list[dict[str, Any]], str]:
    messages = request["messages"]
    if request.get("tools"):  # act
        if "toolu_calculator" in json.dumps(messages):
            return _tool("send_email", EMAIL, "toolu_email")
        return _tool("calculator", {"expression": "2340 * 17 / 100"}, "toolu_calculator")

    if "steps" in request["output_config"]["format"]["schema"]["properties"]:  # plan
        return _text(
            {
                "rationale": "Compute first, then send.",
                "steps": ["Calculate 17% of 2,340", "Email the result to ops@example.com"],
            }
        )

    emailed = '"tool": "send_email"' in messages[-1]["content"]  # reflect: the latest result
    return _text(
        {
            "assessment": "The email was handled." if emailed else "17% of 2,340 is 397.8.",
            "step_complete": True,
            "decision": "finish" if emailed else "continue",
            "final_answer": "17% of 2,340 is 397.8." if emailed else "",
            "memory_note": "",
        }
    )


class Handler(BaseHTTPRequestHandler):
    def do_GET(self) -> None:  # health check
        self._send(200, {"status": "ok"})

    def do_POST(self) -> None:
        body = self.rfile.read(int(self.headers["content-length"]))
        if self.path.partition("?")[0] != "/v1/messages":
            return self._error(404, "not_found_error", self.path)
        # The SDK sends the key as a bearer token; older versions used x-api-key.
        bearer = self.headers.get("authorization", "").removeprefix("Bearer ")
        if API_KEY not in (bearer, self.headers.get("x-api-key")):
            return self._error(401, "authentication_error", "unexpected API key")
        request = json.loads(body)
        content, stop_reason = reply(request)
        self._send(
            200,
            {
                "id": "msg_fake",
                "type": "message",
                "role": "assistant",
                "model": request["model"],
                "content": content,
                "stop_reason": stop_reason,
                "stop_sequence": None,
                "usage": {"input_tokens": 100, "output_tokens": 20},
            },
        )

    def _error(self, status: int, kind: str, message: str) -> None:
        self._send(status, {"type": "error", "error": {"type": kind, "message": message}})

    def _send(self, status: int, payload: dict[str, Any]) -> None:
        data = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


if __name__ == "__main__":
    ThreadingHTTPServer(("0.0.0.0", PORT), Handler).serve_forever()
