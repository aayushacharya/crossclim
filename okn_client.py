"""
Minimal client for the Proto-OKN MCP server (streamable HTTP transport).

The server needs no authentication. We only use tools/call, mostly for
`sparql_query`, which runs against the FRINK federation endpoint and returns
compact JSON ({"columns": [...], "data": [[...]], "count": n}).
"""

import json
import os
import re
import threading

import httpx

OKN_MCP_URL = os.getenv("OKN_MCP_URL", "https://apps.okn.us/okn-mcp-dev/mcp")
PROTOCOL_VERSION = "2025-06-18"


class OKNError(RuntimeError):
    pass


class OKNClient:
    def __init__(self, url: str = OKN_MCP_URL, timeout: float = 180.0):
        self.url = url
        self._http = httpx.Client(timeout=timeout)
        self._session_id = None
        self._request_id = 0
        self._lock = threading.Lock()

    def _post(self, body: dict, session_id: str | None):
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json, text/event-stream",
            "MCP-Protocol-Version": PROTOCOL_VERSION,
        }
        if session_id:
            headers["Mcp-Session-Id"] = session_id
        response = self._http.post(self.url, json=body, headers=headers)
        response.raise_for_status()
        events = re.findall(r"^data: (.*)$", response.text, re.M)
        if events:
            payload = json.loads(events[-1])
        else:
            payload = response.json() if response.text.strip() else None
        return response.headers.get("mcp-session-id"), payload

    def _session(self) -> str:
        with self._lock:
            if self._session_id is None:
                session_id, _ = self._post({
                    "jsonrpc": "2.0", "id": 0, "method": "initialize",
                    "params": {"protocolVersion": PROTOCOL_VERSION, "capabilities": {},
                               "clientInfo": {"name": "climatepub4kg-chatbot", "version": "0.1"}},
                }, None)
                self._post({"jsonrpc": "2.0", "method": "notifications/initialized"}, session_id)
                self._session_id = session_id
            return self._session_id

    def call_tool(self, name: str, arguments: dict) -> str:
        for attempt in range(2):
            session_id = self._session()
            with self._lock:
                self._request_id += 1
                request_id = self._request_id
            try:
                _, payload = self._post({
                    "jsonrpc": "2.0", "id": request_id, "method": "tools/call",
                    "params": {"name": name, "arguments": arguments},
                }, session_id)
            except httpx.HTTPStatusError as exc:
                # An expired session comes back as 400/404: start a new one once.
                if exc.response.status_code in (400, 404) and attempt == 0:
                    with self._lock:
                        self._session_id = None
                    continue
                raise OKNError(f"MCP HTTP {exc.response.status_code}: {exc.response.text[:500]}") from exc
            if payload is None:
                raise OKNError("empty MCP response")
            if "error" in payload:
                raise OKNError(payload["error"].get("message", str(payload["error"])))
            result = payload["result"]
            text = "\n".join(c.get("text", "") for c in result.get("content", []) if c.get("type") == "text")
            if result.get("isError"):
                raise OKNError(text[:1500])
            return text
        raise OKNError("could not establish an MCP session")

    def sparql(self, query: str) -> tuple[list[str], list[list]]:
        text = self.call_tool("sparql_query", {"query": query, "compact": True})
        try:
            data = json.loads(text)
        except json.JSONDecodeError as exc:
            raise OKNError(text[:1500]) from exc
        if not isinstance(data, dict) or "columns" not in data:
            raise OKNError(text[:1500])
        return data["columns"], data.get("data", [])

    def server_info(self) -> dict:
        return json.loads(self.call_tool("get_server_info", {}))
