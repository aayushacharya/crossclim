"""
Run the chatbot on a local Ollama model instead of Gemini, without changing agents.py or variants.py.

OllamaClient mimics the slice of google-genai the chatbot uses: client.models.generate_content(model, contents,
config) and client.caches. Gemini contents (text, function calls, function responses) become Ollama chat messages,
the Python tool callables become JSON-schema tools (via google-genai's own declaration builder, so the tools are
described to every model the same way), and response_schema becomes Ollama's structured-output `format`. Replies
come back as genai GenerateContentResponse objects, so .function_calls, .text, .parsed and usage_metadata work as
before. caches.create always fails, so the ontology cache sends the ontology inline (its existing fallback).

Use: run_system.py --backend ollama --model qwen3.8:27b
"""

import json
import os
import threading

import httpx
from google.genai import types
from pydantic import BaseModel

OLLAMA_HOST = os.getenv("OLLAMA_HOST_URL", "http://localhost:11434")
NUM_CTX = int(os.getenv("OLLAMA_NUM_CTX", "98304"))  # the inline ontology alone is ~33k tokens
KEEP_ALIVE = os.getenv("OLLAMA_KEEP_ALIVE", "10m")   # release the shared GPU soon after a run
CHARS_PER_TOKEN = 3.5                                 # rough estimate, only to flag prompts near NUM_CTX


def _json_schema(schema) -> dict:
    """google-genai Schema (dumped) -> JSON schema with lower-case types."""
    if not isinstance(schema, dict):
        return schema
    out = {}
    for key, value in schema.items():
        if key == "type":
            out["type"] = str(value).split(".")[-1].lower()
        elif key == "properties":
            out["properties"] = {k: _json_schema(v) for k, v in value.items()}
        elif key == "items":
            out["items"] = _json_schema(value)
        elif key == "any_of":
            out["anyOf"] = [_json_schema(v) for v in value]
        elif key in ("description", "enum", "required", "default"):
            out[key] = value
        elif key == "nullable" and value:
            out["nullable"] = True
    return out


def tool_specs(functions) -> list[dict]:
    specs = []
    for f in functions or []:
        decl = types.FunctionDeclaration.from_callable_with_api_option(callable=f, api_option="GEMINI_API")
        params = decl.parameters.model_dump(exclude_none=True) if decl.parameters else {"type": "OBJECT"}
        specs.append(dict(type="function", function=dict(name=decl.name, description=decl.description or "",
                                                         parameters=_json_schema(params))))
    return specs


def _coerce(value, schema: dict):
    """Convert a model's argument to the declared type where that is unambiguous ("40" -> 40, "[]" -> [], "T1" -> 1).

    Local models often send numbers and lists as strings. Gemini's SDK returns typed arguments, so without this the
    comparison would test JSON formatting rather than retrieval. Values that cannot be converted are left as they
    are and fail in the tool, which counts against the model.
    """
    kind = schema.get("type")
    if kind == "integer" and isinstance(value, str):
        text = value.strip().lstrip("Tt")
        if text.lstrip("-").isdigit():
            return int(text)
    if kind == "integer" and isinstance(value, float) and value.is_integer():
        return int(value)
    if kind == "number" and isinstance(value, str):
        try:
            return float(value)
        except ValueError:
            return value
    if kind == "boolean" and isinstance(value, str) and value.strip().lower() in ("true", "false"):
        return value.strip().lower() == "true"
    if kind == "array" and isinstance(value, str):
        text = value.strip()
        if text.startswith("["):
            try:
                return json.loads(text)
            except ValueError:
                pass
        return [v.strip() for v in text.split(",") if v.strip()]
    return value


def coerce_args(args: dict, spec: dict | None) -> dict:
    properties = (spec or {}).get("parameters", {}).get("properties", {})
    return {k: _coerce(v, properties.get(k, {})) for k, v in args.items()}


def _as_contents(contents) -> list[types.Content]:
    if isinstance(contents, str):
        return [types.Content(role="user", parts=[types.Part.from_text(text=contents)])]
    return list(contents)


def to_messages(system: str | None, contents) -> list[dict]:
    messages = [dict(role="system", content=system)] if system else []
    for content in _as_contents(contents):
        texts = [p.text for p in content.parts if p.text and not p.thought]
        calls = [p.function_call for p in content.parts if p.function_call]
        results = [p.function_response for p in content.parts if p.function_response]
        if content.role == "model":
            message = dict(role="assistant", content="\n".join(texts))
            if calls:
                message["tool_calls"] = [dict(function=dict(name=c.name, arguments=dict(c.args or {}))) for c in calls]
            messages.append(message)
        elif results:
            for r in results:
                messages.append(dict(role="tool", tool_name=r.name, content=json.dumps(r.response, default=str)))
        else:
            messages.append(dict(role="user", content="\n".join(texts)))
    return messages


class _Models:
    def __init__(self, host: str, think):
        self._http = httpx.Client(base_url=host, timeout=1800)
        self._think = think
        self.max_prompt_tokens = 0
        self._lock = threading.Lock()

    def generate_content(self, model: str, contents, config: types.GenerateContentConfig | None = None):
        config = config or types.GenerateContentConfig()
        system = config.system_instruction if isinstance(config.system_instruction, str) else None
        messages = to_messages(system, contents)
        tools = tool_specs(config.tools) if config.tools else None
        schema = config.response_schema
        fmt = schema.model_json_schema() if isinstance(schema, type) and issubclass(schema, BaseModel) else None
        estimate = int(sum(len(json.dumps(m, default=str)) for m in messages) / CHARS_PER_TOKEN)
        with self._lock:
            self.max_prompt_tokens = max(self.max_prompt_tokens, estimate)
        if estimate > NUM_CTX - 2048:
            print(f"[local] warning: prompt ~{estimate} tokens is near num_ctx {NUM_CTX}; Ollama truncates the start",
                  flush=True)
        options = dict(num_ctx=NUM_CTX)
        if config.temperature is not None:
            options["temperature"] = config.temperature
        response, parsed = None, None
        for attempt in range(2):  # one retry when structured output does not parse
            body = dict(model=model, messages=messages, options=options, keep_alive=KEEP_ALIVE, stream=False)
            if tools:
                body["tools"] = tools
            if fmt is not None:
                body["format"] = fmt
            if self._think is not None:
                body["think"] = self._think
            r = self._http.post("/api/chat", json=body)
            if r.status_code != 200:
                raise RuntimeError(f"ollama {r.status_code}: {r.text[:500]}")
            response = r.json()
            if fmt is None:
                break
            try:
                parsed = schema.model_validate_json(response["message"].get("content") or "")
                break
            except Exception:
                if attempt == 1:
                    raise
        message = response["message"]
        parts = []
        if message.get("content"):
            parts.append(types.Part.from_text(text=message["content"]))
        by_name = {t["function"]["name"]: t["function"] for t in tools or []}
        for call in message.get("tool_calls") or []:
            args = call["function"].get("arguments") or {}
            if isinstance(args, str):
                args = json.loads(args or "{}")
            args = coerce_args(args, by_name.get(call["function"]["name"]))
            parts.append(types.Part(function_call=types.FunctionCall(name=call["function"]["name"], args=args)))
        thinking_tokens = int(len(message.get("thinking") or "") / CHARS_PER_TOKEN)
        result = types.GenerateContentResponse(
            candidates=[types.Candidate(content=types.Content(role="model", parts=parts or [types.Part.from_text(text="")]))],
            usage_metadata=types.GenerateContentResponseUsageMetadata(
                prompt_token_count=response.get("prompt_eval_count") or 0, cached_content_token_count=0,
                candidates_token_count=max((response.get("eval_count") or 0) - thinking_tokens, 0),
                thoughts_token_count=thinking_tokens))
        if parsed is not None:
            result.parsed = parsed
        return result


class _Caches:
    def create(self, **kwargs):
        raise RuntimeError("context caching is not available on the local backend")

    def delete(self, **kwargs):
        pass


class OllamaClient:
    def __init__(self, host: str = OLLAMA_HOST, think=None):
        self.models = _Models(host, think)
        self.caches = _Caches()
