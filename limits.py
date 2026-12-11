"""
Rate limits and a Gemini spend cap for the public chatbot.

- Per-client rate limit: at most RATE_LIMIT_PER_MINUTE and RATE_LIMIT_PER_HOUR questions per client IP
  (sliding windows, in memory).
- Concurrency: at most MAX_CONCURRENT_CHATS answers run at once across all clients.
- Spend cap: every Gemini generate_content call is priced from its usage metadata, and the running totals for
  the current UTC day and month are kept in data/spend.json (so a restart does not reset them). Once the daily
  or monthly cap is reached, new questions are refused and any LLM call still in flight raises SpendCapReached.
  The estimate covers prompt, cached, output and thinking tokens at list prices; context-cache storage
  (the ontology caches, about 2 x 32k tokens per hour) is not included, so keep some margin under the real budget.

All limits are env vars (see .env.example); set a value to 0 to disable that limit.
"""

import json
import os
import threading
import time
from collections import deque
from datetime import datetime, timezone
from pathlib import Path

RATE_LIMIT_PER_MINUTE = int(os.getenv("RATE_LIMIT_PER_MINUTE", "3"))
RATE_LIMIT_PER_HOUR = int(os.getenv("RATE_LIMIT_PER_HOUR", "20"))
MAX_CONCURRENT_CHATS = int(os.getenv("MAX_CONCURRENT_CHATS", "4"))
MAX_QUESTION_CHARS = int(os.getenv("MAX_QUESTION_CHARS", "2000"))
SPEND_CAP_DAILY_USD = float(os.getenv("SPEND_CAP_DAILY_USD", "5"))
SPEND_CAP_MONTHLY_USD = float(os.getenv("SPEND_CAP_MONTHLY_USD", "50"))
# Behind a reverse proxy the socket peer is the proxy; take the client IP from its headers instead.
TRUST_PROXY_HEADERS = os.getenv("TRUST_PROXY_HEADERS", "true").lower() in ("1", "true", "yes")
SPEND_PATH = Path(os.getenv("SPEND_PATH", Path(__file__).resolve().parent / "data" / "spend.json"))

# USD per 1M tokens (output includes thinking), prompts <= 200k; same table as eval/score.py.
PRICES = {"gemini-2.5-flash": dict(input=0.30, cached=0.03, output=2.50),
          "gemini-3-flash-preview": dict(input=0.50, cached=0.05, output=3.00),
          "gemini-2.5-pro": dict(input=1.25, cached=0.31, output=10.00)}
# Unknown models are priced as Pro, so the cap errs on the safe side.
DEFAULT_PRICE = PRICES["gemini-2.5-pro"]


class SpendCapReached(RuntimeError):
    pass


# ---------------------------------------------------------------- rate limit

_hits: dict[str, deque] = {}
_hits_lock = threading.Lock()
_slots = threading.BoundedSemaphore(MAX_CONCURRENT_CHATS) if MAX_CONCURRENT_CHATS > 0 else None


def client_ip(request) -> str:
    if TRUST_PROXY_HEADERS:
        if real := request.headers.get("x-real-ip"):
            return real.strip()
        if forwarded := request.headers.get("x-forwarded-for"):
            # The proxy appends the address it saw, so the last entry is the one a client cannot forge.
            return forwarded.split(",")[-1].strip()
    return request.client.host if request.client else "unknown"


def check_rate(ip: str) -> str | None:
    """Record a question from ip; return a refusal message if it is over a limit."""
    now = time.time()
    with _hits_lock:
        hits = _hits.setdefault(ip, deque())
        while hits and hits[0] < now - 3600:
            hits.popleft()
        last_minute = sum(1 for t in hits if t >= now - 60)
        if RATE_LIMIT_PER_MINUTE and last_minute >= RATE_LIMIT_PER_MINUTE:
            return f"Rate limit: at most {RATE_LIMIT_PER_MINUTE} questions per minute. Please wait a moment."
        if RATE_LIMIT_PER_HOUR and len(hits) >= RATE_LIMIT_PER_HOUR:
            wait = int(hits[0] + 3600 - now) // 60 + 1
            return f"Rate limit: at most {RATE_LIMIT_PER_HOUR} questions per hour. Please try again in {wait} min."
        hits.append(now)
        if len(_hits) > 10000:  # forget idle clients
            for key in [k for k, v in _hits.items() if not v or v[-1] < now - 3600]:
                del _hits[key]
    return None


def acquire_slot() -> bool:
    return _slots is None or _slots.acquire(blocking=False)


def release_slot():
    if _slots is not None:
        _slots.release()


# ---------------------------------------------------------------- spend cap

_spend_lock = threading.Lock()


def _periods():
    now = datetime.now(timezone.utc)
    return now.strftime("%Y-%m-%d"), now.strftime("%Y-%m")


def _load() -> dict:
    day, month = _periods()
    try:
        data = json.loads(SPEND_PATH.read_text())
    except (OSError, ValueError):
        data = {}
    if data.get("day") != day:
        data.update(day=day, day_usd=0.0)
    if data.get("month") != month:
        data.update(month=month, month_usd=0.0)
    return data


def spend_status() -> dict:
    with _spend_lock:
        data = _load()
    return dict(day=data["day"], day_usd=round(data["day_usd"], 4), daily_cap_usd=SPEND_CAP_DAILY_USD,
                month=data["month"], month_usd=round(data["month_usd"], 4), monthly_cap_usd=SPEND_CAP_MONTHLY_USD)


def cap_message() -> str | None:
    s = spend_status()
    if SPEND_CAP_DAILY_USD and s["day_usd"] >= SPEND_CAP_DAILY_USD:
        return "The demo has reached its daily usage budget. Please try again tomorrow (UTC)."
    if SPEND_CAP_MONTHLY_USD and s["month_usd"] >= SPEND_CAP_MONTHLY_USD:
        return "The demo has reached its monthly usage budget. Please try again next month."
    return None


def record(model: str, usage) -> float:
    if usage is None:
        return 0.0
    price = PRICES.get(model, DEFAULT_PRICE)
    prompt = usage.prompt_token_count or 0
    cached = usage.cached_content_token_count or 0
    output = (usage.candidates_token_count or 0) + (usage.thoughts_token_count or 0)
    usd = ((prompt - cached) * price["input"] + cached * price["cached"] + output * price["output"]) / 1e6
    with _spend_lock:
        data = _load()
        data["day_usd"] += usd
        data["month_usd"] += usd
        SPEND_PATH.parent.mkdir(parents=True, exist_ok=True)
        tmp = SPEND_PATH.with_suffix(".tmp")
        tmp.write_text(json.dumps(data))
        tmp.replace(SPEND_PATH)
    return usd


def install(client):
    """Wrap client.models.generate_content so every call is checked against the cap and its cost recorded."""
    models = client.models
    if getattr(models.generate_content, "_spend_capped", False):
        return
    original = models.generate_content

    def capped(*args, **kwargs):
        if message := cap_message():
            raise SpendCapReached(message)
        response = original(*args, **kwargs)
        record(kwargs.get("model") or (args[0] if args else ""), getattr(response, "usage_metadata", None))
        return response

    capped._spend_capped = True
    models.generate_content = capped
