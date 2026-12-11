"""
Gemini context caches holding the ClimatePub4KG ontology (ontology.ttl).

The agents that plan or query ClimatePub4KG (planner, climate) see the full
ontology, so they know every class and relation (e.g. RCM -COVERS_REGION->
Country) instead of only what the tool docstrings mention.

A cache fixes the system instruction and tool declarations along with its
contents, and requests that use it cannot set their own. So there is one cache
per role, keyed by role name. Caches are created when the server starts, and
recreated on the next request after they expire (or are about to expire).

If caching fails (API error, model without caching), the role falls back to
sending the ontology inline in its system instruction.
"""

import datetime as dt
import os
import threading
from pathlib import Path

import httpx
from google.genai import errors, types

SCRIPT_DIR = Path(__file__).resolve().parent
ONTOLOGY_URL = os.getenv("ONTOLOGY_URL", "https://climatepub4kg.github.io/ontology/ontology.ttl")
ONTOLOGY_PATH = SCRIPT_DIR / "data" / "ontology.ttl"
CACHE_TTL_SECONDS = int(os.getenv("ONTOLOGY_CACHE_TTL", "3600"))
# Recreate a cache this long before it expires, so it cannot expire mid-answer.
REFRESH_MARGIN = dt.timedelta(minutes=5)


def load_ontology() -> str:
    """The published ontology.ttl; the local copy is refreshed from it, and used when it cannot be fetched."""
    try:
        response = httpx.get(ONTOLOGY_URL, timeout=30, follow_redirects=True)
        response.raise_for_status()
        text = response.text
        if text.strip() and text != (ONTOLOGY_PATH.read_text() if ONTOLOGY_PATH.exists() else None):
            ONTOLOGY_PATH.parent.mkdir(exist_ok=True)
            ONTOLOGY_PATH.write_text(text)
        return text
    except Exception as exc:
        if not ONTOLOGY_PATH.exists():
            raise RuntimeError(f"cannot fetch {ONTOLOGY_URL} and no local copy at {ONTOLOGY_PATH}") from exc
        print(f"[ontology] fetch failed ({type(exc).__name__}); using {ONTOLOGY_PATH}", flush=True)
        return ONTOLOGY_PATH.read_text()


def ontology_message(ontology: str) -> str:
    return ("ClimatePub4KG ontology (OWL, Turtle). Classes are clm:<Class>, relations and properties "
            "clm:<name>, with clm: = https://climatepub4kg.github.io/ontology#. rdfs:domain/rdfs:range give "
            "which classes each relation connects.\n\n" + ontology)


class OntologyCache:
    def __init__(self, get_client, model: str):
        self._client = get_client
        self.model = model
        self._roles: dict[str, dict] = {}   # role -> dict(system_instruction, tools)
        self._caches: dict[str, types.CachedContent] = {}
        self._failed: set[str] = set()
        self._ontology: str | None = None
        self._lock = threading.Lock()

    def register(self, role: str, system_instruction: str, tools: list | None = None) -> None:
        """Declare a role whose calls should carry the ontology. `tools` are Python callables."""
        self._roles[role] = dict(system_instruction=system_instruction, tools=tools)

    @property
    def ontology(self) -> str:
        if self._ontology is None:
            self._ontology = load_ontology()
        return self._ontology

    def _tool_declarations(self, tools: list | None) -> list[types.Tool] | None:
        if not tools:
            return None
        return [types.Tool(function_declarations=[
            types.FunctionDeclaration.from_callable(client=self._client()._api_client, callable=f) for f in tools])]

    def _create(self, role: str) -> types.CachedContent:
        spec = self._roles[role]
        cache = self._client().caches.create(model=self.model, config=types.CreateCachedContentConfig(
            display_name=f"climatepub4kg-ontology-{role}",
            system_instruction=spec["system_instruction"],
            tools=self._tool_declarations(spec["tools"]),
            contents=[types.Content(role="user", parts=[types.Part.from_text(text=ontology_message(self.ontology))])],
            ttl=f"{CACHE_TTL_SECONDS}s"))
        tokens = cache.usage_metadata.total_token_count if cache.usage_metadata else "?"
        print(f"[ontology] cache for {role}: {cache.name}, {tokens} tokens, expires {cache.expire_time}", flush=True)
        return cache

    def _fresh(self, cache: types.CachedContent | None) -> bool:
        return (cache is not None and cache.expire_time is not None
                and cache.expire_time - dt.datetime.now(dt.timezone.utc) > REFRESH_MARGIN)

    def cache_name(self, role: str) -> str | None:
        """Name of a live cache for `role`, creating it if missing or (about to be) expired; None if caching failed."""
        with self._lock:
            if role in self._failed:
                return None
            old = self._caches.get(role)
            if not self._fresh(old):
                if old is not None:  # about to expire: delete it so it stops billing storage
                    try:
                        self._client().caches.delete(name=old.name)
                    except Exception:
                        pass
                try:
                    self._caches[role] = self._create(role)
                except Exception as exc:
                    print(f"[ontology] caching failed for {role} ({type(exc).__name__}: {str(exc)[:300]}); "
                          "sending the ontology inline instead", flush=True)
                    self._failed.add(role)
                    self._caches.pop(role, None)
                    return None
            return self._caches[role].name

    def invalidate(self, role: str, name: str | None) -> None:
        """Forget `role`'s cache if it is still `name` (another request may already have replaced it)."""
        with self._lock:
            if role in self._caches and self._caches[role].name == name:
                del self._caches[role]

    def warm(self) -> None:
        """Create every role's cache (called at server start)."""
        for role in self._roles:
            self.cache_name(role)

    def status(self) -> dict:
        """Per role: the live cache and its expiry, 'inline' if caching failed, or 'none' before first use."""
        with self._lock:
            return {role: ("inline" if role in self._failed else
                           dict(name=self._caches[role].name, expires=str(self._caches[role].expire_time))
                           if role in self._caches else "none") for role in self._roles}

    def close(self) -> None:
        """Delete live caches, so they do not bill storage after the server stops."""
        with self._lock:
            for cache in self._caches.values():
                try:
                    self._client().caches.delete(name=cache.name)
                except Exception:
                    pass
            self._caches.clear()

    def config(self, role: str, **kwargs) -> types.GenerateContentConfig:
        """Generation config for `role`: its cache, or the ontology inline when caching is unavailable."""
        name = self.cache_name(role)
        if name:
            return types.GenerateContentConfig(cached_content=name, **kwargs)
        spec = self._roles[role]
        return types.GenerateContentConfig(
            system_instruction=spec["system_instruction"] + "\n\n" + ontology_message(self.ontology),
            tools=spec["tools"], **kwargs)

    def generate(self, role: str, contents, **kwargs):
        """generate_content for `role`; if the cache vanished (expired or deleted early), recreate it once and retry."""
        config = self.config(role, **kwargs)
        try:
            return self._client().models.generate_content(model=self.model, contents=contents, config=config)
        except errors.ClientError as exc:
            if role in self._failed or not (exc.code in (403, 404) or "cache" in str(exc).lower()):
                raise
            print(f"[ontology] cache for {role} rejected ({exc.code}); recreating", flush=True)
            self.invalidate(role, config.cached_content)
            return self._client().models.generate_content(model=self.model, contents=contents,
                                                          config=self.config(role, **kwargs))
