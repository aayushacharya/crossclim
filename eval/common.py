"""
Shared helpers for building the end-to-end benchmark gold answers.

Gold answers are computed with hand-written SPARQL and esg-search queries, not
with the chatbot's agent tools (tools.py), so the gold does not inherit the
system's own retrieval heuristics. Only the transport clients are reused.

Every SPARQL result is cached under eval/cache/ keyed by the query text, so
re-running a script is cheap. Pass refresh=True (or delete the cache) to
re-query the live sources, e.g. for the drift check before and after the runs.
"""

import datetime
import hashlib
import json
import sys
from pathlib import Path

import httpx

EVAL_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(EVAL_DIR.parent))

from okn_client import OKNClient  # noqa: E402

CACHE_DIR = EVAL_DIR / "cache"
CACHE_DIR.mkdir(exist_ok=True)

CLM_GRAPH = "https://purl.org/okn/frink/kg/climatemodelskg"
GES_GRAPH = "https://purl.org/okn/frink/kg/nasa-gesdisc-kg"
PREFIXES = """PREFIX clm: <https://climatepub4kg.github.io/ontology#>
PREFIX ges: <https://purl.org/okn/frink/kg/nasa-gesdisc/schema/>
PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>
PREFIX dct: <http://purl.org/dc/terms/>
PREFIX bibo: <http://purl.org/ontology/bibo/>
"""
PAGE = 600  # rows per page; the MCP server caps replies at ~40k characters

SEED = 2027
# Entities used in the demo examples, planner prompt, or during development: never sampled.
DEV_EXCLUDE = {
    "variable": {"pr", "tos", "tas"},
    "place": {"Nepal"},
    "platform": {"TRMM", "GPM", "Aqua", "Terra"},
    "instrument": {"TRMM", "GPM", "MODIS", "AIRS"},
}

okn = OKNClient()


class Truncated(RuntimeError):
    pass


def today() -> str:
    return datetime.date.today().isoformat()


def _cache_path(kind: str, key: str) -> Path:
    return CACHE_DIR / f"{kind}_{hashlib.sha1(key.encode()).hexdigest()[:16]}.json"


def sparql(query: str, refresh: bool = False) -> list[list]:
    """Rows of a SPARQL SELECT (PREFIXES added). Fails loudly if the reply was truncated."""
    full = PREFIXES + query
    path = _cache_path("sparql", full)
    if path.exists() and not refresh:
        return json.loads(path.read_text())["rows"]
    data = json.loads(okn.call_tool("sparql_query", {"query": full, "compact": True}))
    if "columns" not in data:
        raise RuntimeError(str(data)[:1500])
    if data.get("truncated"):
        raise Truncated(f"truncated reply ({data.get('returned')} of {data.get('count')} rows); page the query")
    rows = data.get("data", [])
    path.write_text(json.dumps(dict(query=full, rows=rows, retrieved_at=today())))
    return rows


def sparql_paged(query_without_limit: str, page: int = PAGE, refresh: bool = False) -> list[list]:
    """All rows of a query that has an ORDER BY, fetched with LIMIT/OFFSET pages."""
    rows, offset = [], 0
    while True:
        try:
            batch = sparql(f"{query_without_limit}\nLIMIT {page} OFFSET {offset}", refresh=refresh)
        except Truncated:
            page //= 2
            continue
        rows += batch
        if len(batch) < page:
            return rows
        offset += page


def lit(value) -> str:
    return json.dumps(str(value))


def doi_core(doi: str) -> str:
    import re
    return re.sub(r"^(https?://)?(dx\.)?doi\.org/", "", str(doi).strip(), flags=re.I).strip().lower()


# ─── ESGF ────────────────────────────────────────────────────────────────────

# As of 2026-11-30 CEDA's esg-search returns 404 and DKRZ times out. NCI still serves the classic API with
# replicas (70 CMIP6 models for pr/historical; CORDEX by domain and rcm_name). The ORNL bridge is a CMIP6-only
# fallback: it rejects the CORDEX facets domain and rcm_name.
ESGF_GOLD_NODES = ["https://esgf.nci.org.au/esg-search/search", "https://esgf-node.ornl.gov/esgf-1-5-bridge"]


def esgf_facet_counts(facets: dict[str, str], count_facet: str, refresh: bool = False) -> dict:
    """{value: dataset records} of `count_facet` over latest datasets matching single-valued `facets`.

    Single-valued facets only, because the bridge keeps just the last value of a repeated facet.
    Returns dict(counts, url, index_node, retrieved_at).
    """
    key = json.dumps([facets, count_facet], sort_keys=True)
    path = _cache_path("esgf", key)
    if path.exists() and not refresh:
        return json.loads(path.read_text())
    errors = []
    for node in ESGF_GOLD_NODES:
        params = [("type", "Dataset"), ("latest", "true"), ("format", "application/solr+json"), ("limit", "0"),
                  ("facets", count_facet)] + [(k, v) for k, v in facets.items() if v]
        try:
            r = httpx.get(node, params=params, timeout=240)
            r.raise_for_status()
            values = r.json()["facet_counts"]["facet_fields"].get(count_facet, [])
        except Exception as exc:  # try the next node
            errors.append(f"{node}: {type(exc).__name__}: {str(exc)[:200]}")
            continue
        out = dict(counts=dict(zip(values[::2], values[1::2])), url=str(r.url), index_node=node, retrieved_at=today())
        path.write_text(json.dumps(out))
        return out
    raise RuntimeError("ESGF failed: " + "; ".join(errors))
