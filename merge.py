"""
Deterministic cross-source joins.

Tables from different sources are joined on canonical key columns, so the
merged view never depends on the LLM copying values between graphs.

Joins must be informative: when both tables repeat the same key value many
times (e.g. 80 MODIS datasets x 400 MODIS papers on instrument=MODIS) the join
is a cross product and is skipped. If one side repeats a key only a few times
(e.g. 2 crosswalk rows for PRECIPITATION), those rows are collapsed first.

Two lists of the same kind from one source (e.g. a platform's datasets and a
keyword's datasets) are intersected on their entity key instead, when the
intersection is non-empty and smaller than both lists.
"""

from tools import doi_core

JOIN_KEYS = {
    "paper_doi": doi_core,
    "instrument": lambda v: str(v).strip().lower(),
    "platform": lambda v: str(v).strip().lower(),
    "source_id": lambda v: str(v).strip().lower(),
    "rcm_name": lambda v: str(v).strip().lower(),
    "gesdisc_keyword": lambda v: str(v).strip().upper(),
    "dataset": lambda v: str(v).strip(),
}
MAX_MERGED = 3
INTERSECT_KEYS = ("dataset", "source_id", "rcm_name")
MAX_INTERSECTED = 2
MAX_ROWS = 500
COLLAPSE_MAX = 5


def _groups(t: dict, key: str) -> dict[str, list]:
    k, normalize = t["columns"].index(key), JOIN_KEYS[key]
    groups = {}
    for row in t["rows"]:
        if row[k] not in (None, ""):
            groups.setdefault(normalize(row[k]), []).append(row)
    return groups


def _collapse(rows: list[list]) -> list:
    """One row from several: distinct values per column joined with '; '."""
    merged = []
    for column in zip(*rows):
        values = list(dict.fromkeys(str(v) for v in column if v not in (None, "")))
        merged.append(values[0] if len(values) == 1 else "; ".join(values) or None)
    return merged


def _plan(a: dict, b: dict, key: str) -> dict | None:
    ga, gb = _groups(a, key), _groups(b, key)
    shared = set(ga) & set(gb)
    if not shared:
        return None
    if all(len(ga[k]) == 1 or len(gb[k]) == 1 for k in shared):
        return dict(key=key, shared=len(shared), collapse=None, groups=(ga, gb))
    for side, groups in sorted((("a", ga), ("b", gb)), key=lambda s: max(len(s[1][k]) for k in shared)):
        if max(len(groups[k]) for k in shared) <= COLLAPSE_MAX:
            return dict(key=key, shared=len(shared), collapse=side, groups=(ga, gb))
    return None


def _join(a: dict, b: dict, plan: dict) -> dict:
    key = plan["key"]
    ga, gb = plan["groups"]
    if plan["collapse"] == "a":
        ga = {k: [_collapse(rows)] for k, rows in ga.items()}
    if plan["collapse"] == "b":
        gb = {k: [_collapse(rows)] for k, rows in gb.items()}
    kb = b["columns"].index(key)
    b_columns = [c for i, c in enumerate(b["columns"]) if i != kb]
    renamed = [c if c not in a["columns"] else f"{c} ({b['source']})" for c in b_columns]

    rows, seen = [], set()
    for k, a_rows in ga.items():
        for row in a_rows:
            for match in gb.get(k, []):
                merged = list(row) + [v for i, v in enumerate(match) if i != kb]
                signature = tuple(map(str, merged))
                if signature not in seen:
                    seen.add(signature)
                    rows.append(merged)
    note = f"{a['title']} joined with {b['title']} on {key} ({plan['shared']} shared values)"
    if plan["collapse"]:
        note += f"; repeated rows of T{(a if plan['collapse'] == 'a' else b)['id']} collapsed per key"
    if len(rows) > MAX_ROWS:
        note += f"; first {MAX_ROWS} of {len(rows)} rows"
    return dict(title=f"T{a['id']} × T{b['id']} joined on {key}", source="merged",
                columns=a["columns"] + renamed, rows=rows[:MAX_ROWS], query=None, note=note,
                joined=[a["id"], b["id"]])


def auto_intersect(tables: list[dict]) -> list[dict]:
    """Intersect pairs of same-source tables listing the same kind of entity (rows of the smaller table are kept)."""
    out = []
    for i, a in enumerate(tables):
        for b in tables[i + 1:]:
            if a["source"] != b["source"] or a["source"] == "merged" or len(out) == MAX_INTERSECTED:
                continue
            for key in INTERSECT_KEYS:
                if key not in a["columns"] or key not in b["columns"]:
                    continue
                ga, gb = _groups(a, key), _groups(b, key)
                shared = set(ga) & set(gb)
                if not shared or len(shared) in (len(ga), len(gb)):
                    continue  # disjoint, or one list contains the other: nothing learned
                small, other = (a, b) if len(ga) <= len(gb) else (b, a)
                groups = ga if small is a else gb
                rows = [r for k in sorted(shared) for r in groups[k]]
                out.append(dict(title=f"T{a['id']} ∩ T{b['id']} on {key}", source="merged", columns=small["columns"],
                                rows=rows[:MAX_ROWS], query=None, joined=[a["id"], b["id"]],
                                note=f"{key} values in both {a['title']} ({len(ga)}) and {b['title']} ({len(gb)}): "
                                     f"{len(shared)} shared"))
                break
    return out


def auto_merge(tables: list[dict]) -> list[dict]:
    """Intersect same-source entity lists, then join pairs of tables from different sources that share key values."""
    intersected = auto_intersect(tables)
    candidates = []
    for i, a in enumerate(tables):
        for b in tables[i + 1:]:
            if a["source"] == b["source"] or "merged" in (a["source"], b["source"]):
                continue
            for key in JOIN_KEYS:
                if key in a["columns"] and key in b["columns"]:
                    plan = _plan(a, b, key)
                    if plan:
                        candidates.append((plan["shared"], a, b, plan))
    merged, used = list(intersected), set()
    for _, a, b, plan in sorted(candidates, key=lambda c: -c[0]):
        if (a["id"], b["id"]) in used:
            continue
        used.add((a["id"], b["id"]))
        result = _join(a, b, plan)
        if result["rows"]:
            merged.append(result)
        if len(merged) == MAX_MERGED + len(intersected):
            break
    return merged
