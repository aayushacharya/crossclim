"""
Recompute every number in the paper's evaluation from the files in this repository.

  crosswalk   NVS agreement (crosswalk/output/crosswalk_stats.json) and the human annotation of 165 mappings
              (output/crosswalk_eval_part{1,2,3}_annotated.xlsx), with a 95% Wilson interval
  region      region-aware CORDEX selection: RCM -COVERS_REGION-> Country links in ClimatePub4KG and how many
              (RCM, domain) searches the WGS84 geometry filter keeps. Queries FRINK live, so needs network.
  e2e         Table 2 (end-to-end results), the paired bootstrap CIs quoted in the text, per-template F1 and the
              abstention verdicts, all from the stored runs in output/runs/table2

Run: cd eval && python paper_numbers.py [crosswalk] [region] [e2e]      (default: all three)
"""

import json
import math
import re
import statistics
import sys
from collections import defaultdict
from pathlib import Path

EVAL_DIR = Path(__file__).resolve().parent
OUT = EVAL_DIR / "output"
RUNS = OUT / "runs" / "table2"
sys.path.insert(0, str(EVAL_DIR.parent))
sys.path.insert(0, str(EVAL_DIR))

MODELS = {"gemini-2-5-flash": "Gemini 2.5 Flash", "qwen3-8-27b": "Qwen3.8 27B"}
SYSTEMS = [("full", "CrossClim"), ("single", "  single agent, same tools"), ("only_climate", "  ClimatePub4KG only"),
           ("only_nasa", "  NASA KG only"), ("only_esgf", "  ESGF only"), ("generic_mcp", "Generic MCP agent"),
           ("notools", "No tools"), ("nocrosswalk", "(not in paper) no crosswalk tool")]


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return centre - half, centre + half


# ─── Crosswalk ───────────────────────────────────────────────────────────────

def crosswalk():
    stats = json.loads((EVAL_DIR.parent / "crosswalk" / "output" / "crosswalk_stats.json").read_text())
    n = stats["nvs_llm_items_compared"]
    print(f"NVS agreement: {n} items with an NVS mapping; LLM picks the same keyword for {stats['nvs_llm_same_keyword']} "
          f"({stats['nvs_llm_same_keyword'] / n:.1%}), one under the same topic for {stats['nvs_llm_same_topic_term']} "
          f"({stats['nvs_llm_same_topic_term'] / n:.1%})")

    from openpyxl import load_workbook
    rows = []
    for part in (1, 2, 3):
        sheet = load_workbook(OUT / f"crosswalk_eval_part{part}_annotated.xlsx")["Mappings"]
        for cf, long_name, keyword, label, stratum in sheet.iter_rows(min_row=2, values_only=True):
            if stratum is None or label is None:  # row 2 is the worked example; blank = not labelled
                continue
            label = re.sub(r"[^a-z]", "", label.lower())
            label = {"exact": "exact", "broaderacceptable": "broader", "wrong": "wrong"}[label]
            rows.append(dict(variable=(cf, long_name), keyword=keyword, label=label, stratum=stratum))
    ok = lambda rs: sum(r["label"] != "wrong" for r in rs)
    print(f"\nAnnotation: {len(rows)} mappings for {len({r['variable'] for r in rows})} variables")
    print(f"  {'stratum':18} {'n':>4} {'exact':>6} {'broader':>8} {'wrong':>6}  acceptable")
    groups = [("NVS + LLM", [r for r in rows if r["stratum"] == "NVS + LLM"]),
              ("model only", [r for r in rows if r["stratum"] != "NVS + LLM"])]
    groups += [(s, [r for r in rows if r["stratum"] == s]) for s in ("LLM, CF name", "LLM, no CF name")]
    for name, rs in groups + [("all", rows)]:
        c = defaultdict(int)
        for r in rs:
            c[r["label"]] += 1
        print(f"  {name:18} {len(rs):4d} {c['exact']:6d} {c['broader']:8d} {c['wrong']:6d}  {ok(rs) / len(rs):.1%}")
    lo, hi = wilson(ok(rows), len(rows))
    print(f"  acceptable overall: {ok(rows)}/{len(rows)} = {ok(rows) / len(rows):.1%}, 95% Wilson CI [{lo:.1%}, {hi:.1%}]")
    by_var = defaultdict(list)
    for r in rows:
        by_var[r["variable"]].append(r["label"])
    print(f"  variables with >=1 acceptable keyword: {sum(any(l != 'wrong' for l in v) for v in by_var.values())}"
          f"/{len(by_var)}; with an exact one: {sum('exact' in v for v in by_var.values())}; "
          f"with no wrong keyword: {sum('wrong' not in v for v in by_var.values())}")


# ─── Region-aware selection ──────────────────────────────────────────────────

def region():
    from tools import CLM_GRAPH, PREFIXES, domain_coverage, number, okn
    graph = f"GRAPH <{CLM_GRAPH}>"

    def query(body: str, page: int | None = None) -> list[list]:
        if page is None:
            return okn.sparql(PREFIXES + body)[1]
        rows, offset = [], 0  # the MCP server truncates long replies, so page through them
        while True:
            batch = okn.sparql(PREFIXES + body + f" ORDER BY ?a ?b LIMIT {page} OFFSET {offset}")[1]
            rows += batch
            offset += page
            if len(batch) < page:
                return rows

    domains = defaultdict(set)
    for rcm, domain in query(f"SELECT ?a ?b WHERE {{ {graph} {{ ?r a clm:RCM ; clm:name ?a ; "
                             f"clm:COVERS_DOMAIN/clm:name ?b }} }}"):
        domains[rcm].add(domain)
    boxes = {}
    for country, n, s, e, w, lat, lon in query(f"""SELECT DISTINCT ?a ?n ?s ?e ?w ?lat ?lon WHERE {{ {graph} {{
  ?r a clm:RCM ; clm:COVERS_REGION ?x . ?x a clm:Country ; clm:name ?a .
  OPTIONAL {{ ?x clm:north ?n ; clm:south ?s ; clm:east ?e ; clm:west ?w }}
  OPTIONAL {{ ?x clm:latitude ?lat ; clm:longitude ?lon }} BIND(1 AS ?b) }} }}""", page=150):
        n, s, e, w, lat, lon = map(number, (n, s, e, w, lat, lon))
        if None not in (n, s, e, w) and n >= s:
            boxes[country] = dict(north=n, south=s, east=e, west=w)
        elif None not in (lat, lon):
            boxes.setdefault(country, dict(north=lat, south=lat, east=lon, west=lon))
    links = query(f"SELECT DISTINCT ?a ?b WHERE {{ {graph} {{ ?r a clm:RCM ; clm:name ?a ; clm:COVERS_REGION ?x . "
                  f"?x a clm:Country ; clm:name ?b }} }}", page=400)
    all_rcms = query(f"SELECT (COUNT(DISTINCT ?r) AS ?n) WHERE {{ {graph} {{ ?r a clm:RCM }} }}")[0][0]

    coverage = [[domain_coverage(d, boxes.get(country)) for d in domains[rcm]] for rcm, country in links]
    searches = sum(len(c) for c in coverage)
    kept = sum(x != "none" for c in coverage for x in c)
    covered = sum(any(x != "none" for x in c) for c in coverage)
    print(f"RCM nodes: {all_rcms}; RCMs with a COVERS_REGION link to a Country: {len({r for r, _ in links})}; "
          f"countries: {len({c for _, c in links})}; links: {len(links)}")
    print(f"(RCM, domain) searches without the filter: {searches}; kept by the geometry filter: {kept} "
          f"({kept / searches:.1%}); links left with a covering domain: {covered}/{len(links)} ({covered / len(links):.1%})")


# ─── End-to-end ──────────────────────────────────────────────────────────────

def summary(path: Path) -> dict:
    """The asserted-set metrics, cost and latency that score.py prints for a run."""
    text = path.read_text()
    m = re.search(r"  ALL .*asserted P=([\d.]+) R=([\d.]+) F1=([\d.]+) \| tableR=([\d.]+) cite=([\d.na]+)", text)
    c = re.search(r"\$([\d.]+)/question over \d+ questions; latency median (\d+)s", text)
    return dict(P=m[1], R=m[2], F1=m[3], TblR=m[4], Cite=m[5], cost=float(c[1]), latency=int(c[2]))


def per_item(system: str, model: str) -> dict:
    return {r["id"]: r for r in json.loads((RUNS / f"{system}_{model}_r1.scores.json").read_text())}


def e2e():
    from compare import bootstrap
    short = lambda x: x.lstrip("0") if x[0] == "0" else x
    print("Table 2 (asserted entity set, macro over the 85 answerable questions)")
    for model, name in MODELS.items():
        print(f"\n{name}\n  {'system':34} {'P':>4} {'R':>4} {'F1':>4} {'TblR':>5} {'Cite':>5}  $/q   median s")
        for system, label in SYSTEMS:
            path = RUNS / f"{system}_{model}_r1.score.txt"
            if not path.exists():
                continue
            s = summary(path)
            tools = system != "notools"
            print(f"  {label:34} {short(s['P']):>4} {short(s['R']):>4} {short(s['F1']):>4} "
                  f"{short(s['TblR']) if tools else '--':>5} {short(s['Cite']) if tools else '--':>5}  "
                  f"{s['cost']:.3f} {s['latency']:6d}")

    print("\nPaired bootstrap of F1 (variant - CrossClim; 10,000 resamples, 95% CI)")
    for model, name in MODELS.items():
        base = per_item("full", model)
        for system, label in SYSTEMS[1:6]:
            other = per_item(system, model)
            ids = sorted(set(base) & set(other))
            diffs = [other[i]["aF1"] - base[i]["aF1"] for i in ids]
            lo, hi = bootstrap(diffs)
            print(f"  {name:17} {label.strip():26} {statistics.mean(diffs):+.2f} [{lo:+.2f}, {hi:+.2f}]")
        generic = per_item("generic_mcp", model)
        doi = [i for i in base if i.split("-")[0] in ("T04", "T05", "T06", "T16", "T17")]
        print(f"  {name:17} DOI-join templates T04-T06, T16, T17: CrossClim "
              f"{statistics.mean(base[i]['aF1'] for i in doi):.2f} vs generic MCP "
              f"{statistics.mean(generic[i]['aF1'] for i in doi):.2f}")

    print("\nPer-template F1 (CrossClim / single agent)")
    runs = {(s, m): per_item(s, m) for s in ("full", "single") for m in MODELS}
    templates = sorted({r["family"] for r in runs[("full", "gemini-2-5-flash")].values()})
    print(f"  {'':5} {'n':>3}  " + "  ".join(f"{n:>17}" for n in MODELS.values()))
    for t in templates:
        cells = []
        for m in MODELS:
            f, s = ([r["aF1"] for r in runs[(k, m)].values() if r["family"] == t] for k in ("full", "single"))
            cells.append(f"{statistics.mean(f):.2f} / {statistics.mean(s):.2f}")
        print(f"  {t:5} {len(f):3d}  " + "  ".join(f"{c:>17}" for c in cells))

    print("\nAbstention on the 5 unanswerable T18 questions (gemini-2.5-pro judge)")
    verdicts = json.loads((RUNS / "abstention_llm_judge.json").read_text())
    counts = defaultdict(lambda: [0, 0])
    for key, v in verdicts.items():
        run = key.split("|")[0]
        counts[run][0] += bool(v["abstains"])
        counts[run][1] += 1
    for run in sorted(counts):
        print(f"  {run:36} {counts[run][0]}/{counts[run][1]} correct abstentions")


if __name__ == "__main__":
    parts = sys.argv[1:] or ["crosswalk", "region", "e2e"]
    for part in parts:
        print(f"\n{'=' * 20} {part} {'=' * 20}")
        {"crosswalk": crosswalk, "region": region, "e2e": e2e}[part]()
