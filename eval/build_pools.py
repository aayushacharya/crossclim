"""
Build the candidate pools the benchmark anchors are sampled from.

Writes eval/output/pools.json. Every pool is the complete list of valid anchors
for one task family, so sampling from it (sample_and_gold.py, fixed seed) is not
cherry-picking. Run: cd eval && python build_pools.py [--refresh]
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

from common import (CLM_GRAPH, DEV_EXCLUDE, EVAL_DIR, GES_GRAPH, doi_core, lit, sparql, sparql_paged, today)

OUT = EVAL_DIR / "output"
OUT.mkdir(exist_ok=True)
CROSSWALK = EVAL_DIR.parent / "crosswalk" / "output" / "cf_gcmd_crosswalk.json"
BATCH = 80


def batched(items, n=BATCH):
    items = list(items)
    for i in range(0, len(items), n):
        yield items[i:i + n]


def doi_overlap(refresh):
    """Papers in both graphs: ClimatePub4KG DOI literal ↔ GES-DISC publication with USES_DATASET."""
    clm = sparql_paged(f"""SELECT ?doi ?title ?year WHERE {{ GRAPH <{CLM_GRAPH}> {{
  ?p a clm:Paper ; clm:doi ?doi ; clm:title ?title . OPTIONAL {{ ?p clm:publication_year ?year }} }} }}
ORDER BY ?doi""", page=400, refresh=refresh)
    ges = sparql_paged(f"""SELECT DISTINCT ?doi WHERE {{ GRAPH <{GES_GRAPH}> {{
  ?pub ges:USES_DATASET ?d ; bibo:doi ?doi }} }} ORDER BY ?doi""", page=800, refresh=refresh)
    ges_by_core = defaultdict(set)
    for (iri,) in ges:
        ges_by_core[doi_core(iri)].add(iri)
    papers = {}
    for doi, title, year in clm:
        core = doi_core(doi)
        if core in ges_by_core:
            papers[core] = dict(doi=doi, title=title, year=year, ges_doi_iris=sorted(ges_by_core[core]))
    print(f"ClimatePub4KG papers {len({doi_core(r[0]) for r in clm})}; GES-DISC pubs with USES_DATASET "
          f"{len(ges_by_core)}; overlap {len(papers)}")
    return papers, {doi_core(r[0]): r for r in clm}


def overlap_details(papers, refresh):
    """For each overlap paper: GES-DISC datasets used (+ their platforms) and ClimatePub4KG mentions."""
    for chunk in batched(papers):
        iris = " ".join(f"<{i}>" for c in chunk for i in papers[c]["ges_doi_iris"])
        rows = sparql(f"""SELECT ?pdoi ?dataset (GROUP_CONCAT(DISTINCT ?plat; separator="|") AS ?platforms) WHERE {{
  GRAPH <{GES_GRAPH}> {{ VALUES ?pdoi {{ {iris} }}
  ?pub bibo:doi ?pdoi ; ges:USES_DATASET ?d . ?d rdfs:label ?dataset .
  OPTIONAL {{ ?d ges:HAS_PLATFORM ?pl . ?pl rdfs:label ?plat }} }} }}
GROUP BY ?pdoi ?dataset""", refresh=refresh)
        for pdoi, dataset, platforms in rows:
            p = papers[doi_core(pdoi)]
            p.setdefault("datasets", {})[dataset] = sorted(x for x in (platforms or "").split("|") if x)
    for chunk in batched(papers, 15):
        values = " ".join(lit(papers[c]["doi"]) for c in chunk)
        rows = sparql(f"""SELECT ?doi ?type ?name WHERE {{ GRAPH <{CLM_GRAPH}> {{ VALUES ?doi {{ {values} }}
  ?p clm:doi ?doi ; clm:PAPER_MENTIONS ?e . VALUES ?t {{ clm:Source clm:Experiment clm:Variable clm:Instrument clm:Platform }}
  ?e a ?t ; clm:name ?name . BIND(STRAFTER(STR(?t), "#") AS ?type) }} }}""", refresh=refresh)
        for doi, kind, name in rows:
            papers[doi_core(doi)].setdefault("mentions", defaultdict(set))[kind].add(name)
    for p in papers.values():
        p["mentions"] = {k: sorted(v) for k, v in p.get("mentions", {}).items()}
        p.setdefault("datasets", {})
    return papers


def variable_pool():
    """CMIP variables with exactly one NVS-backed GCMD mapping (unambiguous), in the KG."""
    unambiguous, ambiguous = [], []
    for r in json.loads(CROSSWALK.read_text()):
        nvs = [m for m in r["mappings"] if any(s["source"] == "nvs" for s in m["sources"])]
        if not nvs or not r["variables"]:
            continue
        anchors = sorted({m["gesdisc_dataset_anchor_label"] for m in nvs})
        entry = dict(cf_standard_name=r["cf_standard_name"], long_name=(r["long_names"] or [None])[0],
                     variables=[v["name"] for v in r["variables"]], gcmd_paths=[m["gcmd_path"] for m in nvs],
                     gesdisc_keywords=anchors)
        (unambiguous if len(anchors) == 1 else ambiguous).append(entry)
    return unambiguous, ambiguous


def keyword_platform_counts(keywords, refresh):
    """Datasets per (GES-DISC keyword, platform)."""
    values = " ".join(lit(k) for k in sorted(keywords))
    rows = sparql_paged(f"""SELECT ?kw ?platform (COUNT(DISTINCT ?d) AS ?n) WHERE {{ GRAPH <{GES_GRAPH}> {{
  VALUES ?kw {{ {values} }} ?k a ges:ScienceKeyword ; rdfs:label ?kw .
  ?d ges:HAS_SCIENCEKEYWORD ?k ; ges:HAS_PLATFORM ?pl . ?pl rdfs:label ?platform }} }}
GROUP BY ?kw ?platform ORDER BY ?kw ?platform""", page=800, refresh=refresh)
    return [dict(keyword=k, platform=p, n=int(n)) for k, p, n in rows]


def place_pools(refresh):
    """Countries with a bounding box, split by whether any RCM COVERS_REGION them."""
    rows = sparql_paged(f"""SELECT ?name ?north ?south ?east ?west (COUNT(DISTINCT ?r) AS ?n_rcm) WHERE {{ GRAPH <{CLM_GRAPH}> {{
  ?c a clm:Country ; clm:name ?name ; clm:north ?north ; clm:south ?south ; clm:east ?east ; clm:west ?west .
  OPTIONAL {{ ?r clm:COVERS_REGION ?c ; a clm:RCM }} }} }}
GROUP BY ?name ?north ?south ?east ?west ORDER BY ?name""", page=300, refresh=refresh)
    countries = [dict(name=n, north=float(a), south=float(b), east=float(c), west=float(d), n_rcm=int(k))
                 for n, a, b, c, d, k in rows]
    shared = sparql_paged(f"""SELECT ?name (GROUP_CONCAT(DISTINCT ?type; separator="|") AS ?types) (COUNT(DISTINCT ?c) AS ?n) WHERE {{
  GRAPH <{CLM_GRAPH}> {{ VALUES ?t {{ clm:Country clm:Country_Subdivision clm:City clm:Continent clm:No_Country_Region }}
  ?c a ?t ; clm:name ?name . ?r clm:COVERS_REGION ?c . BIND(STRAFTER(STR(?t), "#") AS ?type) }} }}
GROUP BY ?name HAVING(COUNT(DISTINCT ?t) > 1) ORDER BY ?name""", page=300, refresh=refresh)
    return countries, [dict(name=n, types=t.split("|"), nodes=int(k)) for n, t, k in shared]


def esgf_paper_pool(refresh):
    """Papers that mention >= 2 Sources, >= 1 CMIP6 experiment and >= 1 Variable (family v anchors)."""
    rows = sparql_paged(f"""SELECT ?doi ?title (COUNT(DISTINCT ?s) AS ?ns) (COUNT(DISTINCT ?e) AS ?ne) (COUNT(DISTINCT ?v) AS ?nv) WHERE {{
  GRAPH <{CLM_GRAPH}> {{ ?p a clm:Paper ; clm:doi ?doi ; clm:title ?title ;
    clm:PAPER_MENTIONS ?s , ?e , ?v . ?s a clm:Source . ?e a clm:Experiment . ?v a clm:Variable }} }}
GROUP BY ?doi ?title HAVING(COUNT(DISTINCT ?s) >= 2) ORDER BY ?doi""", page=500, refresh=refresh)
    return [dict(doi=d, title=t, n_source=int(a), n_experiment=int(b), n_variable=int(c)) for d, t, a, b, c in rows]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--refresh", action="store_true", help="re-query live sources instead of the cache")
    args = ap.parse_args()

    papers, _ = doi_overlap(args.refresh)
    papers = overlap_details(papers, args.refresh)
    linked = {c: p for c, p in papers.items() if p["datasets"]}
    print(f"overlap papers with datasets resolved: {len(linked)}")

    unambiguous, ambiguous = variable_pool()
    kp = keyword_platform_counts({k for e in unambiguous for k in e["gesdisc_keywords"]}, args.refresh)
    countries, shared_places = place_pools(args.refresh)
    esgf_papers = esgf_paper_pool(args.refresh)

    pools = dict(
        built_at=today(), dev_exclude={k: sorted(v) for k, v in DEV_EXCLUDE.items()},
        overlap_papers=papers, variables=unambiguous, variables_ambiguous=ambiguous,
        keyword_platform_counts=kp, countries=countries, shared_place_names=shared_places,
        esgf_papers=esgf_papers,
    )
    path = OUT / "pools.json"
    path.write_text(json.dumps(pools, indent=1))
    print(f"variables {len(unambiguous)} (+{len(ambiguous)} ambiguous); keyword-platform pairs {len(kp)}; "
          f"countries {len(countries)} ({sum(c['n_rcm'] > 0 for c in countries)} with RCMs); "
          f"shared place names {len(shared_places)}; family-v papers {len(esgf_papers)} -> {path}")


if __name__ == "__main__":
    main()
