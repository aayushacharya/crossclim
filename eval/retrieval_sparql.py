"""
One readable SPARQL query per benchmark question that retrieves its gold answer from the FRINK federation.

The variable family stores its gold query already. The platform and paper families computed gold by joining the two
graphs in Python on the lower-cased bare DOI (build_pools.doi_overlap); here the same join is written as one
federated query. Families answered from ESGF (place, ESGF availability, most ambiguous/unanswerable items) have no
SPARQL for the answer itself: `retrieval_sparql` returns the KG step only (or None) and says so in `source`.

Run: cd eval && python retrieval_sparql.py   # checks every query against the gold
"""

import json

from common import CLM_GRAPH, EVAL_DIR, GES_GRAPH, lit, sparql

NOT_MODELS = ("MODIS", "TRMM", "CERES-EBAF")   # mentioned as Source in ClimatePub4KG but not models (sample_and_gold)
CORE = 'LCASE(REPLACE(STR({v}), "^https?://(dx\\\\.)?doi\\\\.org/", ""))'   # bare lower-case DOI


def _not_models():
    return "FILTER(?model NOT IN (" + ", ".join(lit(m) for m in NOT_MODELS) + "))"


def platform_query(labels):
    return f"""SELECT DISTINCT ?model WHERE {{
  GRAPH <{GES_GRAPH}> {{
    VALUES ?plat {{ {" ".join(lit(l) for l in labels)} }}
    ?pl rdfs:label ?plat . ?d ges:HAS_PLATFORM ?pl .
    ?pub ges:USES_DATASET ?d ; bibo:doi ?pdoi .
    BIND({CORE.format(v="?pdoi")} AS ?core) }}
  GRAPH <{CLM_GRAPH}> {{
    ?p a clm:Paper ; clm:doi ?doi ; clm:PAPER_MENTIONS ?s .
    ?s a clm:Source ; clm:name ?model .
    BIND({CORE.format(v="?doi")} AS ?core) }}
  {_not_models()}
}} ORDER BY ?model"""


def model_datasets_query(source_id):
    return f"""SELECT DISTINCT ?dataset WHERE {{
  GRAPH <{CLM_GRAPH}> {{
    ?s a clm:Source ; clm:name {lit(source_id)} .
    ?p a clm:Paper ; clm:PAPER_MENTIONS ?s ; clm:doi ?doi .
    BIND({CORE.format(v="?doi")} AS ?core) }}
  GRAPH <{GES_GRAPH}> {{
    ?pub bibo:doi ?pdoi ; ges:USES_DATASET ?d . ?d rdfs:label ?dataset .
    BIND({CORE.format(v="?pdoi")} AS ?core) }}
}} ORDER BY ?dataset"""


def paper_query(doi):
    core = lit(doi.split("doi.org/", 1)[-1].lower())
    return f"""SELECT DISTINCT ?kind ?name WHERE {{
  {{ GRAPH <{GES_GRAPH}> {{
      ?pub bibo:doi ?pdoi ; ges:USES_DATASET ?d . ?d rdfs:label ?name .
      FILTER({CORE.format(v="?pdoi")} = {core}) }}
    BIND("dataset" AS ?kind) }}
  UNION
  {{ GRAPH <{CLM_GRAPH}> {{
      ?p clm:doi {lit(doi)} ; clm:PAPER_MENTIONS ?s . ?s a clm:Source ; clm:name ?model . }}
    {_not_models()}
    BIND(?model AS ?name) BIND("source_id" AS ?kind) }}
}} ORDER BY ?kind ?name"""


def keyword_query(keyword):
    return f"""SELECT DISTINCT ?dataset WHERE {{ GRAPH <{GES_GRAPH}> {{
  ?k a ges:ScienceKeyword ; rdfs:label {lit(keyword)} .
  ?d ges:HAS_SCIENCEKEYWORD ?k ; rdfs:label ?dataset }} }} ORDER BY ?dataset"""


def retrieval_sparql(it):
    """(sparql or None, source): source says where the answer comes from."""
    fam, a, q = it["family"], it["anchor"], it["gold_query"]
    if fam == "variable_nasa":
        return q, "SPARQL (GES-DISC KG; keyword from the CF->GCMD crosswalk)"
    if fam == "platform_papers_models":
        return platform_query(a["platform_labels"]), "SPARQL (GES-DISC KG joined to ClimatePub4KG on DOI)"
    if fam == "paper_nasa_usage":
        if "doi" in a:
            return paper_query(a["doi"]), "SPARQL (ClimatePub4KG and GES-DISC KG, by DOI)"
        return model_datasets_query(a["source_id"]), "SPARQL (ClimatePub4KG joined to GES-DISC KG on DOI)"
    if fam == "esgf_availability":
        return ("# KG step only: models the paper discusses. Which of them have the data is checked on ESGF.\n"
                + q["climate"]), "SPARQL (models in the paper) + ESGF esg-search (availability)"
    if fam == "place_rcm_cordex":
        return None, "ESGF esg-search (CORDEX domains covering the place)"
    if it["id"] in ("amb01", "amb02"):
        kws = list(it["readings"])
        return ("\n\n".join(f"# Reading {n}: keyword {kw}\n{keyword_query(kw)}" for n, kw in enumerate(kws, 1)),
                "SPARQL, one query per reading (GES-DISC KG)")
    if it["id"] == "unans02":
        return paper_query(a["doi"]) + "\n# Expected: no dataset rows (GES-DISC records no use)", \
            "SPARQL (ClimatePub4KG and GES-DISC KG, by DOI)"
    if it["id"] == "unans03":
        variants = " ".join(lit(v) for v in sorted({a["entity"], a["entity"].upper(), a["entity"].lower()}))
        return (f"""# Expected: no rows (the mission is in neither graph)
SELECT ?graph ?e WHERE {{
  VALUES ?n {{ {variants} }}
  {{ GRAPH <{CLM_GRAPH}> {{ ?e clm:name ?n }} BIND("ClimatePub4KG" AS ?graph) }}
  UNION
  {{ GRAPH <{GES_GRAPH}> {{ ?e rdfs:label ?n }} BIND("GES-DISC" AS ?graph) }}
}}"""), "SPARQL (label lookup in both graphs)"
    if "esgf" in (it.get("sources") or []):
        return None, "ESGF esg-search"
    return None, "None (not answerable from the sources)"


def expected(it):
    """Gold as the query returns it, for checking."""
    if it["family"] == "paper_nasa_usage" and it["answer_key"] == "typed":
        return {tuple(g.split(":", 1)) for g in it["gold"]}
    if it["family"] == "esgf_availability":
        return set(it["anchor"]["paper_sources"])
    if it["id"] in ("amb01", "amb02"):
        return {d for r in it["readings"].values() for d in r["gold"]}
    if it["gold"]:
        return set(it["gold"])
    return set()


def main():
    items = [json.loads(l) for l in open(EVAL_DIR / "output" / "benchmark_draft.jsonl")]
    bad = 0
    for it in items:
        q, source = retrieval_sparql(it)
        if q is None:
            continue
        rows = []
        for part in q.split("\n\n"):
            body = "\n".join(l for l in part.splitlines() if not l.startswith("#"))
            rows += sparql(body)
        if it["family"] == "esgf_availability":
            got = {r[1] for r in rows if r[0] == "Source"}
        elif it["family"] == "paper_nasa_usage" and it["answer_key"] == "typed" or it["id"] == "unans02":
            got = {tuple(r) for r in rows}
        elif it["id"] == "unans03":
            got = {tuple(r) for r in rows}
        else:
            got = {r[0] for r in rows}
        want = expected(it)
        if it["id"] == "unans02":
            want = {r for r in got if r[0] == "source_id"}   # models may be listed; no datasets
        ok = got == want if it["id"] not in ("amb01", "amb02") else want <= got
        bad += not ok
        print(f"{it['id']:8} {'OK ' if ok else 'BAD'} got {len(got):3d} want {len(want):3d}"
              + ("" if ok else f"  missing {sorted(want - got)[:5]} extra {sorted(got - want)[:5]}"))
    print(f"{bad} mismatches")


if __name__ == "__main__":
    main()
