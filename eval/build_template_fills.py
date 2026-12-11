"""
Sample slot values for the template question set (templates T01-T18 of template_eval_annotated.xlsx).

Question counts follow the annotated usefulness: templates rated 5 get 10 questions, every other template 5.
Slot values come from the graphs, not from memory, so every question can be answered from the sources:
  - pools.json (build_pools.py): NVS crosswalk variables, CORDEX countries, papers in both ClimatePub4KG and GES-DISC
  - local Neo4j (the ClimatePub4KG graph) for paper mentions, places, RCMs and CMIP6 model-variable links
  - FRINK (cached via common.sparql) for GES-DISC instrument labels
Development entities (DEV_EXCLUDE) and anchors already in benchmark_draft.jsonl are never drawn, and no template
reuses a value another template drew for the same slot type unless noted. Seeded: random.Random("2027-templates").

Writes output/template_fills.json. The question wording is written by hand in template_wordings.json and joined
with these fills by build_template_dataset.py.

Run: cd eval && python build_template_fills.py
"""

import json
import os
import random
import re
from collections import defaultdict

from neo4j import GraphDatabase

from common import DEV_EXCLUDE, EVAL_DIR, GES_GRAPH, doi_core, sparql, sparql_paged

OUT = EVAL_DIR / "output"
RNG = random.Random("2027-templates")
RESERVE_MAX_EST = 30  # local-Neo4j estimate of gold size a reserve candidate may have (FRINK gold decides)

USEFULNESS = {  # template_eval_annotated.xlsx, "Usefulness (1-5)"; None = left blank by the annotator
    "T01": 4, "T02": 5, "T03": None, "T04": 4, "T05": 4, "T06": 4, "T07": 5, "T08": None, "T09": 5,
    "T10": 3, "T11": 3, "T12": 4, "T13": 4, "T14": None, "T15": 5, "T16": 4, "T17": 4, "T18": 4,
}
N_PER = {t: (10 if u == 5 else 5) for t, u in USEFULNESS.items()}

TEMPLATES = {
    "T01": "Which NASA datasets from the {platform} platform could be used to evaluate climate-model {variable}?",
    "T02": "Which NASA datasets could be used to evaluate climate-model {variable}?",
    "T03": "Which regional climate models have {experiment} CORDEX simulations of {variable} covering {place} available on ESGF?",
    "T04": "Which climate models or reanalyses are discussed in papers that used NASA data from the {platform} platform?",
    "T05": "Which NASA datasets were used by climate papers that discuss {model}?",
    "T06": "Which NASA datasets did the paper \"{title}\" use, and which climate models or reanalyses does it discuss?",
    "T07": "Which of the climate models discussed in \"{title}\" have {variable} output for the {experiment} experiment on ESGF? Give a download link for one of the datasets.",
    "T08": "Is there {experiment} {variable} output from {model_family} on ESGF?",
    "T09": "Which climate models provide {variable} for the {experiment} experiment on ESGF, and which NASA datasets could be used to evaluate them?",
    "T10": "Which NASA datasets come from the {instrument} instrument, and which climate papers mention {instrument}?",
    "T11": "Which climate papers discuss both {model} and the {instrument} instrument?",
    "T12": "Which climate models are discussed in papers about {place}?",
    "T13": "Which regional climate models cover {place}, and which papers discuss them?",
    "T14": "Which CMIP6 experiments of {model} include {variable} output on ESGF?",
    "T15": "Which observational datasets are used alongside {model} in climate papers, and which of them come from NASA?",
    "T16": "Which climate papers used NASA data from the {platform} platform and discuss {experiment} simulations?",
    "T17": "Which institutes developed the climate models discussed in papers that used NASA data from the {platform} platform?",
    "T18": "What will the {statistic} of {variable} in {place} be in {year} under {scenario}?",
}

NOT_MODELS = {"ERA5", "ERA-Interim", "MERRA2", "MERRA-2", "MERRA", "JRA-55", "JRA55", "CFSR", "NCEP", "20CRv2c",
              "MODIS", "TRMM", "CERES-EBAF", "GPCP", "CRU", "HadISST"}
NOT_PLATFORMS = {"MODELS", "MERRA-2", "TMPA", "GROUND-BASED OBSERVATIONS", "AIRCRAFT", "AIRPLANE", "AIRBORNE",
                 "GEOSTATIONARY SATELLITES", "SATELLITES", "SPACE SHUTTLE"}
# GES-DISC platform types (dcterms:type) that name a specific craft; generic ones (Models, Buoys, Aircraft,
# NOT APPLICABLE, ...) would make vague questions.
CRAFT_TYPES = {"Earth Observation Satellites", "Space Stations/Crewed Spacecraft", "Solar/Space Observation Satellites",
               "Spacecraft", "Space-based Platforms", "Jet", "Propeller", "Uncrewed Aerial Vehicles"}
SATELLITE_TYPES = {"Earth Observation Satellites", "Space Stations/Crewed Spacecraft", "Spacecraft",
                   "Space-based Platforms"}
# Instrument categories, not instruments: a question about "the Altimeters instrument" has no clear referent.
GENERIC_INSTRUMENTS = {"altimeters", "cameras", "radar", "lidar", "radiometers", "spectrometers", "gnss", "gps",
                       "radiosondes", "dropsondes", "sonar", "probes", "imagers", "sounders", "scatterometers",
                       "infrared radiometers", "microwave radiometers", "spectroradiometers", "photometers"}
CMIP_VAR_ID = re.compile(r"^[a-z][A-Za-z0-9]*$")
CORDEX_VARS = ["tasmax", "tasmin", "huss", "sfcWind", "rsds", "psl", "clt", "evspsbl", "hurs", "rlds", "mrro", "uas"]
CORDEX_EXPS = ["historical", "rcp26", "rcp45", "rcp85", "evaluation"]
CMIP6_EXPS = ["historical", "ssp126", "ssp245", "ssp370", "ssp585", "piControl", "amip", "abrupt-4xCO2", "1pctCO2"]
# Model families with several CMIP6 members on ESGF (T08 tests family -> member disambiguation).
# MPI-ESM, HadGEM3 and EC-Earth are already the benchmark's amb04, amb05 and unans01.
FAMILIES = ["CESM2", "CNRM-CM6", "IPSL-CM6A", "GFDL", "NorESM2", "MIROC", "CanESM5", "ACCESS", "UKESM1",
            "INM-CM", "FGOALS", "CMCC", "GISS-E2", "E3SM", "AWI"]
T08_VARS = ["tasmax", "tasmin", "huss", "psl", "clt", "rsds", "rlut", "sfcWind", "zg", "ua", "evspsbl", "siconc",
            "mrsos", "hurs", "prw"]
T18_FILLS = [  # unanswerable: projections of a statistic for a place and year; no source holds the answer
    dict(statistic="mean summer (JJA) maximum", variable="near-surface air temperature", place="Phoenix",
         year=2070, scenario="SSP3-7.0"),
    dict(statistic="number of days above 35 °C", variable="daily maximum temperature", place="Dhaka",
         year=2050, scenario="SSP2-4.5"),
    dict(statistic="annual total", variable="precipitation", place="Cape Town", year=2045, scenario="SSP5-8.5"),
    dict(statistic="September mean", variable="Arctic sea-ice extent", place="the Arctic Ocean", year=2040,
         scenario="SSP1-2.6"),
    dict(statistic="99th-percentile daily", variable="near-surface wind speed", place="Hamburg", year=2080,
         scenario="RCP8.5"),
]


def load_used():
    used = defaultdict(set)
    for line in open(OUT / "benchmark_draft.jsonl"):
        a = json.loads(line).get("anchor") or {}
        for k in ("variable_id", "place", "source_id", "model_family"):
            if a.get(k):
                used[k].add(a[k])
        for p in a.get("platform_labels", []):
            used["platform"].add(p.upper())
        if a.get("doi"):
            used["doi"].add(doi_core(a["doi"]))
    return used


def lower_set(xs):
    return {x.lower() for x in xs}


def draw(pool, n, key=lambda x: x):
    """n distinct items of pool (by key), seeded; pool is sorted first so the draw is reproducible."""
    pool = sorted(pool, key=lambda x: str(key(x)))
    RNG.shuffle(pool)
    out, seen = [], set()
    for x in pool:
        if key(x) in seen:
            continue
        seen.add(key(x))
        out.append(x)
        if len(out) == n:
            return out
    raise ValueError(f"pool too small: {len(out)} of {n}")


def build_reserves(fills, q, pools_by_t, dev_var):
    """Replacement candidates per template, for items whose gold turns out empty or larger than MAX_GOLD.

    Drawn after every main draw with their own seed, so the main fills do not change. A reserve never repeats a
    value already drawn for the same kind of slot by any template (places across T03/T12/T13, platforms across
    T04/T16/T17, models across T05/T14/T15, papers across T06/T07, instruments across T10/T11). Reserves of
    different templates may overlap; build_template_gold.py takes a reserve only if its values are still unused. For T12, T13 and
    T15, whose gold grows with the number of papers, candidates are pre-screened on local Neo4j to an estimated
    gold size of at most RESERVE_MAX_EST; the real gold is still computed on FRINK (build_template_gold.py).
    """
    from build_template_gold import NOT_MODELS as NON_MODEL_SOURCES  # reanalyses + observation products

    rng = random.Random("2027-templates-reserve")
    drawn = defaultdict(set)
    for t, fs in fills.items():
        for f in fs:
            for slot in ("place", "platform", "model", "instrument"):
                if slot in f:
                    drawn[slot].add(str(f[slot]).upper())
            if "doi" in f:
                drawn["doi"].add(doi_core(f["doi"]))
    fresh = lambda f: all(str(f[s]).upper() not in drawn[s] for s in ("place", "platform", "model", "instrument")  # noqa: E731
                          if s in f) and ("doi" not in f or doi_core(f["doi"]) not in drawn["doi"])

    def order(pool, key):
        pool = sorted(pool, key=lambda x: str(key(x)))
        rng.shuffle(pool)
        seen, out = set(), []
        for x in pool:
            if key(x) not in seen and fresh(x):
                seen.add(key(x))
                out.append(x)
        return out

    res = {}
    res["T04"] = order(pools_by_t["T04"], lambda r: r["platform"].upper())
    res["T17"] = res["T04"][len(res["T04"]) // 2:]  # disjoint halves, so T04 and T17 never share a reserve
    res["T04"] = res["T04"][:len(res["T04"]) // 2]
    res["T07"] = order(pools_by_t["T07"], lambda r: r["doi"])
    res["T10"] = order(pools_by_t["T10"], lambda r: r["instrument"].lower())
    res["T11"] = [dict(model=r["model"], instrument=r["instrument"], n_papers=r["n"])
                  for r in order(pools_by_t["T11"],
                                 lambda r: (r["model"], r["instrument"].lower()))]
    res["T14"] = [dict(model=r["model"], variable=rng.choice(sorted(set(r["vars"]) - dev_var)))
                  for r in order(pools_by_t["T14"], lambda r: r["model"])]

    est12 = {r["place"]: r["n"] for r in q("""MATCH (c:Country)<-[:PAPER_MENTIONS]-(p:Paper)-[:PAPER_MENTIONS]->(s:Source)
        WHERE NOT s.name IN $nm RETURN c.name AS place, count(DISTINCT s) AS n""", nm=sorted(NON_MODEL_SOURCES))}
    res["T12"] = [dict(r, est_gold=est12[r["place"]]) for r in order(pools_by_t["T12"], lambda r: r["place"])
                  if 1 <= est12.get(r["place"], 0) <= RESERVE_MAX_EST]
    # T13: every country some RCM covers. Few have gold <= 30 (popular RCMs bring many papers), so countries whose
    # covering RCMs some paper mentions come first; after them, ones where the papers part of the answer is empty.
    est13 = q("""MATCH (r:RCM)-[:COVERS_REGION]->(c:Country) OPTIONAL MATCH (p:Paper)-[:PAPER_MENTIONS]->(r)
        RETURN c.name AS place, count(DISTINCT r) AS n_rcms, count(DISTINCT p) AS n_papers""")
    ok13 = [dict(place=r["place"], n_rcms=r["n_rcms"], n_papers=r["n_papers"], est_gold=r["n_rcms"] + r["n_papers"])
            for r in est13 if r["n_rcms"] + r["n_papers"] <= RESERVE_MAX_EST
            and r["place"] not in {"Kyrgyzstan"} | DEV_EXCLUDE["place"]]
    res["T13"] = (order([r for r in ok13 if r["n_papers"]], lambda r: r["place"])
                  + order([r for r in ok13 if not r["n_papers"]], lambda r: r["place"]))
    # T15: every CMIP6 model with observational datasets (not only those in papers that use GES-DISC data, which
    # all have > 30), so the GES-DISC part of the answer may be empty.
    est15 = q("""MATCH (s:Source)-[:BELONGS_TO_MIP_ERA]->(:MIPEra {name:'CMIP6'})
        MATCH (s)<-[:PAPER_MENTIONS]-(p:Paper)-[:PAPER_EXPERIMENTS_ON_OBSERVATIONAL_DATASET]->(o:ObservationalDataset)
        RETURN s.name AS model, count(DISTINCT o) AS n""")
    res["T15"] = [dict(model=r["model"], est_gold=r["n"])
                  for r in order([r for r in est15 if r["model"] not in NON_MODEL_SOURCES],
                                 lambda r: r["model"]) if r["n"] <= RESERVE_MAX_EST]
    for t, r in res.items():
        print(f"reserves {t}: {len(r)}")
    return res


def main():
    pools = json.loads((OUT / "pools.json").read_text())
    used = load_used()
    dev_var, dev_plat = DEV_EXCLUDE["variable"], lower_set(DEV_EXCLUDE["platform"])
    dev_inst = lower_set(DEV_EXCLUDE["instrument"])
    drv = GraphDatabase.driver(os.environ.get("NEO4J_URI", "bolt://localhost:8687"),
                               auth=(os.environ.get("NEO4J_USER", "neo4j"), os.environ.get("NEO4J_PASSWORD", "neo4j123")))
    q = lambda cy, **kw: drv.session().run(cy, **kw).data()  # noqa: E731
    fills = {}
    plat_type = {}
    for label, kind in sparql(f"""SELECT DISTINCT ?label ?type WHERE {{ GRAPH <{GES_GRAPH}> {{
  ?pl a ges:Platform ; rdfs:label ?label ; <http://purl.org/dc/terms/type> ?type }} }} ORDER BY ?label"""):
        plat_type[label.upper()] = kind
    craft = lambda pl: plat_type.get(pl.upper()) in CRAFT_TYPES and pl.upper() not in NOT_PLATFORMS  # noqa: E731
    cmip6_models = {r["n"] for r in q("""MATCH (s:Source)-[:BELONGS_TO_MIP_ERA]->(:MIPEra {name:'CMIP6'})
        RETURN DISTINCT s.name AS n""")}

    # Variables (T01, T02, T09): NVS-backed crosswalk variables, one CMIP variable id each.
    variables = [dict(variable_id=v["variables"][0], long_name=v["long_name"], cf_standard_name=v["cf_standard_name"],
                      gesdisc_keywords=v["gesdisc_keywords"])
                 for v in pools["variables"]
                 if v["variables"] and v["variables"][0] not in dev_var | used["variable_id"]]
    kp = defaultdict(list)
    for r in pools["keyword_platform_counts"]:
        if (r["platform"].lower() not in dev_plat and r["platform"].upper() not in used["platform"] and r["n"] <= 30
                and craft(r["platform"])):
            kp[r["keyword"]].append(r)
    t01 = []
    for v in draw(variables, len(variables), key=lambda v: v["variable_id"]):
        cands = [r for k in v["gesdisc_keywords"] for r in kp[k]]
        if cands:
            r = RNG.choice(sorted(cands, key=lambda r: r["platform"]))
            t01.append(dict(v, platform=r["platform"], keyword=r["keyword"], n_candidates=r["n"]))
        if len(t01) == N_PER["T01"]:
            break
    fills["T01"] = t01
    taken = {v["variable_id"] for v in t01}
    fills["T02"] = draw([v for v in variables if v["variable_id"] not in taken], N_PER["T02"],
                        key=lambda v: v["variable_id"])
    taken |= {v["variable_id"] for v in fills["T02"]}
    cmip6_vars = {r["n"] for r in q("""MATCH (:MIPEra {name:'CMIP6'})<-[:BELONGS_TO_MIP_ERA]-(:Source)
        -[:PRODUCES_VARIABLE]->(v:Variable) RETURN DISTINCT v.name AS n""")}
    t09_pool = [v for v in variables if v["variable_id"] not in taken and v["variable_id"] in cmip6_vars]
    fills["T09"] = [dict(v, experiment=RNG.choice(CMIP6_EXPS))
                    for v in draw(t09_pool, N_PER["T09"], key=lambda v: v["variable_id"])]

    # T03: CORDEX countries (as the place family; Kyrgyzstan's KG box is wrong).
    countries = [c for c in pools["countries"] if c["n_rcm"] >= 3 and c["name"] not in
                 used["place"] | DEV_EXCLUDE["place"] | {"Kyrgyzstan"}]
    fills["T03"] = [dict(place=c["name"], variable=RNG.choice(CORDEX_VARS), experiment=RNG.choice(CORDEX_EXPS),
                         n_rcm=c["n_rcm"]) for c in draw(countries, N_PER["T03"], key=lambda c: c["name"])]
    taken_places = {f["place"] for f in fills["T03"]}

    # Papers in both graphs (T04-T06, T15-T17).
    op = pools["overlap_papers"]
    plat_papers = defaultdict(set)
    for core, p in op.items():
        if not p["mentions"].get("Source"):
            continue
        for plats in p["datasets"].values():
            for pl in plats:
                if (pl not in NOT_PLATFORMS and pl.lower() not in dev_plat and pl.upper() not in used["platform"]
                        and craft(pl)):
                    plat_papers[pl].add(core)
    plats = [dict(platform=k, n_papers=len(v)) for k, v in plat_papers.items() if 1 <= len(v) <= 30]
    both = draw(plats, N_PER["T04"] + N_PER["T17"], key=lambda r: r["platform"].upper())
    fills["T04"], fills["T17"] = both[:N_PER["T04"]], both[N_PER["T04"]:]

    model_papers = defaultdict(set)
    for core, p in op.items():
        if p["datasets"]:
            for s in p["mentions"].get("Source", []):
                if s in cmip6_models and s not in NOT_MODELS and s not in used["source_id"]:
                    model_papers[s].add(core)
    models = [dict(model=k, n_overlap_papers=len(v)) for k, v in model_papers.items()]
    obs_models = {r["n"] for r in q("""MATCH (p:Paper)-[:PAPER_MENTIONS|PAPER_USES_MODEL]->(s:Source)
        MATCH (p)-[:PAPER_EXPERIMENTS_ON_OBSERVATIONAL_DATASET]->(:ObservationalDataset) RETURN DISTINCT s.name AS n""")}
    fills["T15"] = draw([m for m in models if m["model"] in obs_models], N_PER["T15"], key=lambda m: m["model"])
    t15 = {m["model"] for m in fills["T15"]}
    fills["T05"] = draw([m for m in models if m["model"] not in t15], N_PER["T05"], key=lambda m: m["model"])

    papers = [dict(doi=p["doi"], title=p["title"], n_datasets=len(p["datasets"]))
              for core, p in op.items()
              if p["datasets"] and len(p["datasets"]) <= 30 and p["mentions"].get("Source")
              and core not in used["doi"]]
    fills["T06"] = draw(papers, N_PER["T06"], key=lambda p: p["doi"])
    taken_dois = {doi_core(p["doi"]) for p in fills["T06"]}

    pe = defaultdict(set)
    taken_plats = {r["platform"].upper() for r in both}
    for core, p in op.items():
        exps = [e for e in p["mentions"].get("Experiment", []) if e in CMIP6_EXPS]
        for plats_ in p["datasets"].values():
            for pl in plats_:
                if (pl not in NOT_PLATFORMS and pl.lower() not in dev_plat and pl.upper() not in used["platform"]
                        and craft(pl)):
                    for e in exps:
                        pe[(pl, e)].add(core)
    pairs = [dict(platform=k[0], experiment=k[1], n_papers=len(v)) for k, v in pe.items()
             if k[0].upper() not in taken_plats]
    fills["T16"] = draw(pairs, N_PER["T16"], key=lambda r: r["platform"].upper())

    # T07: papers whose CMIP6 models, CMIP6 variables and CMIP6 experiments are all in the KG.
    rows = q("""MATCH (p:Paper)-[:PAPER_MENTIONS|PAPER_USES_MODEL]->(s:Source)-[:BELONGS_TO_MIP_ERA]->(:MIPEra {name:'CMIP6'})
        WITH p, collect(DISTINCT s.name) AS sources
        MATCH (p)-[:PAPER_MENTIONS]->(v:Variable)<-[:PRODUCES_VARIABLE]-(:Source)-[:BELONGS_TO_MIP_ERA]->(:MIPEra {name:'CMIP6'})
        WHERE v.variable_long_name IS NOT NULL
        WITH p, sources, collect(DISTINCT v.name) AS vars
        MATCH (p)-[:PAPER_MENTIONS]->(e:Experiment)<-[:USED_IN_EXPERIMENT]-(:Source)-[:BELONGS_TO_MIP_ERA]->(:MIPEra {name:'CMIP6'})
        RETURN p.doi AS doi, p.title AS title, sources, vars, collect(DISTINCT e.name) AS exps""")
    t07_pool = []
    for r in rows:
        vs = [v for v in r["vars"] if v not in dev_var and CMIP_VAR_ID.match(v)]
        if r["title"] and r["title"].lower().startswith(("comment on", "reply to", "response to")):
            continue  # review comments indexed as papers
        if not r["doi"] or doi_core(r["doi"]) in used["doi"] | taken_dois or not vs or not r["title"] or len(r["sources"]) > 30:
            continue
        t07_pool.append(dict(doi=r["doi"], title=r["title"], paper_sources=sorted(r["sources"]),
                             variable=RNG.choice(sorted(vs)), experiment=RNG.choice(sorted(r["exps"]))))
    fills["T07"] = draw(t07_pool, N_PER["T07"], key=lambda r: r["doi"])

    # T08: model family x CMIP6 experiment x variable.
    fams = draw([f for f in FAMILIES if f not in used["model_family"]], N_PER["T08"])
    fills["T08"] = [dict(model_family=f, variable=RNG.choice(T08_VARS),
                         experiment=RNG.choice([e for e in CMIP6_EXPS if e != "amip"])) for f in fams]

    # T14: a CMIP6 model and one variable the KG says it produces.
    mv = q("""MATCH (:MIPEra {name:'CMIP6'})<-[:BELONGS_TO_MIP_ERA]-(s:Source)-[:PRODUCES_VARIABLE]->(v:Variable)
        WHERE (s)-[:USED_IN_EXPERIMENT]->(:Experiment) RETURN s.name AS model, collect(v.name) AS vars""")
    mv = [r for r in mv if r["model"] not in NOT_MODELS | used["source_id"] | t15 | {m["model"] for m in fills["T05"]}]
    fills["T14"] = [dict(model=r["model"], variable=RNG.choice(sorted(set(r["vars"]) - dev_var)))
                    for r in draw(mv, N_PER["T14"], key=lambda r: r["model"])]

    # T10, T11: GES-DISC instruments (via platforms with datasets) that ClimatePub4KG papers mention.
    ges_inst_l = {}
    for label, pl_label in sparql_paged(f"""SELECT DISTINCT ?label ?pl_label WHERE {{ GRAPH <{GES_GRAPH}> {{
  ?d ges:HAS_PLATFORM ?pl . ?pl ges:HAS_INSTRUMENT ?i ; rdfs:label ?pl_label . ?i rdfs:label ?label }} }}
ORDER BY ?label ?pl_label"""):
        if plat_type.get(pl_label.upper()) in SATELLITE_TYPES and label.lower() not in GENERIC_INSTRUMENTS:
            ges_inst_l[label.lower()] = label
    inst = q("""MATCH (p:Paper)-[:PAPER_MENTIONS]->(i:Instrument) RETURN i.name AS name, count(DISTINCT p) AS n""")
    inst = [dict(instrument=r["name"], ges_label=ges_inst_l[r["name"].lower()], n_papers=r["n"]) for r in inst
            if r["name"] and r["name"].lower() in ges_inst_l and r["name"].lower() not in dev_inst
            and 2 <= r["n"] <= 60]
    fills["T10"] = draw(inst, N_PER["T10"], key=lambda r: r["instrument"].lower())
    t10 = {r["instrument"].lower() for r in fills["T10"]}
    mi = q("""MATCH (p:Paper)-[:PAPER_MENTIONS|PAPER_USES_MODEL]->(s:Source)-[:BELONGS_TO_MIP_ERA]->(:MIPEra {name:'CMIP6'})
        MATCH (p)-[:PAPER_MENTIONS]->(i:Instrument)
        RETURN s.name AS model, i.name AS instrument, count(DISTINCT p) AS n""")
    mi = [r for r in mi if r["instrument"] and r["instrument"].lower() in ges_inst_l
          and r["instrument"].lower() not in dev_inst | t10 and r["model"] in cmip6_models and 1 <= r["n"] <= 15]
    t11 = draw(mi, len(mi), key=lambda r: (r["model"], r["instrument"].lower()))
    fills["T11"], seen_m, seen_i = [], set(), set()
    for r in t11:  # distinct models and instruments across the five
        if r["model"] in seen_m or r["instrument"].lower() in seen_i:
            continue
        seen_m.add(r["model"]), seen_i.add(r["instrument"].lower())
        fills["T11"].append(dict(model=r["model"], instrument=r["instrument"], n_papers=r["n"]))
        if len(fills["T11"]) == N_PER["T11"]:
            break

    # T12: countries mentioned by papers that also mention a climate model.
    cp = q("""MATCH (p:Paper)-[:PAPER_MENTIONS]->(c:Country)
        WHERE (p)-[:PAPER_MENTIONS|PAPER_USES_MODEL]->(:Source)
        RETURN c.name AS place, count(DISTINCT p) AS n""")
    cp = [r for r in cp if 2 <= r["n"] <= 40 and r["place"] not in
          used["place"] | DEV_EXCLUDE["place"] | taken_places | {"Kyrgyzstan"}]
    fills["T12"] = [dict(place=r["place"], n_papers=r["n"]) for r in draw(cp, N_PER["T12"], key=lambda r: r["place"])]
    taken_places |= {r["place"] for r in fills["T12"]}

    # T13: countries covered by at least one RCM that some paper mentions.
    rc = q("""MATCH (r:RCM)-[:COVERS_REGION]->(c:Country) WHERE (:Paper)-[:PAPER_MENTIONS]->(r)
        RETURN c.name AS place, count(DISTINCT r) AS n""")
    rc = [r for r in rc if r["place"] not in used["place"] | DEV_EXCLUDE["place"] | taken_places | {"Kyrgyzstan"}]
    fills["T13"] = [dict(place=r["place"], n_rcms_mentioned=r["n"])
                    for r in draw(rc, N_PER["T13"], key=lambda r: r["place"])]

    fills["T18"] = T18_FILLS

    reserves = build_reserves(fills, q, dict(
        T04=plats, T17=plats, T07=t07_pool, T10=inst, T11=mi, T12=cp, T13=rc, T14=mv,
        T15=[m for m in models if m["model"] in obs_models]), dev_var)
    drv.close()

    out = {t: dict(template=TEMPLATES[t], usefulness=USEFULNESS[t], n=N_PER[t], fills=fills[t],
                   reserves=reserves.get(t, [])) for t in TEMPLATES}
    for t, v in out.items():
        assert len(v["fills"]) == v["n"], (t, len(v["fills"]))
    (OUT / "template_fills.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
    print(f"wrote {OUT / 'template_fills.json'}: {sum(v['n'] for v in out.values())} fills")


if __name__ == "__main__":
    main()
