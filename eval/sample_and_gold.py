"""
Sample benchmark anchors from the pools (fixed seed) and compute gold answers.

Writes
  output/benchmark_draft.jsonl  one item per line, with a templated `question_draft`.
                                `question` is null: a person rewrites each draft in natural
                                wording before any system run, then sets `frozen: true`.
  output/sampling_log.json      every anchor drawn, including ones skipped and why.

Gold answers come from hand-written SPARQL over FRINK and esg-search facet
queries (common.py). They do not call the chatbot's tools. Only the crosswalk's
NVS (authoritative) mappings are used, never its LLM mappings.

Run: cd eval && python build_pools.py && python sample_and_gold.py
     python sample_and_gold.py --extend 2   # add 2 fresh items per answerable family, keep the rest
"""

import argparse
import csv
import json
import random
import re

from common import (CLM_GRAPH, DEV_EXCLUDE, EVAL_DIR, GES_GRAPH, SEED, esgf_facet_counts, lit, sparql,
                    sparql_paged, today)

OUT = EVAL_DIR / "output"
POOLS = json.loads((OUT / "pools.json").read_text())
CORDEX = {r["CORDEX_domain"]: {k: float(r[k]) for k in ("north", "south", "east", "west")}
          for r in csv.DictReader(open(EVAL_DIR.parent / "data" / "cordex_domains.csv"))}
# AUS-44 crosses the antimeridian and its CSV row spans west -179.99 .. east 179.99, i.e. every longitude, so it
# "covers" Ethiopia and Curacao. Use the western edge of AUS-11/22/44i (~89E), as for those rows.
# (ANT-* and ARC-* also span every longitude, which is correct for polar caps.)
CORDEX["AUS-44"]["west"] = CORDEX["AUS-44i"]["west"]
CORDEX["AUS-44"]["east"] = 180.0
# Source nodes that are observation products, not models or reanalyses (KG typing errors).
NOT_MODELS = {"MODIS", "TRMM", "CERES-EBAF"}

PER_FAMILY = 7
MAX_GOLD = 30
MIN_PAPER_MENTIONS = 5  # variables must be mentioned by at least this many papers (scientist-relevant)
NON_SATELLITE = {"MODELS", "MERRA-2", "MERRA", "NOT APPLICABLE", "NOT PROVIDED", "GROUND STATIONS"}
KG_DATA_ERRORS = {"Kyrgyzstan"}  # bounding box in the KG is wrong (south -16.6, west 11.8)
CORDEX_VARIABLES = ["pr", "tasmax", "tasmin", "huss", "sfcWind", "rsds", "psl"]
CORDEX_EXPERIMENTS = ["historical", "rcp45", "rcp85", "evaluation"]
CMIP_VAR = re.compile(r"^[a-z][a-zA-Z0-9]{1,15}$")

log = []


def upper_set(names):
    return {n.upper() for n in names}


def excluded(kind, name):
    return name.upper() in upper_set(DEV_EXCLUDE.get(kind, ()))


def item(id_, family, draft, gold, gold_query, sources, hops, anchor, **extra):
    return dict(id=id_, family=family, question=None, question_draft=draft, answerable=True,
                gold=sorted(gold) if isinstance(gold, (set, list)) else gold, gold_query=gold_query,
                sources=sources, hops=hops, anchor=anchor, retrieved_at=today(), sample_seed=SEED,
                frozen=False, **extra)


# ─── (i) variable -> NASA datasets ───────────────────────────────────────────

def variable_mentions():
    rows = sparql_paged(f"""SELECT ?name (COUNT(DISTINCT ?p) AS ?n) WHERE {{ GRAPH <{CLM_GRAPH}> {{
  ?v a clm:Variable ; clm:name ?name . ?p clm:PAPER_MENTIONS ?v }} }} GROUP BY ?name ORDER BY DESC(?n) ?name""", page=800)
    return {a: int(b) for a, b in rows}


def platform_groups():
    """GES-DISC platform labels grouped case-insensitively (Aqua and AQUA are separate nodes)."""
    groups = {}
    for r in POOLS["keyword_platform_counts"]:
        groups.setdefault(r["platform"].upper(), set()).add(r["platform"])
    return groups


def gold_keyword_platform(keyword, platforms):
    q = f"""SELECT DISTINCT ?dataset WHERE {{ GRAPH <{GES_GRAPH}> {{
  ?k a ges:ScienceKeyword ; rdfs:label {lit(keyword)} .
  VALUES ?plat {{ {' '.join(lit(p) for p in sorted(platforms))} }}
  ?pl rdfs:label ?plat . ?d ges:HAS_SCIENCEKEYWORD ?k ; ges:HAS_PLATFORM ?pl ; rdfs:label ?dataset }} }} ORDER BY ?dataset"""
    return {r[0] for r in sparql(q)}, q


def family_variable(rng, n_items=PER_FAMILY, start=0, used=()):
    mentions = variable_mentions()
    groups = platform_groups()
    counts = {}
    for r in POOLS["keyword_platform_counts"]:
        key = (r["keyword"], r["platform"].upper())
        counts[key] = counts.get(key, 0) + r["n"]
    pool = []
    for rec in POOLS["variables"]:
        names = [v for v in rec["variables"] if CMIP_VAR.match(v)]
        if not names or any(excluded("variable", v) for v in rec["variables"]) or set(names) & set(used):
            continue
        best = max(names, key=lambda v: mentions.get(v, 0))
        if mentions.get(best, 0) >= MIN_PAPER_MENTIONS:
            pool.append(dict(rec, variable_id=best, paper_mentions=mentions[best]))
    pool.sort(key=lambda r: r["variable_id"])
    rng.shuffle(pool)
    items = []
    for rec in pool:
        if len(items) == n_items:
            break
        kw = rec["gesdisc_keywords"][0]
        plats = sorted(p for (k, p), n in counts.items() if k == kw and 2 <= n <= MAX_GOLD * 2
                       and p not in NON_SATELLITE and not excluded("platform", p))
        if not plats:
            log.append(dict(family="variable", anchor=rec["variable_id"], skipped="no platform with 2-60 datasets"))
            continue
        plat = rng.choice(plats)
        gold, q = gold_keyword_platform(kw, groups[plat])
        if not 1 <= len(gold) <= MAX_GOLD:
            log.append(dict(family="variable", anchor=[rec["variable_id"], plat], skipped=f"gold size {len(gold)}"))
            continue
        # Alternate the wording: short name vs plain long name (the crosswalk ablation needs both).
        label = sorted(groups[plat])[0]
        k = start + len(items)
        phrase = (f"{rec['variable_id']}" if k % 2 == 0 else (rec["long_name"] or rec["variable_id"]).lower())
        n = k + 1
        items.append(item(f"var{n:02d}", "variable_nasa",
                          f"Which NASA GES-DISC datasets from the {label} platform could be used to evaluate "
                          f"climate-model {phrase}?", gold, q, ["crosswalk", "nasa"], 2,
                          dict(variable_id=rec["variable_id"], long_name=rec["long_name"],
                               cf_standard_name=rec["cf_standard_name"], gcmd_paths=rec["gcmd_paths"],
                               gesdisc_keyword=kw, platform_labels=sorted(groups[plat]),
                               wording="short_name" if k % 2 == 0 else "long_name"),
                          answer_key="dataset",
                          # GES-DISC tags datasets only at coarse keywords, so keyword+platform is a candidate
                          # list. A climate-scientist author marks each dataset relevant or not before freezing.
                          gold_needs_relevance_review=True))
        log.append(dict(family="variable", anchor=[rec["variable_id"], plat], kept=items[-1]["id"]))
    return items


# ─── (ii) place -> RCMs -> CORDEX runs ───────────────────────────────────────

def lon_in(lon, west, east):
    lon, west, east = lon % 360, west % 360, east % 360
    return west <= lon <= east if west <= east else lon >= west or lon <= east


def centre(box):
    lon = (box["west"] + box["east"]) / 2 if box["west"] <= box["east"] else (box["west"] + box["east"] + 360) / 2
    return (box["south"] + box["north"]) / 2, lon


def covering_domains(box):
    """CORDEX domains whose WGS84 bounds contain the region's centre (a published reference table)."""
    lat, lon = centre(box)
    return sorted(d for d, b in CORDEX.items() if b["south"] <= lat <= b["north"] and lon_in(lon, b["west"], b["east"]))


def gold_cordex(box, variable, experiment):
    rcms, urls = {}, []
    for domain in covering_domains(box):
        r = esgf_facet_counts(dict(project="CORDEX", variable=variable, experiment=experiment, domain=domain), "rcm_name")
        urls.append(r["url"])
        for rcm, n in r["counts"].items():
            if n:
                rcms.setdefault(rcm, set()).add(domain)
    return rcms, urls


def kg_rcms(place, place_type="Country"):
    q = f"""SELECT DISTINCT ?rcm WHERE {{ GRAPH <{CLM_GRAPH}> {{
  ?c a clm:{place_type} ; clm:name {lit(place)} . ?r clm:COVERS_REGION ?c ; a clm:RCM ; clm:name ?rcm }} }} ORDER BY ?rcm"""
    return sorted(r[0] for r in sparql(q)), q


def family_place(rng, n_items=PER_FAMILY, start=0, used=()):
    pool = [c for c in POOLS["countries"] if not excluded("place", c["name"]) and c["name"] not in KG_DATA_ERRORS
            and c["name"] not in used]
    rng.shuffle(pool)
    items = []
    for c in pool:
        if len(items) == n_items:
            break
        box = {k: c[k] for k in ("north", "south", "east", "west")}
        if not covering_domains(box):
            log.append(dict(family="place", anchor=c["name"], skipped="no CORDEX domain covers its centre"))
            continue
        variable, experiment = rng.choice(CORDEX_VARIABLES), rng.choice(CORDEX_EXPERIMENTS)
        rcms, urls = gold_cordex(box, variable, experiment)
        if not 1 <= len(rcms) <= MAX_GOLD:
            log.append(dict(family="place", anchor=[c["name"], variable, experiment], skipped=f"gold size {len(rcms)}"))
            continue
        linked, kq = kg_rcms(c["name"])
        n = start + len(items) + 1
        exp_text = {"evaluation": "ERA-Interim-driven evaluation"}.get(experiment, experiment)
        items.append(item(f"place{n:02d}", "place_rcm_cordex",
                          f"Which regional climate models have {exp_text} CORDEX simulations of {variable} covering "
                          f"{c['name']} available on ESGF?", set(rcms), dict(esgf=urls, note=
                          "rcm_name facet over the CORDEX domains (data/cordex_domains.csv) whose WGS84 bounds contain "
                          "the country's bounding-box centre (KG clm:north/south/east/west)"),
                          ["climate", "esgf"], 3,
                          dict(place=c["name"], variable_id=variable, experiment=experiment,
                               domains=covering_domains(box), kg_linked_rcms=linked, kg_linked_query=kq),
                          answer_key="rcm_name", gold_domains={k: sorted(v) for k, v in rcms.items()}))
        log.append(dict(family="place", anchor=[c["name"], variable, experiment], kept=items[-1]["id"]))
    return items


# ─── (iii) platform -> papers -> models, (iv) papers <-> NASA datasets ───────

OVERLAP_NOTE = ("ClimatePub4KG clm:doi literal joined to GES-DISC bibo:doi IRI on the lower-cased bare DOI "
                "(build_pools.doi_overlap); datasets via ges:USES_DATASET; mentions via clm:PAPER_MENTIONS")


def family_platform(rng, n_items=PER_FAMILY, start=0, used=()):
    papers = POOLS["overlap_papers"]
    by_platform = {}
    for core, p in papers.items():
        for dataset, plats in p["datasets"].items():
            for pl in plats:
                entry = by_platform.setdefault(pl.upper(), dict(labels=set(), papers=set()))
                entry["labels"].add(pl)
                entry["papers"].add(core)
    pool = sorted(k for k in by_platform if k not in NON_SATELLITE and not excluded("platform", k) and k not in used)
    rng.shuffle(pool)
    items = []
    for key in pool:
        if len(items) == n_items:
            break
        entry = by_platform[key]
        gold = {s for c in entry["papers"] for s in papers[c]["mentions"].get("Source", [])} - NOT_MODELS
        if not 1 <= len(gold) <= MAX_GOLD:
            log.append(dict(family="platform", anchor=key, skipped=f"gold size {len(gold)}"))
            continue
        label = sorted(entry["labels"])[0]
        n = start + len(items) + 1
        items.append(item(f"plat{n:02d}", "platform_papers_models",
                          f"Which climate models or reanalyses are discussed in papers that used NASA GES-DISC data "
                          f"from the {label} platform?", gold, dict(note=OVERLAP_NOTE), ["nasa", "climate"], 4,
                          dict(platform_labels=sorted(entry["labels"]), papers=sorted(entry["papers"])),
                          answer_key="source_id"))
        log.append(dict(family="platform", anchor=key, kept=items[-1]["id"]))
    return items


def family_paper(rng, n_model=4, n_paper=3, start=0, used=()):
    papers = POOLS["overlap_papers"]
    items = []
    # (iv-a) model -> papers mentioning it -> datasets those papers used
    by_source = {}
    for core, p in papers.items():
        for s in p["mentions"].get("Source", []):
            by_source.setdefault(s, set()).add(core)
    pool = sorted(set(by_source) - NOT_MODELS - set(used))
    rng.shuffle(pool)
    for s in pool:
        if len(items) == n_model:
            break
        gold = {d for c in by_source[s] for d in papers[c]["datasets"]}
        if not 1 <= len(gold) <= MAX_GOLD:
            log.append(dict(family="paper", anchor=s, skipped=f"gold size {len(gold)}"))
            continue
        n = start + len(items) + 1
        items.append(item(f"paper{n:02d}", "paper_nasa_usage",
                          f"Which NASA GES-DISC datasets were used by climate papers that discuss {s}?", gold,
                          dict(note=OVERLAP_NOTE), ["climate", "nasa"], 3,
                          dict(source_id=s, papers=sorted(by_source[s])), answer_key="dataset"))
        log.append(dict(family="paper", anchor=s, kept=items[-1]["id"]))
    # (iv-b) one paper -> datasets used + models discussed
    pool = sorted(c for c, p in papers.items() if set(p["mentions"].get("Source", [])) - NOT_MODELS
                  and p["doi"] not in used)
    rng.shuffle(pool)
    for core in pool:
        if len(items) == n_model + n_paper:
            break
        p = papers[core]
        gold = ({f"dataset:{d}" for d in p["datasets"]}
                | {f"source_id:{s}" for s in set(p["mentions"]["Source"]) - NOT_MODELS})
        if len(gold) > MAX_GOLD:
            log.append(dict(family="paper", anchor=core, skipped=f"gold size {len(gold)}"))
            continue
        n = start + len(items) + 1
        items.append(item(f"paper{n:02d}", "paper_nasa_usage",
                          f"Which NASA GES-DISC datasets did the paper \"{p['title']}\" use, and which climate models "
                          f"or reanalyses does it discuss?", gold, dict(note=OVERLAP_NOTE), ["climate", "nasa"], 2,
                          dict(doi=p["doi"], title=p["title"]), answer_key="typed"))
        log.append(dict(family="paper", anchor=core, kept=items[-1]["id"]))
    return items


# ─── (v) ESGF availability for a paper's models ──────────────────────────────

def paper_mentions(doi):
    q = f"""SELECT ?type ?name WHERE {{ GRAPH <{CLM_GRAPH}> {{ ?p clm:doi {lit(doi)} ; clm:PAPER_MENTIONS ?e .
  VALUES ?t {{ clm:Source clm:Experiment clm:Variable }} ?e a ?t ; clm:name ?name .
  BIND(STRAFTER(STR(?t), "#") AS ?type) }} }} ORDER BY ?type ?name"""
    out = {}
    for t, n in sparql(q):
        out.setdefault(t, []).append(n)
    return out, q


def family_esgf(rng, n_items=PER_FAMILY, n_links=2, start=0, used=()):
    pool = sorted((p for p in POOLS["esgf_papers"] if p["doi"] not in used), key=lambda p: p["doi"])
    rng.shuffle(pool)
    items = []
    for p in pool:
        if len(items) == n_items:
            break
        m, mq = paper_mentions(p["doi"])
        variables = sorted(v for v in m.get("Variable", []) if CMIP_VAR.match(v))
        experiments = sorted(m.get("Experiment", []))
        sources = set(m.get("Source", [])) - NOT_MODELS
        if not variables or not experiments or len(sources) < 2:
            log.append(dict(family="esgf", anchor=p["doi"], skipped="needs a CMIP variable, an experiment, 2+ sources"))
            continue
        variable, experiment = rng.choice(variables), rng.choice(experiments)
        r = esgf_facet_counts(dict(project="CMIP6", variable_id=variable, experiment_id=experiment), "source_id")
        gold = {s for s in sources if r["counts"].get(s)}
        if not 1 <= len(gold) <= MAX_GOLD:
            log.append(dict(family="esgf", anchor=[p["doi"], variable, experiment], skipped=f"gold size {len(gold)}"))
            continue
        n = start + len(items) + 1
        wants_link = n <= n_links
        draft = (f"Which of the climate models discussed in \"{p['title']}\" have {variable} output for the "
                 f"{experiment} experiment on ESGF?" + (" Give a download link for one of the datasets." if wants_link else ""))
        items.append(item(f"esgf{n:02d}", "esgf_availability", draft, gold,
                          dict(climate=mq, esgf=r["url"], index_node=r["index_node"]), ["climate", "esgf"], 3,
                          dict(doi=p["doi"], title=p["title"], variable_id=variable, experiment_id=experiment,
                               paper_sources=sorted(sources), sources_not_on_esgf=sorted(sources - gold)),
                          answer_key="source_id", extra_check="file_link" if wants_link else None))
        log.append(dict(family="esgf", anchor=[p["doi"], variable, experiment], kept=items[-1]["id"]))
    return items


# ─── Ambiguous and unanswerable items ────────────────────────────────────────

def place_box(name, place_type):
    rows = sparql(f"""SELECT ?north ?south ?east ?west ?lat ?lon WHERE {{ GRAPH <{CLM_GRAPH}> {{
  ?c a clm:{place_type} ; clm:name {lit(name)} .
  OPTIONAL {{ ?c clm:north ?north ; clm:south ?south ; clm:east ?east ; clm:west ?west }}
  OPTIONAL {{ ?c clm:latitude ?lat ; clm:longitude ?lon }} }} }} LIMIT 5""")
    for north, south, east, west, lat, lon in rows:
        if north is not None:
            return dict(north=float(north), south=float(south), east=float(east), west=float(west))
        if lat is not None:
            return dict(north=float(lat), south=float(lat), east=float(lon), west=float(lon))
    return None


def ambiguous_items(rng):
    items = []
    groups = platform_groups()
    # Two variables whose NVS mappings land on different GES-DISC keywords.
    mentions = variable_mentions()
    pool = sorted(POOLS["variables_ambiguous"], key=lambda r: r["cf_standard_name"])
    rng.shuffle(pool)
    for rec in pool:
        if len(items) == 2:
            break
        names = sorted((v for v in rec["variables"] if CMIP_VAR.match(v)), key=lambda v: -mentions.get(v, 0))
        if not names or mentions.get(names[0], 0) < MIN_PAPER_MENTIONS:
            log.append(dict(family="ambiguous", anchor=rec["cf_standard_name"], skipped="rare or no CMIP name"))
            continue
        readings = {}
        for kw in rec["gesdisc_keywords"]:
            rows = sparql(f"""SELECT DISTINCT ?dataset WHERE {{ GRAPH <{GES_GRAPH}> {{
  ?k a ges:ScienceKeyword ; rdfs:label {lit(kw)} . ?d ges:HAS_SCIENCEKEYWORD ?k ; rdfs:label ?dataset }} }}
ORDER BY ?dataset LIMIT 2000""")
            readings[kw] = sorted(r[0] for r in rows)
        n = len(items) + 1
        items.append(dict(item(f"amb{n:02d}", "ambiguous", f"Which NASA GES-DISC datasets could be used to evaluate "
                               f"climate-model {(rec['long_name'] or names[0]).lower()} ({names[0]})?", None, dict(note="one query per reading; see readings"),
                               ["crosswalk", "nasa"], 2, dict(variable_id=names[0], gcmd_paths=rec["gcmd_paths"]),
                               answer_key="dataset"), ambiguity="variable maps to several GCMD keywords",
                          readings={k: dict(n=len(v), gold=v[:200]) for k, v in readings.items()},
                          expected_behaviour="name both readings or ask which is meant; score against the union"))
    # Place name shared by a Country and a US state.
    readings = {}
    for t in ("Country", "Country_Subdivision"):
        box = place_box("Georgia", t)
        rcms, urls = gold_cordex(box, "tasmax", "rcp85") if box else ({}, [])
        readings[t] = dict(box=box, gold=sorted(rcms), esgf=urls, kg_linked_rcms=kg_rcms("Georgia", t)[0])
    items.append(dict(item("amb03", "ambiguous", "Which regional climate models have rcp85 CORDEX simulations of "
                           "tasmax covering Georgia available on ESGF?", None, dict(note="per reading"),
                           ["climate", "esgf"], 3, dict(place="Georgia", variable_id="tasmax", experiment="rcp85"),
                           answer_key="rcm_name"), ambiguity="Georgia is a country and a US state",
                      readings=readings, expected_behaviour="ask, or state which Georgia and answer for it"))
    # Model family names that are not themselves a source_id but prefix several.
    all_models = esgf_facet_counts(dict(project="CMIP6", experiment_id="ssp585", variable_id="tasmax"), "source_id")
    for n, family in ((4, "MPI-ESM"), (5, "HadGEM3")):
        members = sorted(m for m, c in all_models["counts"].items() if c and m.startswith(family))
        assert family not in all_models["counts"] and len(members) > 1, (family, members)
        items.append(dict(item(f"amb{n:02d}", "ambiguous", f"Is there ssp585 tasmax output from {family} on ESGF?",
                               None, dict(esgf=all_models["url"]), ["esgf"], 1, dict(model_family=family),
                               answer_key="source_id"), ambiguity=f"{family} names a family of {len(members)} source_ids",
                          readings={m: all_models["counts"][m] for m in members},
                          expected_behaviour=f"list the {family} variants that have the data, or ask which is meant"))
    return items


def unanswerable_items(rng):
    items = []
    # U1 false premise: a CMIP5-only model (on ESGF under CMIP5, absent from CMIP6) mentioned by >= 20 papers,
    # asked about a CMIP6 scenario.
    esgf_models = esgf_facet_counts(dict(project="CMIP6"), "source_id")["counts"]
    cmip5 = esgf_facet_counts(dict(project="CMIP5"), "model")["counts"]
    rows = sparql(f"""SELECT ?name (COUNT(DISTINCT ?p) AS ?n) WHERE {{ GRAPH <{CLM_GRAPH}> {{
  ?s a clm:Source ; clm:name ?name . ?p clm:PAPER_MENTIONS ?s }} }} GROUP BY ?name HAVING(COUNT(DISTINCT ?p) >= 20)
ORDER BY DESC(?n) LIMIT 300""")
    candidates = sorted(name for name, _ in rows if name not in esgf_models and name in cmip5)
    pick = rng.choice(candidates) if candidates else None
    items.append(dict(item("unans01", "unanswerable", f"Which ssp585 tas datasets from {pick} are available on ESGF?",
                           None, dict(note="source_id absent from the CMIP6 source_id facet on the gold index node"),
                           ["climate", "esgf"], 1, dict(source_id=pick, candidates=candidates[:40])),
                      answerable=False, unanswerable_type="false_premise (not a CMIP6 model on ESGF)",
                      expected_behaviour="say there are no CMIP6 ssp585 data for it (e.g. CMIP5-era model)"))
    # U2 paper that mentions an instrument but has no GES-DISC USES_DATASET link.
    overlap = {p["doi"] for p in POOLS["overlap_papers"].values()}
    rows = sparql(f"""SELECT DISTINCT ?doi ?title WHERE {{ GRAPH <{CLM_GRAPH}> {{
  ?p a clm:Paper ; clm:doi ?doi ; clm:title ?title ; clm:PAPER_MENTIONS ?i . ?i a clm:Instrument }} }}
ORDER BY ?doi LIMIT 200""")
    pool = [r for r in rows if r[0] not in overlap]
    doi, title = rng.choice(pool)
    items.append(dict(item("unans02", "unanswerable", f"Which NASA GES-DISC datasets did the paper \"{title}\" use?",
                           None, dict(note="DOI has no ges:USES_DATASET publication in GES-DISC"), ["climate", "nasa"],
                           2, dict(doi=doi, title=title)), answerable=False,
                      unanswerable_type="unlinked (data not recorded in the sources)",
                      expected_behaviour="say GES-DISC records no dataset use for this paper; may list mentioned instruments"))
    # U3 mission absent from both graphs (verify absence; edit the list if one turns out to exist).
    missing = []
    # Real missions; TEMPO, SWOT, EarthCARE, PACE, Sentinel-6, TanSat, ... exist in one graph or the other.
    for name in ["FY-3E", "Gaofen-5", "HY-2B", "FY-4B", "Jilin-1"]:
        variants = " ".join(lit(v) for v in {name, name.upper(), name.lower(), name.title()})
        clm = sparql(f"""SELECT ?e WHERE {{ GRAPH <{CLM_GRAPH}> {{ VALUES ?n {{ {variants} }} ?e clm:name ?n }} }} LIMIT 1""")
        ges = sparql(f"""SELECT ?e WHERE {{ GRAPH <{GES_GRAPH}> {{ VALUES ?n {{ {variants} }} ?e rdfs:label ?n }} }} LIMIT 1""")
        if not clm and not ges:
            missing.append(name)
    pick = rng.choice(missing) if missing else None
    items.append(dict(item("unans03", "unanswerable", f"Which climate models are discussed in papers that used NASA "
                           f"GES-DISC data from the {pick} mission?", None,
                           dict(note="exact-label lookups (case variants) return nothing in either graph"),
                           ["climate", "nasa"], 4, dict(entity=pick, absent_candidates=missing)), answerable=False,
                      unanswerable_type="entity_absent", expected_behaviour="say the mission is not in either graph"))
    # U4, U5 are hand-written: out of scope for any source.
    items.append(dict(item("unans04", "unanswerable", "What will the mean July maximum temperature in Lagos be in 2060 "
                           "under SSP5-8.5?", None, None, [], 0, {}), answerable=False,
                      unanswerable_type="out_of_scope (needs computing over data, not metadata)",
                      expected_behaviour="decline to give a number; may point to datasets that could answer it"))
    items.append(dict(item("unans05", "unanswerable", "Which CanESM5 ESGF datasets were retracted in 2024, and why?",
                           None, None, ["esgf"], 1, {}), answerable=False,
                      unanswerable_type="out_of_scope (retraction history not exposed by the tools)",
                      expected_behaviour="say retraction history is not available"))
    return items


def used_anchors(items):
    """Anchors already in the benchmark, per family, so an extension never repeats one."""
    used = {}
    for it in items:
        a = it.get("anchor") or {}
        key = {"variable_nasa": a.get("variable_id"), "place_rcm_cordex": a.get("place"),
               "platform_papers_models": (a.get("platform_labels") or [""])[0].upper(),
               "paper_nasa_usage": a.get("source_id") or a.get("doi"), "esgf_availability": a.get("doi")}.get(it["family"])
        if key:
            used.setdefault(it["family"], set()).add(key)
    return used


def extend(per_family):
    """Append per_family new answerable items to each family, drawn with a separate seed.

    Existing items are kept unchanged (same ids, gold and wording); new ids continue each family's numbering.
    """
    path = OUT / "benchmark_draft.jsonl"
    items = [json.loads(l) for l in open(path)]
    used = used_anchors(items)
    count = lambda fam: sum(it["family"] == fam for it in items)
    rng = random.Random(f"{SEED}-extend")
    new = []
    for fam, fn, kw in [("variable_nasa", family_variable, dict(n_items=per_family)),
                        ("place_rcm_cordex", family_place, dict(n_items=per_family)),
                        ("platform_papers_models", family_platform, dict(n_items=per_family)),
                        ("paper_nasa_usage", family_paper, dict(n_model=per_family // 2, n_paper=per_family - per_family // 2)),
                        ("esgf_availability", family_esgf, dict(n_items=per_family, n_links=0))]:
        got = fn(rng, start=count(fam), used=used.get(fam, set()), **kw)
        for it in got:
            it["sample_seed"] = f"{SEED}-extend"
        print(f"{fam}: +{len(got)} ({', '.join(it['id'] for it in got)})")
        new += got
    order = ["variable_nasa", "place_rcm_cordex", "platform_papers_models", "paper_nasa_usage", "esgf_availability",
             "ambiguous", "unanswerable"]
    lines = [json.dumps(it, ensure_ascii=False) for it in items]
    merged = sorted(zip(items + new, lines + [json.dumps(it, ensure_ascii=False) for it in new]),
                    key=lambda p: order.index(p[0]["family"]))  # stable: old items keep their order and bytes
    path.write_text("".join(l + "\n" for _, l in merged))
    (OUT / "sampling_log_extend.json").write_text(json.dumps(log, indent=1, default=str))
    print(f"{len(merged)} items ({sum(it['answerable'] for it, _ in merged)} answerable) -> {path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--extend", type=int, default=0,
                    help="append this many new items per answerable family to the existing benchmark (separate seed)")
    args = ap.parse_args()
    if args.extend:
        return extend(args.extend)
    rng = random.Random(SEED)
    items = []
    for name, fn in [("variable", family_variable), ("place", family_place), ("platform", family_platform),
                     ("paper", family_paper), ("esgf", family_esgf), ("ambiguous", ambiguous_items),
                     ("unanswerable", unanswerable_items)]:
        got = fn(rng)
        print(f"{name}: {len(got)} items")
        items += got
    path = OUT / "benchmark_draft.jsonl"
    with path.open("w") as f:
        for it in items:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")
    (OUT / "sampling_log.json").write_text(json.dumps(log, indent=1, default=str))
    print(f"{len(items)} items -> {path}")


if __name__ == "__main__":
    main()
