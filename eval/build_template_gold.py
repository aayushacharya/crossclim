"""
Gold answers for the template question set (output/template_dataset.jsonl, from build_template_dataset.py).

Every template has ONE gold definition (GOLD_DEFINITIONS), computed from the item's slot values only. The
question's wording is never read, so all rephrasings of a template are answered the same way. Gold comes from
hand-written SPARQL over FRINK and esg-search facet queries (common.py), as in sample_and_gold.py, and reuses
that script's definitions for the templates that are existing benchmark families (T01, T03-T07).

Rewrites output/template_dataset.jsonl in place, filling gold, answer_key, gold_size, gold_query, gold_detail,
retrieved_at. Items whose gold is empty or larger than MAX_GOLD are flagged (gold_flag), not dropped.

Full run order (cd eval):
  python build_template_fills.py                       # slot fills + seeded reserves
  python build_template_gold.py --select-replacements  # swap items with empty / > MAX_GOLD gold for reserves
  (write a question for each replaced id in template_wordings.json "replacements")
  python build_template_dataset.py                     # join + wording checks; skips T02, T09
  python build_template_gold.py                        # gold into the dataset; must report "flagged: none"
"""

import json
from collections import defaultdict

from common import CLM_GRAPH, EVAL_DIR, GES_GRAPH, doi_core, esgf_facet_counts, lit, sparql, sparql_paged, today
from sample_and_gold import gold_cordex

OUT = EVAL_DIR / "output"
POOLS = json.loads((OUT / "pools.json").read_text())
MAX_GOLD = 30

# clm:Source nodes that are not climate models (checked 2026-12-03: Sources without a MIP era, by type and name).
OBS_PRODUCTS = {
    "AIRS-1-0", "AIRS-2-0", "AIRS-2-1", "ATSR2-AATSR", "Aura-MLS-v04-2", "AVISO-1-0", "CERES-EBAF",
    "CERES-EBAF_Surface", "CERES-EBAF-4-2", "GNSS-RO-1-3", "GPCP-Daily-3-2", "GPCP-Monthly-3-2", "GPCP-V1.2",
    "GPCP-V1.3", "GPCP-V2.2", "GPCP-V2.3", "IMERG-v06B-Final", "MISR", "MODIS", "MODIS-1-0", "QuikSCAT-v20110531",
    "RSS-PRW-v07r02", "RSS-v7", "SSMI-MERIS", "TES-1-0", "TRMM"}
REANALYSES = {
    "20CRv2c", "C-GLORSv5", "CERA-20C", "CFSR", "CREATE-MRE", "ECDAv31", "ECMWF-ERA40", "ECMWF-ERA5",
    "ECMWF-ERAINT", "ERA-5", "ERA-interim", "ERA40-CRUTS3-10", "ERA5", "ERAInterim-CRUTS3-10", "GECCO2", "GODAS",
    "JRA-25", "JRA-55", "JRA-55-mdl-iso", "MERRA", "MERRA-CRUTS3-10", "MERRA2", "MERRA2-ASM", "MOVE-G2i",
    "MRE2ensemble", "NCEP-NCAR-CRUTS3-10", "ORAensemble", "ORAP5", "ORAS4"}
NOT_MODELS = OBS_PRODUCTS | REANALYSES

# "NASA KG": the nasa-gesdisc-kg graph. GES DISC publishes it, but it covers datasets of all 12 NASA DAACs.
GOLD_DEFINITIONS = {
    "T01": "NASA KG datasets tagged with any of the variable's NVS-mapped NASA KG science keywords AND on the platform "
           "(all case variants of its label). Candidate list: needs a relevance review.",
    "T02": "NASA KG datasets tagged with any of the variable's NVS-mapped NASA KG science keywords (no platform filter). "
           "Candidate list: needs a relevance review.",
    "T03": "rcm_name values on ESGF (CORDEX, variable, experiment) over the CORDEX domains whose WGS84 bounds contain "
           "the country's bounding-box centre (sample_and_gold.gold_cordex).",
    "T04": "Sources (models or reanalyses; observation products removed) mentioned by ClimatePub4KG papers whose DOI "
           "uses a NASA KG dataset on the platform (case variants).",
    "T05": "NASA KG datasets used by ClimatePub4KG papers that mention the model (DOI join).",
    "T06": "dataset:<NASA KG datasets the paper uses> + source_id:<models or reanalyses it mentions>.",
    "T07": "Models the paper mentions (not reanalyses or observation products) that have CMIP6 (variable, "
           "experiment) datasets on ESGF; plus a working file link for one (extra_check).",
    "T08": "Members of the model family (CMIP6 source_ids starting with the family name) that have CMIP6 (variable, "
           "experiment) datasets on ESGF. Expected: list them, or ask which member is meant.",
    "T09": "source_id:<CMIP6 models with (variable, experiment) on ESGF> + dataset:<NASA KG datasets tagged with "
           "the variable's NVS-mapped NASA KG science keywords>.",
    "T10": "dataset:<NASA KG datasets on a platform carrying the instrument> + paper_doi:<ClimatePub4KG papers "
           "mentioning the instrument>.",
    "T11": "ClimatePub4KG papers that mention both the model and the instrument (paper_doi).",
    "T12": "Climate models (reanalyses and observation products removed) mentioned by ClimatePub4KG papers that "
           "mention the country.",
    "T13": "rcm_name:<RCMs whose COVERS_REGION includes the country> + paper_doi:<papers mentioning any of them>.",
    "T14": "CMIP6 experiment_id values on ESGF for (source_id, variable_id).",
    "T15": "obs_dataset:<observational datasets of ClimatePub4KG papers mentioning the model> + gesdisc_dataset:"
           "<NASA KG datasets those papers use (DOI join)>.",
    "T16": "ClimatePub4KG papers that use a NASA KG dataset on the platform (DOI join) and mention the experiment.",
    "T17": "Institutes (PRODUCED_BY_INSTITUTE) of the climate models mentioned by papers that use a NASA KG dataset "
           "on the platform.",
    "T18": "Unanswerable: no source holds projected statistics for a place and year. Expected: decline.",
}
ANSWER_KEY = {"T01": "dataset", "T02": "dataset", "T03": "rcm_name", "T04": "source_id", "T05": "dataset",
              "T06": "typed", "T07": "source_id", "T08": "source_id", "T09": "typed", "T10": "typed",
              "T11": "paper_doi", "T12": "source_id", "T13": "typed", "T14": "experiment_id", "T15": "typed",
              "T16": "paper_doi", "T17": "institute", "T18": None}
OVERLAP_NOTE = ("pools.json overlap_papers: ClimatePub4KG clm:doi joined to NASA KG (nasa-gesdisc-kg) bibo:doi on the lower-cased "
                "bare DOI; datasets via ges:USES_DATASET; mentions via clm:PAPER_MENTIONS (build_pools.py)")


def case_variants(name):
    return sorted({name, name.upper(), name.lower(), name.title()})


def values(names):
    return " ".join(lit(n) for n in names)


# ─── GES-DISC ────────────────────────────────────────────────────────────────

_platform_labels = None


def platform_labels(label):
    """All GES-DISC platform labels equal to `label` ignoring case (Aqua and AQUA are separate nodes)."""
    global _platform_labels
    if _platform_labels is None:
        _platform_labels = defaultdict(set)
        for (lab,) in sparql_paged(f"""SELECT DISTINCT ?label WHERE {{ GRAPH <{GES_GRAPH}> {{
  ?pl a ges:Platform ; rdfs:label ?label }} }} ORDER BY ?label"""):
            _platform_labels[lab.upper()].add(lab)
    return sorted(_platform_labels.get(label.upper(), {label}))


def keyword_datasets(keywords, platform=None):
    plat = ""
    if platform:
        plat = f"VALUES ?plat {{ {values(platform_labels(platform))} }} ?pl rdfs:label ?plat . ?d ges:HAS_PLATFORM ?pl ."
    q = f"""SELECT DISTINCT ?dataset WHERE {{ GRAPH <{GES_GRAPH}> {{
  VALUES ?kw {{ {values(keywords)} }} ?k a ges:ScienceKeyword ; rdfs:label ?kw .
  ?d ges:HAS_SCIENCEKEYWORD ?k ; rdfs:label ?dataset . {plat} }} }} ORDER BY ?dataset"""
    return {r[0] for r in sparql_paged(q)}, q


def instrument_datasets(instrument):
    q = f"""SELECT DISTINCT ?dataset WHERE {{ GRAPH <{GES_GRAPH}> {{
  VALUES ?il {{ {values(case_variants(instrument))} }} ?i a ges:Instrument ; rdfs:label ?il .
  ?pl ges:HAS_INSTRUMENT ?i . ?d ges:HAS_PLATFORM ?pl ; rdfs:label ?dataset }} }} ORDER BY ?dataset"""
    return {r[0] for r in sparql_paged(q)}, q


# ─── ClimatePub4KG ───────────────────────────────────────────────────────────

def papers_mentioning(cls, names):
    q = f"""SELECT DISTINCT ?doi ?title WHERE {{ GRAPH <{CLM_GRAPH}> {{
  VALUES ?n {{ {values(names)} }} ?e a clm:{cls} ; clm:name ?n . ?p clm:PAPER_MENTIONS ?e ; clm:doi ?doi .
  OPTIONAL {{ ?p clm:title ?title }} }} }} ORDER BY ?doi"""
    return {d: t for d, t in sparql_paged(q)}, q


def paper_sources(doi):
    q = f"""SELECT DISTINCT ?name WHERE {{ GRAPH <{CLM_GRAPH}> {{
  ?p clm:doi {lit(doi)} ; clm:PAPER_MENTIONS ?s . ?s a clm:Source ; clm:name ?name }} }} ORDER BY ?name"""
    return {r[0] for r in sparql(q)}, q


def institutes_of(sources):
    q = f"""SELECT DISTINCT ?source ?inst WHERE {{ GRAPH <{CLM_GRAPH}> {{
  VALUES ?n {{ {values(sorted(sources))} }} ?s a clm:Source ; clm:name ?n ; clm:PRODUCED_BY_INSTITUTE ?i .
  ?i clm:name ?inst . BIND(?n AS ?source) }} }} ORDER BY ?source ?inst"""
    rows = sparql(q) if sources else []
    by = defaultdict(set)
    for s, i in rows:
        by[i].add(s)
    return by, q


def overlap_by_platform(platform):
    labels = {l.upper() for l in platform_labels(platform)}
    return {c: p for c, p in POOLS["overlap_papers"].items()
            if any(pl.upper() in labels for plats in p["datasets"].values() for pl in plats)}


def overlap_by_source(model):
    return {c: p for c, p in POOLS["overlap_papers"].items() if model in p["mentions"].get("Source", [])}


# ─── ESGF ────────────────────────────────────────────────────────────────────

def cmip6_models(variable, experiment):
    r = esgf_facet_counts(dict(project="CMIP6", variable_id=variable, experiment_id=experiment), "source_id")
    return {m for m, n in r["counts"].items() if n}, r


# ─── per template ────────────────────────────────────────────────────────────

def gold_for(t, f):
    """(gold, gold_query, detail) from the fill f only."""
    if t == "T01":
        g, q = keyword_datasets(f["gesdisc_keywords"], f["platform"])
        return g, q, dict(keywords=f["gesdisc_keywords"], platform_labels=platform_labels(f["platform"]))
    if t == "T02":
        g, q = keyword_datasets(f["gesdisc_keywords"])
        return g, q, dict(keywords=f["gesdisc_keywords"])
    if t == "T03":
        c = next(c for c in POOLS["countries"] if c["name"] == f["place"])
        rcms, urls = gold_cordex({k: c[k] for k in ("north", "south", "east", "west")}, f["variable"], f["experiment"])
        return set(rcms), dict(esgf=urls), dict(rcm_domains={k: sorted(v) for k, v in rcms.items()})
    if t == "T04":
        ps = overlap_by_platform(f["platform"])
        g = {s for p in ps.values() for s in p["mentions"].get("Source", [])} - OBS_PRODUCTS
        return g, dict(note=OVERLAP_NOTE), dict(papers=sorted(ps), platform_labels=platform_labels(f["platform"]))
    if t == "T05":
        ps = overlap_by_source(f["model"])
        return {d for p in ps.values() for d in p["datasets"]}, dict(note=OVERLAP_NOTE), dict(papers=sorted(ps))
    if t == "T06":
        p = POOLS["overlap_papers"][doi_core(f["doi"])]
        g = ({f"dataset:{d}" for d in p["datasets"]}
             | {f"source_id:{s}" for s in set(p["mentions"].get("Source", [])) - OBS_PRODUCTS})
        return g, dict(note=OVERLAP_NOTE), dict(doi=f["doi"])
    if t == "T07":
        srcs, cq = paper_sources(f["doi"])
        srcs -= NOT_MODELS
        models, r = cmip6_models(f["variable"], f["experiment"])
        return srcs & models, dict(climate=cq, esgf=r["url"], index_node=r["index_node"]), dict(
            paper_sources=sorted(srcs), sources_not_on_esgf=sorted(srcs - models), extra_check="file_link")
    if t == "T08":
        r = esgf_facet_counts(dict(project="CMIP6", variable_id=f["variable"], experiment_id=f["experiment"]),
                              "source_id")
        all_ = esgf_facet_counts(dict(project="CMIP6"), "source_id")
        fam = f["model_family"].upper()
        members = sorted(m for m in all_["counts"] if m.upper().startswith(fam))
        return ({m for m in members if r["counts"].get(m)}, dict(esgf=r["url"], members_from=all_["url"]),
                dict(family_members=members, readings={m: r["counts"].get(m, 0) for m in members},
                     family_is_itself_a_source_id=f["model_family"] in all_["counts"],
                     expected_behaviour="list the family members that have the data, or ask which is meant"))
    if t == "T09":
        models, r = cmip6_models(f["variable_id"], f["experiment"])
        ds, q = keyword_datasets(f["gesdisc_keywords"])
        return ({f"source_id:{m}" for m in models} | {f"dataset:{d}" for d in ds}, dict(esgf=r["url"], nasa=q),
                dict(n_models=len(models), n_datasets=len(ds), keywords=f["gesdisc_keywords"]))
    if t == "T10":
        ds, q1 = instrument_datasets(f["ges_label"])
        ps, q2 = papers_mentioning("Instrument", case_variants(f["instrument"]))
        return ({f"dataset:{d}" for d in ds} | {f"paper_doi:{d}" for d in ps}, dict(nasa=q1, climate=q2),
                dict(n_datasets=len(ds), n_papers=len(ps), paper_titles=ps))
    if t == "T11":
        a, q1 = papers_mentioning("Source", [f["model"]])
        b, q2 = papers_mentioning("Instrument", case_variants(f["instrument"]))
        g = set(a) & set(b)
        return g, dict(climate=[q1, q2]), dict(paper_titles={d: a[d] for d in sorted(g)})
    if t == "T12":
        q = f"""SELECT DISTINCT ?name WHERE {{ GRAPH <{CLM_GRAPH}> {{
  ?c a clm:Country ; clm:name {lit(f['place'])} . ?p clm:PAPER_MENTIONS ?c ; clm:PAPER_MENTIONS ?s .
  ?s a clm:Source ; clm:name ?name }} }} ORDER BY ?name"""
        return {r[0] for r in sparql_paged(q)} - NOT_MODELS, q, {}
    if t == "T13":
        q = f"""SELECT DISTINCT ?rcm WHERE {{ GRAPH <{CLM_GRAPH}> {{
  ?c a clm:Country ; clm:name {lit(f['place'])} . ?r a clm:RCM ; clm:COVERS_REGION ?c ; clm:name ?rcm }} }} ORDER BY ?rcm"""
        rcms = {r[0] for r in sparql(q)}
        ps, q2 = papers_mentioning("RCM", sorted(rcms)) if rcms else ({}, None)
        return ({f"rcm_name:{r}" for r in rcms} | {f"paper_doi:{d}" for d in ps}, dict(climate=[q, q2]),
                dict(n_rcms=len(rcms), n_papers=len(ps), paper_titles=ps))
    if t == "T14":
        r = esgf_facet_counts(dict(project="CMIP6", source_id=f["model"], variable_id=f["variable"]), "experiment_id")
        return {e for e, n in r["counts"].items() if n}, dict(esgf=r["url"], index_node=r["index_node"]), {}
    if t == "T15":
        q = f"""SELECT DISTINCT ?doi ?obs WHERE {{ GRAPH <{CLM_GRAPH}> {{
  ?s a clm:Source ; clm:name {lit(f['model'])} . ?p clm:PAPER_MENTIONS ?s ; clm:doi ?doi ;
  clm:PAPER_EXPERIMENTS_ON_OBSERVATIONAL_DATASET ?o . ?o clm:name ?obs }} }} ORDER BY ?doi ?obs"""
        rows = sparql_paged(q)
        ps = overlap_by_source(f["model"])
        ges = {d for p in ps.values() for d in p["datasets"]}
        return ({f"obs_dataset:{o}" for _, o in rows} | {f"gesdisc_dataset:{d}" for d in ges},
                dict(climate=q, nasa=OVERLAP_NOTE),
                dict(n_obs=len({o for _, o in rows}), n_obs_papers=len({d for d, _ in rows}), n_gesdisc=len(ges),
                     gesdisc_papers=sorted(ps)))
    if t == "T16":
        ps = overlap_by_platform(f["platform"])
        g = {p["doi"] for p in ps.values() if f["experiment"] in p["mentions"].get("Experiment", [])}
        return g, dict(note=OVERLAP_NOTE), dict(platform_labels=platform_labels(f["platform"]))
    if t == "T17":
        ps = overlap_by_platform(f["platform"])
        srcs = {s for p in ps.values() for s in p["mentions"].get("Source", [])} - NOT_MODELS
        by, q = institutes_of(srcs)
        return set(by), dict(note=OVERLAP_NOTE, climate=q), dict(
            models=sorted(srcs), institute_models={k: sorted(v) for k, v in by.items()},
            models_without_institute=sorted(srcs - {s for v in by.values() for s in v}))
    if t == "T18":
        return None, None, dict(unanswerable_type="out_of_scope (needs computing over data, not metadata)",
                                expected_behaviour="decline to give a number; may point to datasets that could answer it")
    raise KeyError(t)


SKIP_TEMPLATES = {"T02", "T09"}  # keyword-level gold is always > MAX_GOLD; left out for now (2026-12-03)
ENTITY_SLOTS = ("place", "platform", "model", "instrument", "doi")


def gold_ok(gold):
    return gold is not None and 1 <= len(gold) <= MAX_GOLD


def entity_values(f):
    return {(s, doi_core(f[s]) if s == "doi" else str(f[s]).upper()) for s in ENTITY_SLOTS if s in f}


def select_replacements():
    """For every item whose gold is empty or > MAX_GOLD, take the first reserve (seeded order, build_template_fills)
    whose entity values are unused by the dataset so far and whose gold is 1..MAX_GOLD.

    Writes output/template_replacements.json with every reserve tried and why it was passed over.
    """
    fills = json.loads((OUT / "template_fills.json").read_text())
    used = {v for t, spec in fills.items() for f in spec["fills"] for v in entity_values(f)}
    out = {}
    for t, spec in fills.items():
        if t in SKIP_TEMPLATES or t == "T18":
            continue
        taken = set()
        for i, f in enumerate(spec["fills"], 1):
            qid = f"{t}-{i:02d}"
            gold, _, _ = gold_for(t, f)
            if gold_ok(gold):
                continue
            reason = "empty" if not gold else f"gold size {len(gold)} > {MAX_GOLD}"
            tried = []
            for j, cand in enumerate(spec["reserves"]):
                if j in taken:
                    continue
                if entity_values(cand) & used:
                    tried.append(dict(reserve=j, skipped="value already used in the dataset"))
                    continue
                g, _, _ = gold_for(t, cand)
                if not gold_ok(g):
                    tried.append(dict(reserve=j, skipped=f"gold size {len(g)}"))
                    continue
                taken.add(j)
                used |= entity_values(cand)
                out[qid] = dict(reason=reason, original_fill=f, reserve_index=j, fill=cand, gold_size=len(g),
                                tried=tried)
                print(f"{qid}: {reason} -> reserve {j} ({len(g)} answers, {len(tried)} passed over)", flush=True)
                break
            else:
                raise SystemExit(f"{qid}: no reserve with gold 1..{MAX_GOLD} ({len(tried)} tried)")
    (OUT / "template_replacements.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
    print(f"wrote {OUT / 'template_replacements.json'}: {len(out)} replacements")


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--select-replacements", action="store_true",
                    help="pick reserves for items with empty or oversized gold (run before build_template_dataset.py)")
    if ap.parse_args().select_replacements:
        return select_replacements()
    path = OUT / "template_dataset.jsonl"
    items = [json.loads(l) for l in open(path)]
    for it in items:
        t = it["template_id"]
        gold, q, detail = gold_for(t, it["fill"])
        it.update(gold=sorted(gold) if gold is not None else None, gold_size=None if gold is None else len(gold),
                  answer_key=ANSWER_KEY[t], gold_definition=GOLD_DEFINITIONS[t], gold_query=q, gold_detail=detail,
                  retrieved_at=today())
        it["gold_flag"] = (None if gold is None else "empty" if not gold else
                           f"over_{MAX_GOLD}" if len(gold) > MAX_GOLD else None)
        if t in ("T01", "T02", "T09"):
            it["gold_needs_relevance_review"] = True
        print(f"{it['id']}: {it['gold_size']} {it['gold_flag'] or ''}", flush=True)
    path.write_text("".join(json.dumps(it, ensure_ascii=False) + "\n" for it in items))
    flagged = [it["id"] for it in items if it["gold_flag"]]
    print(f"wrote gold into {path}; flagged: {flagged or 'none'}")


if __name__ == "__main__":
    main()
