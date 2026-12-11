"""
Retrieval tools the agents call.

Every tool returns a table: {title, source, columns, rows, query, note}.
Join-key columns use canonical names so merge.py can join tables across
graphs without the LLM copying values:
    paper_doi (lowercase bare DOI), instrument, platform, source_id,
    experiment_id, variable_id, gesdisc_keyword, dataset.

Tools are built per conversation (build_tools) so `from_table_id` arguments
can read rows of earlier tables instead of the model re-typing long DOI lists.
"""

import csv
import itertools
import json
import math
import re
from pathlib import Path
from typing import Optional

from esgf import CORDEX_FIELDS, esgf_dataset_search, esgf_file_search
from okn_client import OKNClient

SCRIPT_DIR = Path(__file__).resolve().parent
CROSSWALK_PATH = SCRIPT_DIR / "crosswalk" / "output" / "cf_gcmd_crosswalk.json"
# WGS84 bounds of the CORDEX domains; the ClimatePub4KG build made the RCM -COVERS_REGION-> edges from the same table.
CORDEX_DOMAINS_PATH = SCRIPT_DIR / "data" / "cordex_domains.csv"

CLM_GRAPH = "https://purl.org/okn/frink/kg/climatemodelskg"
GESDISC_GRAPH = "https://purl.org/okn/frink/kg/nasa-gesdisc-kg"
CLM = "https://climatepub4kg.github.io/ontology#"
GES = "https://purl.org/okn/frink/kg/nasa-gesdisc/schema/"
PREFIXES = f"""PREFIX clm: <{CLM}>
PREFIX ges: <{GES}>
PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>
PREFIX dct: <http://purl.org/dc/terms/>
PREFIX bibo: <http://purl.org/ontology/bibo/>
PREFIX schema: <https://schema.org/>
"""

REGION_TYPES = ["Country", "Country_Subdivision", "Continent", "No_Country_Region", "City"]  # lookup priority
CLM_ENTITY_TYPES = ["Variable", "Experiment", "Source", "RCM", "Domain", "Project", "Instrument", "Platform",
                    "ObservationalDataset", "Institute", "Activity"] + REGION_TYPES
ENTITY_COLUMN = dict(Variable="variable_id", Experiment="experiment_id", Source="source_id", RCM="rcm_name",
                     Domain="domain", Instrument="instrument", Platform="platform",
                     ObservationalDataset="observational_dataset", Institute="institute", Activity="activity")
DOI_BATCH = 100
DATASET_BATCH = 60  # dataset short names per VALUES block
MODEL_ROWS = 40

okn = OKNClient()


# ─── Helpers ─────────────────────────────────────────────────────────────────

def lit(value) -> str:
    """SPARQL string literal (JSON escaping is valid SPARQL escaping)."""
    return json.dumps(str(value))


def doi_core(doi: str) -> str:
    return re.sub(r"^(https?://)?(dx\.)?doi\.org/", "", str(doi).strip(), flags=re.I).strip().lower()


def iri_safe(text: str) -> bool:
    return not re.search(r'[\s<>"{}|^`\\]', text)


def table(title: str, source: str, columns: list[str], rows: list[list], query: str | None = None,
          note: str | None = None) -> dict:
    return dict(title=title, source=source, columns=columns, rows=rows, query=query, note=note)


def sparql_table(title: str, source: str, query: str, note: str | None = None) -> dict:
    columns, rows = okn.sparql(PREFIXES + query)
    return table(title, source, columns, rows, PREFIXES + query, note)


def name_variants(names: list[str]) -> str:
    """SPARQL literals for common casings of each name (AIRS, airs, Aqua, …)."""
    variants = set()
    for name in names:
        name = name.strip()
        variants |= {name, name.upper(), name.lower(), name.title(), name[:1].upper() + name[1:]}
    return " ".join(lit(v) for v in sorted(variants) if v)


def resolve_iris(graph: str, klass: str, label_predicate: str, names: list[str]) -> list[str]:
    """IRIs of `klass` nodes whose label is one of `names` (common casings).

    Exact literals hit the index; LCASE filters make QLever scan and time out.
    """
    _, rows = okn.sparql(PREFIXES + f"""SELECT DISTINCT ?e WHERE {{ GRAPH <{graph}> {{
  VALUES ?n {{ {name_variants(names)} }} ?e {label_predicate} ?n ; a {klass} }} }} LIMIT 50""")
    return [r[0] for r in rows]


def type_values(types: list[str]) -> str:
    unknown = [t for t in types if t not in CLM_ENTITY_TYPES]
    if unknown:
        raise ValueError(f"unknown entity types {unknown}; use {CLM_ENTITY_TYPES}")
    return " ".join(f"clm:{t}" for t in types)


def load_crosswalk() -> dict[str, list[dict]]:
    if not CROSSWALK_PATH.exists():
        return {}
    index = {}
    for record in json.loads(CROSSWALK_PATH.read_text()):
        keys = {v["name"].lower() for v in record["variables"]}
        if record["cf_standard_name"]:
            keys.add(record["cf_standard_name"].lower())
        for key in keys:
            index.setdefault(key, []).append(record)
    return index


CROSSWALK = load_crosswalk()


def load_cordex_domains() -> dict[str, dict]:
    if not CORDEX_DOMAINS_PATH.exists():
        return {}
    with CORDEX_DOMAINS_PATH.open() as f:
        return {r["CORDEX_domain"]: {k: float(r[k]) for k in ("north", "south", "east", "west")}
                for r in csv.DictReader(f)}


CORDEX_DOMAINS = load_cordex_domains()


def number(value) -> float | None:
    try:
        x = float(value)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(x) else x


def lon_in(lon: float, west: float, east: float) -> bool:
    """Longitude within [west, east], allowing either -180..180 or 0..360 and ranges across the antimeridian."""
    lon, west, east = lon % 360, west % 360, east % 360
    return west <= lon <= east if west <= east else lon >= west or lon <= east


def domain_coverage(domain: str, box: dict | None) -> str:
    """How a CORDEX domain covers a region box (north/south/east/west; a point has north == south).

    full: the whole box is inside the domain; partial: its centre is; none; unknown: no coordinates.
    """
    d = CORDEX_DOMAINS.get(domain)
    if d is None or box is None:
        return "unknown"
    inside = lambda lat, lon: d["south"] <= lat <= d["north"] and lon_in(lon, d["west"], d["east"])
    corners = [(lat, lon) for lat in (box["south"], box["north"]) for lon in (box["west"], box["east"])]
    if all(inside(*c) for c in corners):
        return "full"
    centre_lon = (box["west"] + box["east"]) / 2 if box["west"] <= box["east"] else (box["west"] + box["east"] + 360) / 2
    return "partial" if inside((box["south"] + box["north"]) / 2, centre_lon) else "none"


def model_view(t: dict) -> dict:
    """What the LLM sees of a table: capped rows, truncated cells."""
    rows = [[(c[:300] + "…") if isinstance(c, str) and len(c) > 300 else c for c in r] for r in t["rows"][:MODEL_ROWS]]
    return dict(table_id=t["id"], title=t["title"], source=t["source"], row_count=len(t["rows"]),
                rows_shown_to_you=len(rows), columns=t["columns"], rows=rows, note=t.get("note"))


# ─── Tools ───────────────────────────────────────────────────────────────────

def build_tools(tables: list[dict]) -> dict[str, list]:
    """Tool functions per agent. `tables` is the conversation's table list."""

    def column_values(table_id: int, column: str) -> list[str]:
        if table_id < 0 or table_id >= len(tables):
            raise ValueError(f"no table T{table_id}")
        t = tables[table_id]
        if column not in t["columns"]:
            raise ValueError(f"T{table_id} has no {column} column (columns: {t['columns']})")
        i = t["columns"].index(column)
        return list(dict.fromkeys(str(r[i]) for r in t["rows"] if r[i] not in (None, "")))

    # ── ClimatePub4KG ────────────────────────────────────────────────────────

    def climate_find_entities(name: str, entity_type: str = "") -> dict:
        """Find ClimatePub4KG entities whose name (or variable long name) contains `name`, case-insensitive.

        Use it to resolve user wording to exact graph names before other tools.

        Args:
            name: Text to search for, e.g. "precip", "AIRS", "historical", "CESM2".
            entity_type: One of Variable, Experiment, Source (global climate models and reanalyses),
                RCM (regional climate models), Domain (CORDEX domains), Project, Instrument, Platform,
                ObservationalDataset, Institute, Activity, or a region type: Country,
                Country_Subdivision, Continent, No_Country_Region, City. Empty searches
                Variable, Experiment, Source, RCM, Instrument and Platform.
        """
        types = [entity_type] if entity_type else ["Variable", "Experiment", "Source", "RCM", "Instrument", "Platform"]
        needle = lit(name.lower())
        query = f"""SELECT ?entity_type ?name (SAMPLE(?ln) AS ?long_name) WHERE {{ GRAPH <{CLM_GRAPH}> {{
  VALUES ?t {{ {type_values(types)} }}
  ?e a ?t ; clm:name ?name .
  OPTIONAL {{ ?e clm:variable_long_name ?ln }}
  FILTER(CONTAINS(LCASE(STR(?name)), {needle}) || CONTAINS(LCASE(STR(COALESCE(?ln, ""))), {needle}))
  BIND(STRAFTER(STR(?t), "#") AS ?entity_type) }} }}
GROUP BY ?entity_type ?name ORDER BY STRLEN(STR(?name)) LIMIT 40"""
        return sparql_table(f"ClimatePub4KG entities matching '{name}'", "climatepub4kg", query)

    def climate_models_for_variable(variable_id: str, experiment_id: str = "") -> dict:
        """Climate models (Source nodes; CMIP source_id) that produce a variable, optionally only models used in an experiment.

        Links are model-level (the model produces the variable and ran the experiment); confirm
        the actual runs with esgf_search.

        Args:
            variable_id: CMIP variable short name, e.g. "pr", "tas", "tos".
            experiment_id: Optional experiment name, e.g. "historical", "ssp585".
        """
        experiment_filter = f"?s clm:USED_IN_EXPERIMENT ?ef . ?ef clm:name {lit(experiment_id)} ." if experiment_id else ""
        query = f"""SELECT ?source_id ({lit(variable_id)} AS ?variable_id) (COUNT(DISTINCT ?exp) AS ?n_experiments)
       (GROUP_CONCAT(DISTINCT ?exp; separator=", ") AS ?experiments) WHERE {{ GRAPH <{CLM_GRAPH}> {{
  ?v a clm:Variable ; clm:name {lit(variable_id)} .
  ?s clm:PRODUCES_VARIABLE ?v ; clm:name ?source_id .
  {experiment_filter}
  OPTIONAL {{ ?s clm:USED_IN_EXPERIMENT ?e . ?e clm:name ?exp }} }} }}
GROUP BY ?source_id ORDER BY DESC(?n_experiments) LIMIT 300"""
        t = sparql_table(f"Models producing {variable_id}" + (f" in {experiment_id}" if experiment_id else ""),
                         "climatepub4kg", query, note="Model-level links from ESGF metadata.")
        i = t["columns"].index("experiments")
        for row in t["rows"]:
            experiments = str(row[i]).split(", ")
            if len(experiments) > 12:
                row[i] = ", ".join(experiments[:12]) + f", … (+{len(experiments) - 12})"
        return t

    def climate_rcms_for_region(region: str, variable_id: str = "", experiment_id: str = "") -> dict:
        """Regional climate models (RCM nodes, e.g. CORDEX) covering a place, one row per RCM.

        Follows RCM -COVERS_REGION-> region, then lists the RCM's CORDEX domains (COVERS_DOMAIN) whose WGS84
        bounds cover the region. The rcm_name and domains columns feed esgf_cordex_search (pass this table's id).

        Args:
            region: Place name as in the graph, e.g. "Nepal", "Bavaria", "Africa", "Kathmandu".
                Countries are preferred over subdivisions, continents, other regions and cities.
            variable_id: Optional CMIP/CORDEX variable name the RCM must produce, e.g. "tas", "pr".
            experiment_id: Optional experiment the RCM must be used in, e.g. "historical", "rcp85".
        """
        _, found = okn.sparql(PREFIXES + f"""SELECT ?c ?region ?region_type ?north ?south ?east ?west ?lat ?lon WHERE {{
  GRAPH <{CLM_GRAPH}> {{
  VALUES ?region {{ {name_variants([region])} }}
  VALUES ?t {{ {type_values(REGION_TYPES)} }}
  ?c clm:name ?region ; a ?t .
  OPTIONAL {{ ?c clm:north ?north ; clm:south ?south ; clm:east ?east ; clm:west ?west }}
  OPTIONAL {{ ?c clm:latitude ?lat ; clm:longitude ?lon }}
  BIND(STRAFTER(STR(?t), "#") AS ?region_type) }} }} LIMIT 50""")
        columns = ["rcm_name", "domains", "domain_coverage", "region", "region_type", "driving_models",
                   "experiments", "projects", "produces_variable"]
        if not found:
            return table(f"RCMs covering {region}", "climatepub4kg", columns, [],
                         note=f"No region named {region!r} (types {REGION_TYPES}); try climate_find_entities.")
        best = min(REGION_TYPES.index(r[2]) for r in found)
        regions = {}
        for iri, name, kind, north, south, east, west, lat, lon in found:
            if REGION_TYPES.index(kind) != best:
                continue
            north, south, east, west, lat, lon = map(number, (north, south, east, west, lat, lon))
            box = None
            if None not in (north, south, east, west) and north >= south:
                box = dict(north=north, south=south, east=east, west=west)
            elif None not in (lat, lon):
                box = dict(north=lat, south=lat, east=lon, west=lon)
            regions[iri] = dict(name=name, type=kind, box=box)

        query = f"""SELECT ?c ?rcm_name ?relation ?value WHERE {{ GRAPH <{CLM_GRAPH}> {{
  VALUES ?c {{ {' '.join(f'<{c}>' for c in regions)} }}
  ?r clm:COVERS_REGION ?c ; a clm:RCM ; clm:name ?rcm_name .
  VALUES ?p {{ clm:COVERS_DOMAIN clm:PART_OF_PROJECT clm:DRIVEN_BY_SOURCE clm:USED_IN_EXPERIMENT clm:PRODUCES_VARIABLE }}
  ?r ?p ?x . ?x clm:name ?value .
  BIND(STRAFTER(STR(?p), "#") AS ?relation) }} }} LIMIT 50000"""
        _, links = okn.sparql(PREFIXES + query)
        rcms = {}
        for iri, rcm, relation, value in links:
            rcms.setdefault((iri, rcm), {}).setdefault(relation, set()).add(value)

        rows, dropped, uncovered = [], [], []
        for (iri, rcm), rel in sorted(rcms.items(), key=lambda kv: kv[0][1]):
            if variable_id and variable_id not in rel.get("PRODUCES_VARIABLE", set()):
                dropped.append(f"{rcm} (no {variable_id})")
                continue
            if experiment_id and experiment_id not in rel.get("USED_IN_EXPERIMENT", set()):
                dropped.append(f"{rcm} (not in {experiment_id})")
                continue
            region_info = regions[iri]
            covering = [(d, domain_coverage(d, region_info["box"])) for d in sorted(rel.get("COVERS_DOMAIN", set()))]
            covering = [(d, c) for d, c in covering if c != "none"]
            if not covering:
                uncovered.append(rcm)
            rows.append([rcm, ", ".join(d for d, _ in covering) or None,
                         ", ".join(f"{d}: {c}" for d, c in covering) or None, region_info["name"], region_info["type"],
                         ", ".join(sorted(rel.get("DRIVEN_BY_SOURCE", set()))),
                         ", ".join(sorted(rel.get("USED_IN_EXPERIMENT", set()))),
                         ", ".join(sorted(rel.get("PART_OF_PROJECT", set()))),
                         variable_id if variable_id else None])
        note = (f"Exactly {len({r[0] for r in rows})} RCMs are linked to {region} by COVERS_REGION"
                + (f" and produce {variable_id}" if variable_id else "") + ", one row each: "
                + ", ".join(sorted({r[0] for r in rows})) + ". domains lists the RCM's CORDEX domains covering the "
                "region; domain_coverage compares the region with each domain's WGS84 bounds (full: whole region "
                "inside; partial: its centre; unknown: no coordinates, so all of the RCM's domains are kept).")
        if len(regions) > 1:
            note += f" {len(regions)} {regions[next(iter(regions))]['type']} nodes share this name."
        if dropped:
            note += " Excluded: " + ", ".join(dropped) + "."
        if uncovered:
            note += " No domain of " + ", ".join(uncovered) + " matched the region's coordinates."
        return table(f"RCMs covering {region}" + (f" producing {variable_id}" if variable_id else ""),
                     "climatepub4kg", columns, rows, PREFIXES + query, note)

    def climate_papers_mentioning(names: list[str], entity_type: str) -> dict:
        """Climate papers in ClimatePub4KG that mention any of the named entities (exact name, case-insensitive).

        Args:
            names: Entity names, e.g. ["AIRS"], ["Aqua"], ["TRMM", "GPM"], ["CESM2"].
            entity_type: Instrument, Platform, Source, RCM, Experiment, Variable or ObservationalDataset.
        """
        column = ENTITY_COLUMN.get(entity_type, "entity")
        entities = resolve_iris(CLM_GRAPH, type_values([entity_type]), "clm:name", names)
        if not entities:
            return table(f"ClimatePub4KG papers mentioning {', '.join(names)}", "climatepub4kg",
                         ["paper_doi", "title", "year", column], [], note=f"No {entity_type} named {names}.")
        query = f"""SELECT DISTINCT ?paper_doi ?title ?year (?n AS ?{column}) WHERE {{ GRAPH <{CLM_GRAPH}> {{
  VALUES ?e {{ {' '.join(f'<{e}>' for e in entities)} }}
  ?e clm:name ?n .
  ?p clm:PAPER_MENTIONS ?e ; clm:doi ?doi ; clm:title ?title .
  OPTIONAL {{ ?p clm:publication_year ?year }}
  BIND(LCASE(REPLACE(STR(?doi), "^https?://(dx\\\\.)?doi\\\\.org/", "")) AS ?paper_doi) }} }}
ORDER BY DESC(?year) LIMIT 400"""
        t = sparql_table(f"ClimatePub4KG papers mentioning {', '.join(names)}", "climatepub4kg", query)
        if len(t["rows"]) >= 400:
            t["note"] = "Limited to the 400 most recent papers."
        return t

    def climate_paper_entities(dois: Optional[list[str]] = None, from_table_id: int = -1,
                               entity_types: Optional[list[str]] = None) -> dict:
        """Entities (models, experiments, variables, instruments, platforms) that specific papers mention.

        Args:
            dois: Paper DOIs. Leave empty when using from_table_id.
            from_table_id: Id of an earlier table with a paper_doi column; its DOIs are used.
            entity_types: Subset of Source, Experiment, Variable, Instrument, Platform,
                ObservationalDataset. Defaults to Source, Experiment, Variable.
        """
        cores = [doi_core(d) for d in (dois or [])]
        if from_table_id >= 0:
            cores += [doi_core(d) for d in column_values(from_table_id, "paper_doi")]
        cores = list(dict.fromkeys(c for c in cores if c))
        if not cores:
            raise ValueError("no DOIs given")
        types = entity_types or ["Source", "Experiment", "Variable"]
        rows, query = [], None
        for start in range(0, len(cores), DOI_BATCH):
            values = " ".join(lit(f"https://doi.org/{c}") for c in cores[start:start + DOI_BATCH])
            query = f"""SELECT DISTINCT ?paper_doi ?title ?entity_type ?name WHERE {{ GRAPH <{CLM_GRAPH}> {{
  VALUES ?doi {{ {values} }}
  ?p clm:doi ?doi ; clm:title ?title ; clm:PAPER_MENTIONS ?e .
  VALUES ?t {{ {type_values(types)} }}
  ?e a ?t ; clm:name ?name .
  BIND(STRAFTER(STR(?t), "#") AS ?entity_type)
  BIND(LCASE(REPLACE(STR(?doi), "^https?://(dx\\\\.)?doi\\\\.org/", "")) AS ?paper_doi) }} }}"""
            columns, batch = okn.sparql(PREFIXES + query)
            rows += batch
        # Canonical key columns (filled for the matching type) let merge.py join on them.
        canonical = ["source_id", "experiment_id", "variable_id", "instrument", "platform"]
        column_of = dict(Source="source_id", Experiment="experiment_id", Variable="variable_id",
                         Instrument="instrument", Platform="platform")
        rows = [r + [r[3] if column_of.get(r[2]) == c else None for c in canonical] for r in rows]
        return table(f"Entities mentioned by {len(cores)} paper(s)", "climatepub4kg",
                     ["paper_doi", "title", "entity_type", "name"] + canonical, rows, PREFIXES + query)

    def climate_sparql(query: str) -> dict:
        """Run a custom read-only SPARQL SELECT over ClimatePub4KG. Use only when no other tool fits.

        The query must scope patterns with GRAPH <https://purl.org/okn/frink/kg/climatemodelskg> and
        bind a LIMIT. Prefixes clm:, rdfs:, schema: are predeclared. Entity labels are clm:name (singular);
        there is no clm:names property, never use it.

        Args:
            query: SPARQL SELECT query.
        """
        return sparql_table("Custom ClimatePub4KG query", "climatepub4kg", query)

    def crosswalk_variable_to_gcmd(variable: str) -> dict:
        """Curated crosswalk from a climate-model variable to GCMD Science Keywords and NASA GES-DISC keywords.

        Returns GCMD keyword paths plus gesdisc_keyword: the GES-DISC keyword label where datasets are
        actually tagged, to pass to nasa_datasets_by_keyword. gesdisc_specific_keyword is the most
        specific matching GES-DISC keyword (often has no datasets because GES-DISC tagging is coarse).

        Args:
            variable: CMIP variable short name (e.g. "pr", "tas") or CF standard name (e.g. "precipitation_flux").
        """
        records = CROSSWALK.get(variable.lower(), [])
        rows = []
        for record in records:
            names = [v["name"] for v in record["variables"]]
            variable_id = variable if variable in names else (names[0] if len(names) == 1 else variable)
            for m in record["mappings"]:
                llm = next((s for s in m["sources"] if s["source"] == "llm"), {})
                rows.append([variable_id, record["cf_standard_name"], m["gcmd_path"],
                             "+".join(sorted({s["source"] for s in m["sources"]})),
                             llm.get("match_type", "broader"), llm.get("confidence"),
                             m["gesdisc_label"], m["gesdisc_dataset_anchor_label"], m["gesdisc_dataset_anchor_datasets"]])
        return table(f"CF → GCMD crosswalk for {variable}", "crosswalk",
                     ["variable_id", "cf_standard_name", "gcmd_path", "mapping_source", "match_type", "confidence",
                      "gesdisc_specific_keyword", "gesdisc_keyword", "gesdisc_datasets"], rows,
                     note="Sources: nvs = NERC Vocabulary Server P07→P64; llm = model-assisted mapping.")

    # ── NASA GES-DISC ────────────────────────────────────────────────────────

    def nasa_datasets_by_keyword(keywords: list[str], text_filter: str = "", daac_filter: str = "",
                                 limit: int = 60) -> dict:
        """NASA GES-DISC KG datasets tagged with GCMD Science Keyword labels.

        Args:
            keywords: GES-DISC keyword labels, e.g. ["PRECIPITATION"] (use gesdisc_keyword from the crosswalk).
            text_filter: Keep datasets whose short or long name contains any of these '|'-separated
                terms, case-insensitive, e.g. "IMERG|TRMM|GPCP".
            daac_filter: Keep datasets whose DAAC contains this text, e.g. "GESDISC".
            limit: Maximum datasets.
        """
        values = " ".join(lit(k.upper()) for k in keywords)
        filters = []
        if text_filter:
            terms = [t.strip().lower() for t in text_filter.split("|") if t.strip()]
            filters.append("FILTER(" + " || ".join(f'CONTAINS(LCASE(CONCAT(?dataset, " ", ?long_name)), {lit(t)})' for t in terms) + ")")
        if daac_filter:
            filters.append(f"FILTER(CONTAINS(LCASE(?daac), {lit(daac_filter.lower())}))")
        query = f"""SELECT ?gesdisc_keyword ?dataset ?long_name ?dataset_doi ?daac
       (GROUP_CONCAT(DISTINCT ?plat; separator=", ") AS ?platforms) (SAMPLE(?s) AS ?start) (SAMPLE(?e) AS ?end)
WHERE {{ GRAPH <{GESDISC_GRAPH}> {{
  VALUES ?gesdisc_keyword {{ {values} }}
  ?k a ges:ScienceKeyword ; rdfs:label ?gesdisc_keyword .
  ?d ges:HAS_SCIENCEKEYWORD ?k ; rdfs:label ?dataset ; dct:subject ?long_name ; bibo:doi ?doi_iri ; ges:daac ?daac .
  {' '.join(filters)}
  OPTIONAL {{ ?d ges:HAS_PLATFORM ?pl . ?pl rdfs:label ?plat }}
  OPTIONAL {{ ?d schema:startDate ?s }} OPTIONAL {{ ?d schema:endDate ?e }}
  BIND(STR(?doi_iri) AS ?dataset_doi) }} }}
GROUP BY ?gesdisc_keyword ?dataset ?long_name ?dataset_doi ?daac ORDER BY ?dataset LIMIT {int(limit)}"""
        t = sparql_table(f"NASA KG datasets tagged {', '.join(keywords)}" + (f" ({text_filter})" if text_filter else ""),
                         "nasa-gesdisc", query)
        if len(t["rows"]) >= int(limit):
            t["note"] = f"Limited to {int(limit)} datasets; more match."
        return t

    def nasa_datasets_for_instruments(names: list[str], entity_type: str = "Instrument",
                                      name_must_appear: bool = True, limit: int = 80) -> dict:
        """NASA GES-DISC datasets from satellite instruments or platforms (GCMD names).

        GES-DISC links datasets to platforms and instruments to platforms, so for an instrument the
        platform's other sensors' datasets come along; name_must_appear=True keeps datasets whose
        name mentions the instrument.

        Args:
            names: e.g. ["AIRS"], ["MODIS"], ["Aqua"], ["TRMM", "GPM"].
            entity_type: "Instrument" or "Platform".
            name_must_appear: For instruments, require the name in the dataset short or long name.
            limit: Maximum datasets.
        """
        klass = "ges:Platform" if entity_type == "Platform" else "ges:Instrument"
        entities = " ".join(f"<{e}>" for e in resolve_iris(GESDISC_GRAPH, klass, "rdfs:label", names))
        if not entities:
            return table(f"NASA KG datasets for {entity_type.lower()} {', '.join(names)}", "nasa-gesdisc",
                         [entity_type.lower(), "dataset"], [], note=f"No NASA KG {entity_type} named {names}.")
        if entity_type == "Platform":
            pattern = f"""VALUES ?pl {{ {entities} }}
  ?pl rdfs:label ?platform .
  ?d ges:HAS_PLATFORM ?pl ."""
            select = "?platform"
        else:
            name_filter = 'FILTER(CONTAINS(UCASE(CONCAT(?dataset, " ", ?long_name)), UCASE(?instrument)))' if name_must_appear else ""
            pattern = f"""VALUES ?i {{ {entities} }}
  ?i rdfs:label ?instrument .
  ?pl ges:HAS_INSTRUMENT ?i ; rdfs:label ?platform .
  ?d ges:HAS_PLATFORM ?pl ."""
            select = "?instrument ?platform"
        if entity_type == "Platform":
            name_filter = ""
        query = f"""SELECT DISTINCT {select} ?dataset ?long_name ?dataset_doi ?daac ?start ?end WHERE {{ GRAPH <{GESDISC_GRAPH}> {{
  {pattern}
  ?d rdfs:label ?dataset ; dct:subject ?long_name ; bibo:doi ?doi_iri ; ges:daac ?daac .
  {name_filter}
  OPTIONAL {{ ?d schema:startDate ?start }} OPTIONAL {{ ?d schema:endDate ?end }}
  BIND(STR(?doi_iri) AS ?dataset_doi) }} }}
ORDER BY ?dataset LIMIT {int(limit)}"""
        return sparql_table(f"NASA KG datasets for {entity_type.lower()} {', '.join(names)}", "nasa-gesdisc", query)

    def nasa_datasets_used_by_papers(dois: Optional[list[str]] = None, from_table_id: int = -1) -> dict:
        """NASA GES-DISC datasets that publications used (USES_DATASET), matched on paper DOI.

        Args:
            dois: Paper DOIs. Leave empty when using from_table_id.
            from_table_id: Id of an earlier table with a paper_doi column (e.g. from climate_papers_mentioning).
        """
        cores = [doi_core(d) for d in (dois or [])]
        if from_table_id >= 0:
            cores += [doi_core(d) for d in column_values(from_table_id, "paper_doi")]
        cores = list(dict.fromkeys(c for c in cores if c and iri_safe(c)))
        if not cores:
            raise ValueError("no DOIs given")
        rows, query = [], None
        for start in range(0, len(cores), DOI_BATCH):
            # GES-DISC DOI IRIs have mixed case (10.1007/S10980-…), so try case variants.
            iris = {f"<http://dx.doi.org/{v}>" for c in cores[start:start + DOI_BATCH] for v in (c, c.upper())}
            query = f"""SELECT DISTINCT ?pdoi ?publication_title ?dataset ?long_name ?dataset_doi ?daac WHERE {{ GRAPH <{GESDISC_GRAPH}> {{
  VALUES ?pdoi {{ {' '.join(sorted(iris))} }}
  ?pub bibo:doi ?pdoi ; ges:USES_DATASET ?d .
  OPTIONAL {{ ?pub schema:title ?publication_title }}
  ?d rdfs:label ?dataset ; dct:subject ?long_name ; bibo:doi ?doi_iri ; ges:daac ?daac .
  BIND(STR(?doi_iri) AS ?dataset_doi) }} }}"""
            _, batch = okn.sparql(PREFIXES + query)
            rows += [[doi_core(r[0])] + r[1:] for r in batch]
        return table(f"NASA KG datasets used by {len(cores)} paper(s)", "nasa-gesdisc",
                     ["paper_doi", "publication_title", "dataset", "long_name", "dataset_doi", "daac"], rows,
                     PREFIXES + query, note=f"{len({r[0] for r in rows})} of {len(cores)} papers have USES_DATASET links.")

    def nasa_publications_using_datasets(datasets: Optional[list[str]] = None, from_table_id: int = -1,
                                         limit: int = 1000) -> dict:
        """Publications that used given GES-DISC datasets. Their paper_doi joins to ClimatePub4KG.

        Args:
            datasets: GES-DISC dataset short names, e.g. ["GPM_3IMERGDF", "TRMM_3B43"]. Leave empty when using
                from_table_id.
            from_table_id: Id of an earlier table with a dataset column (e.g. from nasa_datasets_for_instruments);
                all its datasets are used.
            limit: Maximum rows in total.
        """
        names = list(datasets or [])
        if from_table_id >= 0:
            names += column_values(from_table_id, "dataset")
        names = list(dict.fromkeys(str(d) for d in names if d))
        if not names:
            raise ValueError("no datasets given")
        rows, query, columns = [], None, ["dataset", "paper_doi", "title", "year"]
        for start in range(0, len(names), DATASET_BATCH):
            values = " ".join(lit(d) for d in names[start:start + DATASET_BATCH])
            query = f"""SELECT DISTINCT ?dataset ?paper_doi ?title ?year WHERE {{ GRAPH <{GESDISC_GRAPH}> {{
  VALUES ?dataset {{ {values} }}
  ?d rdfs:label ?dataset ; a ges:Dataset .
  ?pub ges:USES_DATASET ?d ; bibo:doi ?doi_iri .
  OPTIONAL {{ ?pub schema:title ?title }} OPTIONAL {{ ?pub <http://www.w3.org/2006/time#year> ?year }}
  BIND(LCASE(REPLACE(STR(?doi_iri), "^https?://(dx\\\\.)?doi\\\\.org/", "")) AS ?paper_doi) }} }}
LIMIT {int(limit) - len(rows)}"""
            columns, batch = okn.sparql(PREFIXES + query)
            rows += batch
            if len(rows) >= limit:
                break
        shown = ", ".join(names[:5]) + (f" and {len(names) - 5} more" if len(names) > 5 else "")
        note = f"{len({r[1] for r in rows})} publications for {len(names)} datasets"
        if len(rows) >= limit:
            note += f"; limited to {limit} rows"
        return table(f"Publications using {shown}", "nasa-gesdisc", columns, rows, PREFIXES + query, note=note)

    def nasa_sparql(query: str) -> dict:
        """Run a custom read-only SPARQL SELECT over the NASA GES-DISC KG. Use only when no other tool fits.

        The query must scope patterns with GRAPH <https://purl.org/okn/frink/kg/nasa-gesdisc-kg> and bind
        a LIMIT. Prefixes ges:, rdfs:, dct:, bibo:, schema: are predeclared. Labels here are rdfs:label;
        there is no names property, never use it.

        Args:
            query: SPARQL SELECT query.
        """
        return sparql_table("Custom NASA KG query", "nasa-gesdisc", query)

    # ── ESGF ─────────────────────────────────────────────────────────────────

    def esgf_search(variable_id: str, experiment_id: str = "", source_ids: Optional[list[str]] = None,
                    from_table_id: int = -1, frequency: str = "", table_id: str = "", limit: int = 40) -> dict:
        """Search ESGF for CMIP6 datasets (latest, non-replica) matching facets.

        Args:
            variable_id: CMIP variable, e.g. "pr".
            experiment_id: e.g. "historical".
            source_ids: Model source_ids to restrict to. Leave empty to use from_table_id or all models.
            from_table_id: Id of an earlier table with a source_id column; its models are used (max 60).
            frequency: e.g. "mon", "day".
            table_id: CMIP table, e.g. "Amon", "Omon", "day".
            limit: Maximum datasets listed (per-model counts cover all matches).
        """
        models = list(source_ids or [])
        if from_table_id >= 0:
            models += column_values(from_table_id, "source_id")
        models = list(dict.fromkeys(models))[:60]
        facets = dict(project=["CMIP6"], variable_id=[variable_id], experiment_id=[experiment_id],
                      source_id=models, frequency=[frequency], table_id=[table_id])
        result = esgf_dataset_search(facets, limit=limit)
        first = lambda v: v[0] if isinstance(v, list) and v else v
        rows = []
        for doc in result["docs"]:
            rows.append([doc["id"].split("|")[0], first(doc.get("source_id")), first(doc.get("experiment_id")),
                         first(doc.get("variable_id")), first(doc.get("table_id")), first(doc.get("member_id")),
                         first(doc.get("grid_label")), doc.get("version"), doc.get("data_node"),
                         doc.get("number_of_files"), round((doc.get("size") or 0) / 1e9, 3), doc["id"]])
        counts = ", ".join(f"{k}: {v}" for k, v in sorted(result["source_counts"].items(), key=lambda kv: -kv[1]))
        return table(f"ESGF CMIP6 datasets: {variable_id}" + (f" / {experiment_id}" if experiment_id else ""), "esgf",
                     ["dataset_id", "source_id", "experiment_id", "variable_id", "table_id", "member_id",
                      "grid_label", "version", "data_node", "files", "size_gb", "esgf_id"], rows, query=result["url"],
                     note=f"{result['total']} matching dataset records (counting replica copies) on "
                          f"{result['index_node']}; listed datasets are de-duplicated; records per model: {counts}")

    def esgf_model_availability(experiment_id: str = "", variable_id: str = "",
                                source_ids: Optional[list[str]] = None, from_table_id: int = -1,
                                table_id: str = "") -> dict:
        """Which models have CMIP6 datasets on ESGF (latest, non-replica): one row per model with a dataset count.

        Use this to answer whether or which models have runs; use esgf_search to list individual datasets.

        Args:
            experiment_id: e.g. "historical". Empty means any experiment.
            variable_id: e.g. "pr". Empty means any variable. Do not invent one.
            source_ids: Models to check. Leave empty to use from_table_id, or to list every model.
            from_table_id: Id of an earlier table with a source_id column; its models are checked (max 60).
            table_id: CMIP table such as "Amon". Empty means any.
        """
        models = list(source_ids or [])
        if from_table_id >= 0:
            models += column_values(from_table_id, "source_id")
        models = list(dict.fromkeys(models))[:60]
        result = esgf_dataset_search(dict(project=["CMIP6"], experiment_id=[experiment_id], variable_id=[variable_id],
                                          source_id=models, table_id=[table_id]), limit=0)
        counts = result["source_counts"]
        names = models or sorted(counts, key=lambda m: -counts[m])
        rows = [[m, experiment_id or "(any)", variable_id or "(any)", table_id or "(any)", counts.get(m, 0)] for m in names]
        with_runs = sum(1 for r in rows if r[4])
        return table("ESGF CMIP6 availability by model" + (f": {experiment_id}" if experiment_id else "")
                     + (f" / {variable_id}" if variable_id else ""), "esgf",
                     ["source_id", "experiment_id", "variable_id", "table_id", "esgf_dataset_records"], rows,
                     query=result["url"],
                     note=f"{with_runs} of {len(rows)} models have matching datasets on {result['index_node']} "
                          f"({result['total']} dataset records, counting replica copies). Names that are not CMIP6 "
                          f"source_ids (e.g. reanalyses) show 0.")

    def esgf_cordex_search(variable_id: str, rcm_names: Optional[list[str]] = None, domains: Optional[list[str]] = None,
                           from_table_id: int = -1, experiment_id: str = "", time_frequency: str = "",
                           driving_model: str = "", limit: int = 40) -> dict:
        """Search ESGF for CORDEX (regional climate model) datasets: rcm_name, domain, driving model, experiment.

        Args:
            variable_id: CORDEX variable, e.g. "tas", "pr".
            rcm_names: RCM names, e.g. ["REMO2015", "RegCM4-4"]. Leave empty when using from_table_id.
            domains: CORDEX domains, e.g. ["WAS-22", "WAS-44"]. Leave empty when using from_table_id.
            from_table_id: Id of an earlier table with rcm_name and domains columns (e.g. climate_rcms_for_region);
                only its RCM x domain pairs are searched.
            experiment_id: e.g. "historical", "rcp85", "evaluation".
            time_frequency: e.g. "mon", "day", "3hr".
            driving_model: Global model driving the RCM, e.g. "MPI-M-MPI-ESM-LR", "ECMWF-ERAINT".
            limit: Maximum datasets listed (per-RCM counts cover all matches).
        """
        rcms, doms, pairs = list(rcm_names or []), list(domains or []), set()
        if from_table_id >= 0:
            rcms += column_values(from_table_id, "rcm_name")
            t = tables[from_table_id]
            column = next((c for c in ("domains", "domain") if c in t["columns"]), None)
            if column:  # comma-separated in climate_rcms_for_region tables
                ri, di = t["columns"].index("rcm_name"), t["columns"].index(column)
                pairs = {(r[ri], d.strip()) for r in t["rows"] if r[ri] and r[di] for d in str(r[di]).split(",")}
                doms += sorted({d for _, d in pairs})
        rcms, doms = list(dict.fromkeys(rcms)), list(dict.fromkeys(doms))
        facets = dict(project=["CORDEX"], variable=[variable_id], rcm_name=rcms, domain=doms,
                      experiment=[experiment_id], time_frequency=[time_frequency], driving_model=[driving_model])
        # Fetch every match: the RCM x domain pair filter below runs client-side.
        result = esgf_dataset_search(facets, limit=1000, fields=CORDEX_FIELDS, count_facet="rcm_name")
        first = lambda v: v[0] if isinstance(v, list) and v else v
        docs = [d for d in result["docs"]
                if not pairs or (first(d.get("rcm_name")), first(d.get("domain"))) in pairs]
        counts = {}
        for d in docs:
            counts[first(d.get("rcm_name"))] = counts.get(first(d.get("rcm_name")), 0) + 1
        # List every RCM (round-robin), monthly data first, so a short listing and esgf_files cover all of them.
        order = dict(mon=0, day=1)
        docs.sort(key=lambda d: (order.get(first(d.get("time_frequency")), 2), first(d.get("domain")) or "",
                                 first(d.get("experiment")) or "", first(d.get("driving_model")) or ""))
        by_rcm = {}
        for d in docs:
            by_rcm.setdefault(first(d.get("rcm_name")), []).append(d)
        docs = [d for group in itertools.zip_longest(*by_rcm.values()) for d in group if d is not None]
        rows = [[d["id"].split("|")[0], first(d.get("rcm_name")), first(d.get("domain")), first(d.get("driving_model")),
                 first(d.get("experiment")), first(d.get("ensemble")), first(d.get("variable")),
                 first(d.get("time_frequency")), first(d.get("institute")), first(d.get("rcm_version")),
                 d.get("version"), d.get("data_node"), d.get("number_of_files"),
                 round((d.get("size") or 0) / 1e9, 3), d["id"]] for d in docs[:limit]]
        summary = ", ".join(f"{k}: {v}" for k, v in sorted(counts.items(), key=lambda kv: -kv[1])) or "none"
        missing = [r for r in rcms if r not in counts]
        note = (f"{len(docs)} distinct datasets on {result['index_node']}" + (f" for {len(pairs)} RCM x domain pairs"
                if pairs else "") + f"; datasets per RCM: {summary}" + (f"; listed the first {limit}" if len(docs) > limit else "")
                + (f"; no datasets for {', '.join(missing)}" if missing else "") + ".")
        return table(f"ESGF CORDEX datasets: {variable_id}" + (f" / {experiment_id}" if experiment_id else ""), "esgf",
                     ["dataset_id", "rcm_name", "domain", "driving_model", "experiment_id", "ensemble", "variable_id",
                      "time_frequency", "institute", "rcm_version", "version", "data_node", "files", "size_gb",
                      "esgf_id"], rows, query=result["url"], note=note)

    def esgf_files(dataset_ids: Optional[list[str]] = None, from_table_id: int = -1, max_datasets: int = 5,
                   limit: int = 60) -> dict:
        """Files of ESGF datasets with HTTP download and OPeNDAP links and checksums.

        Args:
            dataset_ids: Full ESGF ids including the data node (the esgf_id column of esgf_search, e.g.
                "CMIP6.ScenarioMIP.NCAR.CESM2.ssp585.r4i1p1f1.Omon.tos.gn.v20200528|esgf.ceda.ac.uk").
                Leave empty when using from_table_id.
            from_table_id: Id of an esgf_search table; the first max_datasets rows of its esgf_id column are used.
            max_datasets: Maximum datasets to expand into files.
            limit: Maximum files listed.
        """
        ids = list(dataset_ids or [])
        if from_table_id >= 0:
            ids += column_values(from_table_id, "esgf_id")
        ids = list(dict.fromkeys(i for i in ids if "|" in i))[:max_datasets]
        if not ids:
            raise ValueError("no ESGF dataset ids with '|data_node'; take them from an esgf_search table's esgf_id column")
        result = esgf_file_search(ids, limit=limit)
        rows = [[f["dataset_id"].split("|")[0], f["file"], round((f["size"] or 0) / 1e6, 1), f["http_url"],
                 f["opendap_url"], f["checksum_type"], f["checksum"], f["data_node"]] for f in result["files"]]
        return table(f"ESGF files for {len(ids)} dataset(s)", "esgf",
                     ["dataset_id", "file", "size_mb", "download_url", "opendap_url", "checksum_type", "checksum",
                      "data_node"], rows, query=result["url"],
                     note=f"{result['total']} files in {len(ids)} dataset(s) on {result['index_node']}.")

    return dict(
        climate=[climate_find_entities, climate_models_for_variable, climate_rcms_for_region,
                 climate_papers_mentioning, climate_paper_entities, crosswalk_variable_to_gcmd, climate_sparql],
        nasa=[nasa_datasets_by_keyword, nasa_datasets_for_instruments, nasa_datasets_used_by_papers,
              nasa_publications_using_datasets, crosswalk_variable_to_gcmd, nasa_sparql],
        esgf=[esgf_model_availability, esgf_search, esgf_cordex_search, esgf_files],
    )
