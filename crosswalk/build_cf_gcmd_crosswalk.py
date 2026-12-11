"""
Build a crosswalk from ClimatePub4KG variables (CF standard names) to GCMD
Science Keywords, and link each GCMD keyword to its NASA GES-DISC KG node.

Why: the two graphs share no identifiers for "what is measured". ClimatePub4KG
variables carry CF standard names; GES-DISC datasets are tagged with GCMD
Science Keywords (by label only, with self-minted ids). This crosswalk is the
bridge that lets "CMIP precipitation (pr)" reach "GES-DISC PRECIPITATION datasets".

Sources, in order of authority:
  1. NVS  - NERC Vocabulary Server P07 (CF standard names) skos:broader P64
            (GCMD Science Keywords), resolved to current GCMD KMS UUIDs.
  2. LLM  - Gemini picks keywords from the full current GCMD vocabulary (held in
            a context cache). Runs for every item, so NVS agreement doubles as a
            quality check. Covers the invalid / missing CF names NVS cannot.

Mapping units ("items"):
  - cf:<name>   one per valid CF standard name (after alias resolution); all
                variables carrying it inherit the mapping.
  - var:<iri>   one per variable whose cf_standard_name is missing or is not a
                real CF standard name (e.g. "mole", "*_anthropogenic_emissions").

Inputs are fetched once into data/ (FRINK SPARQL, GCMD KMS, NVS, CF table).
LLM results are appended to data/llm_mappings.jsonl, so reruns only process
missing items. Outputs go to output/.

Run:  cd crosswalk && python build_cf_gcmd_crosswalk.py
"""

import argparse
import concurrent.futures
import csv
import json
import re
import threading
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from pathlib import Path

from dotenv import load_dotenv
from pydantic import BaseModel
from rapidfuzz import fuzz
from tqdm import tqdm

load_dotenv()

SCRIPT_DIR = Path(__file__).resolve().parent
DATA_DIR = SCRIPT_DIR / "data"
OUTPUT_DIR = SCRIPT_DIR / "output"
LLM_CACHE_PATH = DATA_DIR / "llm_mappings.jsonl"

SPARQL_ENDPOINT = "https://apps.okn.us/federation/sparql"
CLM_GRAPH = "https://purl.org/okn/frink/kg/climatemodelskg"
GESDISC_GRAPH = "https://purl.org/okn/frink/kg/nasa-gesdisc-kg"
CLM = "https://climatepub4kg.github.io/ontology#"
GESDISC_SCHEMA = "https://purl.org/okn/frink/kg/nasa-gesdisc/schema/"
RDFS_LABEL = "http://www.w3.org/2000/01/rdf-schema#label"

GCMD_KMS_CSV = "https://cmr.earthdata.nasa.gov/kms/concepts/concept_scheme/sciencekeywords/?format=csv"
GCMD_CONCEPT_IRI = "https://gcmd.earthdata.nasa.gov/kms/concept/{uuid}"
NVS_P07_TTL = "https://vocab.nerc.ac.uk/collection/P07/current/?_profile=nvs&_mediatype=text/turtle"
NVS_P64_TTL = "https://vocab.nerc.ac.uk/collection/P64/current/?_profile=nvs&_mediatype=text/turtle"
CF_TABLE_XML = "https://cfconventions.org/Data/cf-standard-names/current/src/cf-standard-name-table.xml"

DEFAULT_MODEL = "gemini-2.5-pro"
CACHE_TTL = "7200s"
MATCH_TYPES = ("exact", "narrower", "broader", "related")

# Topics a physical model variable should never map to.
EXCLUDED_TOPICS = {"BIOLOGICAL CLASSIFICATION"}


# ─── Fetching ────────────────────────────────────────────────────────────────

def download(url: str, path: Path, refresh: bool, accept: str | None = None) -> Path:
    if path.exists() and not refresh:
        return path
    request = urllib.request.Request(url, headers={"Accept": accept} if accept else {})
    with urllib.request.urlopen(request, timeout=600) as response:
        path.write_bytes(response.read())
    return path


def sparql_rows(query: str, path: Path, refresh: bool) -> list[dict]:
    """Run a SELECT query (cached as JSON) and return rows of plain values."""
    if not path.exists() or refresh:
        url = SPARQL_ENDPOINT + "?" + urllib.parse.urlencode({"query": query})
        download(url, path, True, accept="application/sparql-results+json")
    data = json.loads(path.read_text())
    return [{k: v["value"] for k, v in b.items()} for b in data["results"]["bindings"]]


def fetch_inputs(refresh: bool) -> dict:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    download(GCMD_KMS_CSV, DATA_DIR / "gcmd_sciencekeywords.csv", refresh)
    download(NVS_P07_TTL, DATA_DIR / "nvs_p07.ttl", refresh, accept="text/turtle")
    download(NVS_P64_TTL, DATA_DIR / "nvs_p64.ttl", refresh, accept="text/turtle")
    download(CF_TABLE_XML, DATA_DIR / "cf_standard_name_table.xml", refresh)

    variables = sparql_rows(f"""
        SELECT ?v ?name ?cf ?ln ?u WHERE {{ GRAPH <{CLM_GRAPH}> {{
          ?v a <{CLM}Variable> ; <{CLM}name> ?name .
          OPTIONAL {{ ?v <{CLM}cf_standard_name> ?cf }}
          OPTIONAL {{ ?v <{CLM}variable_long_name> ?ln }}
          OPTIONAL {{ ?v <{CLM}variable_units> ?u }} }} }}""",
        DATA_DIR / "clm_variables.json", refresh)
    keywords = sparql_rows(f"""
        SELECT ?k ?label WHERE {{ GRAPH <{GESDISC_GRAPH}> {{
          ?k a <{GESDISC_SCHEMA}ScienceKeyword> ; <{RDFS_LABEL}> ?label }} }}""",
        DATA_DIR / "gesdisc_keywords.json", refresh)
    subcategories = sparql_rows(f"""
        SELECT ?parent ?child WHERE {{ GRAPH <{GESDISC_GRAPH}> {{
          ?parent <{GESDISC_SCHEMA}HAS_SUBCATEGORY> ?child }} }}""",
        DATA_DIR / "gesdisc_subcategories.json", refresh)
    tagged = sparql_rows(f"""
        SELECT ?d ?k WHERE {{ GRAPH <{GESDISC_GRAPH}> {{
          ?d <{GESDISC_SCHEMA}HAS_SCIENCEKEYWORD> ?k }} }}""",
        DATA_DIR / "gesdisc_dataset_keywords.json", refresh)
    return dict(variables=variables, keywords=keywords, subcategories=subcategories, tagged=tagged)


# ─── Vocabularies ────────────────────────────────────────────────────────────

def load_gcmd() -> list[dict]:
    """Current GCMD Science Keywords, one row per concept, category dropped."""
    with (DATA_DIR / "gcmd_sciencekeywords.csv").open(newline="", encoding="utf-8") as f:
        rows = list(csv.reader(f))
    header_index = next(i for i, r in enumerate(rows) if r and r[0] == "Category")
    concepts = []
    for r in rows[header_index + 1:]:
        if len(r) < 8 or r[0] != "EARTH SCIENCE":
            continue
        levels = [x.strip().upper() for x in r[1:7] if x.strip()]
        if not levels or levels[0] in EXCLUDED_TOPICS:
            continue
        concepts.append(dict(id=len(concepts), uuid=r[7], levels=levels, path=" > ".join(levels)))
    return concepts


def load_cf_table() -> tuple[dict, dict]:
    root = ET.parse(DATA_DIR / "cf_standard_name_table.xml").getroot()
    definitions = {e.get("id"): (e.findtext("description") or "").strip() for e in root.findall("entry")}
    aliases = {a.get("id"): a.findtext("entry_id") for a in root.findall("alias")}
    return definitions, aliases


def normalize_cf(raw: str, cf_definitions: dict, aliases: dict) -> str | None:
    name = re.sub(r"[\s\-]+", "_", raw.strip().lower())
    name = aliases.get(name, name)
    return name if name in cf_definitions else None


def load_nvs_mapping(gcmd: list[dict]) -> dict[str, list[dict]]:
    """CF standard name -> GCMD concepts, via NVS P07 skos:broader P64."""
    import rdflib
    from rdflib.namespace import SKOS

    p64 = rdflib.Graph().parse(DATA_DIR / "nvs_p64.ttl")
    p64_levels = {}
    for concept, label in p64.subject_objects(SKOS.prefLabel):
        parts = [p.strip().upper() for p in str(label).split(">")]
        p64_levels[str(concept)] = parts[1:] if parts[0] == "EARTH SCIENCE" else parts

    by_path = {c["path"]: c for c in gcmd}
    by_topic_leaf = defaultdict(list)
    for c in gcmd:
        by_topic_leaf[(c["levels"][0], c["levels"][-1])].append(c)

    def resolve(levels: list[str]) -> tuple[dict | None, str]:
        if not levels:
            return None, ""
        path = " > ".join(levels)
        if path in by_path:
            return by_path[path], "nvs_exact_path"
        # GCMD renamed or re-parented the term since NVS copied it: same leaf, same topic.
        same_leaf = by_topic_leaf.get((levels[0], levels[-1]))
        if same_leaf:
            return min(same_leaf, key=lambda c: len(c["levels"])), "nvs_same_leaf"
        best = max((c for c in gcmd if c["levels"][0] == levels[0]),
                   key=lambda c: fuzz.ratio(c["path"], path), default=None)
        if best is not None and fuzz.ratio(best["path"], path) >= 90:
            return best, "nvs_fuzzy_path"
        return None, ""

    p07 = rdflib.Graph().parse(DATA_DIR / "nvs_p07.ttl")
    mapping = defaultdict(list)
    for concept, label in p07.subject_objects(SKOS.prefLabel):
        for broader in p07.objects(concept, SKOS.broader):
            if "/P64/" not in str(broader):
                continue
            hit, method = resolve(p64_levels.get(str(broader), []))
            if hit and all(m["uuid"] != hit["uuid"] for m in mapping[str(label)]):
                mapping[str(label)].append(dict(uuid=hit["uuid"], method=method, nvs_concept=str(broader)))
    return mapping


# ─── Items ───────────────────────────────────────────────────────────────────

def build_items(variable_rows: list[dict], cf_definitions: dict, aliases: dict) -> dict[str, dict]:
    variables = {}
    for row in variable_rows:
        v = variables.setdefault(row["v"], dict(iri=row["v"], name=row["name"], cf_raw=set(), long_names=set(), units=set()))
        if row.get("cf"):
            v["cf_raw"].add(row["cf"])
        if row.get("ln"):
            v["long_names"].add(row["ln"])
        if row.get("u"):
            v["units"].add(row["u"])

    items = {}
    for v in variables.values():
        valid = sorted({n for n in (normalize_cf(raw, cf_definitions, aliases) for raw in v["cf_raw"]) if n})
        if valid:
            for cf in valid:
                item = items.setdefault(f"cf:{cf}", dict(item_id=f"cf:{cf}", kind="cf", cf_standard_name=cf,
                                                          variables=[], long_names=set(), units=set()))
                item["variables"].append(v["iri"])
                item["long_names"] |= v["long_names"]
                item["units"] |= v["units"]
        else:
            items[f"var:{v['iri']}"] = dict(item_id=f"var:{v['iri']}", kind="variable", cf_standard_name=None,
                                             cf_raw=sorted(v["cf_raw"]), variables=[v["iri"]],
                                             long_names=v["long_names"], units=v["units"])
    return items, variables


def describe_item(item: dict, variables: dict, cf_definitions: dict) -> str:
    names = [variables[i]["name"] for i in item["variables"]]
    lines = [f"item_id: {item['item_id']}"]
    if item["kind"] == "cf":
        lines.append(f"CF standard name: {item['cf_standard_name']}")
        definition = cf_definitions.get(item["cf_standard_name"], "")
        if definition:
            lines.append(f"CF definition: {definition[:500]}")
    else:
        lines.append(f"variable name: {names[0]}")
        if item["cf_raw"]:
            lines.append(f"non-standard tag: {', '.join(item['cf_raw'])}")
    lines.append(f"variable names: {', '.join(sorted(set(names))[:12])}")
    if item["long_names"]:
        lines.append(f"long names: {' | '.join(sorted(item['long_names'])[:5])}")
    if item["units"]:
        lines.append(f"units: {', '.join(sorted(item['units'])[:4])}")
    return "\n".join(lines)


# ─── LLM mapping ─────────────────────────────────────────────────────────────

class KeywordChoice(BaseModel):
    keyword_id: int
    match_type: str
    confidence: float


class ItemMapping(BaseModel):
    item_id: str
    keywords: list[KeywordChoice]
    rationale: str


SYSTEM_INSTRUCTION = """You map climate-model output variables to NASA GCMD Science Keywords.

The GCMD Science Keywords vocabulary follows, one concept per line as
"<keyword_id>|TOPIC > TERM > VARIABLE_LEVEL_1 > ...". Only these ids are valid.

{vocabulary}"""

MAPPING_PROMPT = """Map each item below to GCMD Science Keywords from the vocabulary.

Rules:
- Return up to 3 keywords per item, best first. The first keyword should be the
  most specific concept that names the same physical quantity (e.g.
  precipitation_flux -> ATMOSPHERE > PRECIPITATION > PRECIPITATION RATE).
- match_type is how the GCMD keyword relates to the variable:
  "exact" (same quantity), "broader" (keyword is a more general category that
  contains the quantity), "narrower" (keyword is more specific than the
  variable), "related" (closely associated but a different quantity).
- Add a second or third keyword only if it adds a genuinely different anchor
  (e.g. the component-specific concept plus its parent category, or the ocean
  and the sea-ice view of a quantity). Do not pad.
- Prefer physical-science topics (ATMOSPHERE, OCEANS, CRYOSPHERE, LAND SURFACE,
  BIOSPHERE, TERRESTRIAL HYDROSPHERE, SOLID EARTH, SUN-EARTH INTERACTIONS,
  SPECTRAL/ENGINEERING, HUMAN DIMENSIONS) over CLIMATE INDICATORS or
  PALEOCLIMATE unless the variable is itself an index or proxy.
- For emissions of a chemical species, map to the species/compound concept
  under ATMOSPHERE > ATMOSPHERIC CHEMISTRY and, if present, an emissions concept.
- For land-use / land-cover fractions and transitions, map to LAND SURFACE >
  LAND USE/LAND COVER concepts.
- confidence is 0-1. If nothing in the vocabulary fits, return an empty list.
- Return exactly one result per item, echoing item_id verbatim.

Items:

{items}"""


def load_llm_cache() -> dict[str, dict]:
    cache = {}
    if LLM_CACHE_PATH.exists():
        for line in LLM_CACHE_PATH.read_text().splitlines():
            if line.strip():
                record = json.loads(line)
                cache[record["item_id"]] = record
    return cache


def run_llm(items: dict, variables: dict, gcmd: list[dict], cf_definitions: dict,
            model: str, batch_size: int, max_workers: int, limit: int | None) -> dict[str, dict]:
    from google import genai
    from google.genai import types

    cache = load_llm_cache()
    todo = [i for i in sorted(items) if i not in cache]
    if limit is not None:
        todo = todo[:limit]
    if not todo:
        return cache

    client = genai.Client()
    vocabulary = "\n".join(f"{c['id']}|{c['path']}" for c in gcmd)
    context_cache = client.caches.create(
        model=model,
        config=types.CreateCachedContentConfig(
            system_instruction=SYSTEM_INSTRUCTION.format(vocabulary=vocabulary),
            ttl=CACHE_TTL,
        ),
    )
    valid_ids = {c["id"] for c in gcmd}
    lock = threading.Lock()
    batches = [todo[i:i + batch_size] for i in range(0, len(todo), batch_size)]

    def process(batch: list[str]) -> int:
        prompt = MAPPING_PROMPT.format(items="\n\n".join(describe_item(items[i], variables, cf_definitions) for i in batch))
        for _ in range(3):
            try:
                response = client.models.generate_content(
                    model=model,
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        cached_content=context_cache.name,
                        response_mime_type="application/json",
                        response_schema=list[ItemMapping],
                    ),
                )
                results = {r.item_id: r for r in (response.parsed or []) if r.item_id in batch}
                break
            except Exception as exc:  # retry transient API / parse failures
                error = exc
        else:
            print(f"batch failed ({batch[0]} ...): {error}")
            return 0
        records = []
        for item_id, result in results.items():
            keywords = [dict(keyword_id=k.keyword_id, match_type=k.match_type if k.match_type in MATCH_TYPES else "related",
                             confidence=max(0.0, min(1.0, k.confidence)))
                        for k in result.keywords if k.keyword_id in valid_ids][:3]
            records.append(dict(item_id=item_id, model=model, keywords=keywords, rationale=result.rationale))
        with lock, LLM_CACHE_PATH.open("a", encoding="utf-8") as f:
            for record in records:
                cache[record["item_id"]] = record
                f.write(json.dumps(record) + "\n")
        return len(records)

    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
            done = list(tqdm(pool.map(process, batches), total=len(batches), desc=f"LLM mapping ({model})"))
        print(f"LLM mapped {sum(done)}/{len(todo)} items this run")
    finally:
        client.caches.delete(name=context_cache.name)
    return cache


# ─── GES-DISC linking ────────────────────────────────────────────────────────

def build_gesdisc_index(inputs: dict) -> tuple[dict, dict]:
    """label -> keyword node, and node -> (direct, subtree) dataset counts."""
    by_label = {r["label"].strip().upper(): r["k"] for r in inputs["keywords"]}
    children = defaultdict(set)
    for r in inputs["subcategories"]:
        children[r["parent"]].add(r["child"])
    direct = defaultdict(set)
    for r in inputs["tagged"]:
        direct[r["k"]].add(r["d"])

    subtree_memo = {}

    def subtree(node: str, stack: frozenset = frozenset()) -> set:
        if node in subtree_memo:
            return subtree_memo[node]
        out = set(direct[node])
        for child in children[node]:
            if child not in stack:
                out |= subtree(child, stack | {node})
        subtree_memo[node] = out
        return out

    counts = {node: (len(direct[node]), len(subtree(node))) for node in by_label.values()}
    return by_label, counts


def link_gesdisc(concept: dict, by_label: dict, counts: dict) -> dict:
    """Link a GCMD concept to GES-DISC (labels are unique there).

    gesdisc_keyword is the deepest level of the GCMD path present in GES-DISC.
    GES-DISC tags datasets only at coarse levels (mostly GCMD Term, e.g.
    PRECIPITATION), so gesdisc_dataset_anchor is the deepest level that
    actually has datasets: the node to query for observations.
    """
    matched = anchor = None
    for depth in range(len(concept["levels"]), 0, -1):
        node = by_label.get(concept["levels"][depth - 1])
        if not node:
            continue
        if matched is None:
            matched = (depth, node)
        if counts[node][0] > 0:
            anchor = (depth, node)
            break
    link = dict(gesdisc_keyword=None, gesdisc_label=None, gesdisc_match="none", gesdisc_datasets_subtree=0,
                gesdisc_dataset_anchor=None, gesdisc_dataset_anchor_label=None, gesdisc_dataset_anchor_datasets=0)
    if matched:
        depth, node = matched
        link.update(gesdisc_keyword=node, gesdisc_label=concept["levels"][depth - 1],
                    gesdisc_match="exact" if depth == len(concept["levels"]) else "ancestor",
                    gesdisc_datasets_subtree=counts[node][1])
    if anchor:
        depth, node = anchor
        link.update(gesdisc_dataset_anchor=node, gesdisc_dataset_anchor_label=concept["levels"][depth - 1],
                    gesdisc_dataset_anchor_datasets=counts[node][0])
    return link


# ─── Assembly ────────────────────────────────────────────────────────────────

def assemble(items, variables, gcmd, nvs, llm, by_label, counts) -> list[dict]:
    by_id = {c["id"]: c for c in gcmd}
    by_uuid = {c["uuid"]: c for c in gcmd}
    records = []
    for item_id in sorted(items):
        item = items[item_id]
        mappings = {}

        def add(concept, **fields):
            entry = mappings.setdefault(concept["uuid"], dict(
                gcmd_uuid=concept["uuid"], gcmd_iri=GCMD_CONCEPT_IRI.format(uuid=concept["uuid"]),
                gcmd_path="EARTH SCIENCE > " + concept["path"], sources=[],
                **link_gesdisc(concept, by_label, counts)))
            entry["sources"].append(fields)

        if item["kind"] == "cf":
            for hit in nvs.get(item["cf_standard_name"], []):
                add(by_uuid[hit["uuid"]], source="nvs", method=hit["method"], nvs_concept=hit["nvs_concept"])
        llm_record = llm.get(item_id)
        for rank, k in enumerate(llm_record["keywords"] if llm_record else []):
            add(by_id[k["keyword_id"]], source="llm", model=llm_record["model"], rank=rank,
                match_type=k["match_type"], confidence=k["confidence"])

        ordered = sorted(mappings.values(), key=lambda m: (
            not any(s["source"] == "nvs" for s in m["sources"]),
            min((s.get("rank", 9) for s in m["sources"]), default=9)))
        records.append(dict(
            item_id=item_id, kind=item["kind"], cf_standard_name=item["cf_standard_name"],
            cf_raw=item.get("cf_raw"), variables=[dict(iri=i, name=variables[i]["name"]) for i in item["variables"]],
            long_names=sorted(item["long_names"]), units=sorted(item["units"]),
            llm_rationale=llm_record["rationale"] if llm_record else None,
            mappings=ordered))
    return records


def write_outputs(records: list[dict], nvs: dict, items: dict, variables: dict) -> dict:
    import rdflib
    from rdflib.namespace import SKOS

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUTPUT_DIR / "cf_gcmd_crosswalk.json").write_text(json.dumps(records, indent=2))

    with (OUTPUT_DIR / "variable_gcmd_crosswalk.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["variable", "variable_iri", "cf_standard_name", "item_id", "gcmd_path", "gcmd_uuid",
                         "sources", "match_type", "confidence", "gesdisc_label", "gesdisc_match",
                         "gesdisc_keyword", "gesdisc_dataset_anchor_label", "gesdisc_dataset_anchor",
                         "gesdisc_dataset_anchor_datasets"])
        for r in records:
            for m in r["mappings"]:
                llm = next((s for s in m["sources"] if s["source"] == "llm"), {})
                for v in r["variables"]:
                    writer.writerow([v["name"], v["iri"], r["cf_standard_name"] or "", r["item_id"], m["gcmd_path"],
                                     m["gcmd_uuid"], "+".join(sorted({s["source"] for s in m["sources"]})),
                                     llm.get("match_type", "exact" if any(s["source"] == "nvs" for s in m["sources"]) else ""),
                                     llm.get("confidence", ""), m["gesdisc_label"] or "", m["gesdisc_match"],
                                     m["gesdisc_keyword"] or "", m["gesdisc_dataset_anchor_label"] or "",
                                     m["gesdisc_dataset_anchor"] or "", m["gesdisc_dataset_anchor_datasets"]])

    # SKOS mapping triples so the crosswalk can be loaded next to both graphs.
    relation = dict(exact=SKOS.exactMatch, narrower=SKOS.narrowMatch, broader=SKOS.broadMatch, related=SKOS.relatedMatch)
    graph = rdflib.Graph()
    graph.bind("skos", SKOS)
    for r in records:
        for m in r["mappings"]:
            llm = next((s for s in m["sources"] if s["source"] == "llm"), None)
            predicate = relation.get(llm["match_type"]) if llm else SKOS.broadMatch  # NVS links are skos:broader
            for v in r["variables"]:
                graph.add((rdflib.URIRef(v["iri"]), predicate, rdflib.URIRef(m["gcmd_iri"])))
            if m["gesdisc_keyword"]:
                graph.add((rdflib.URIRef(m["gcmd_iri"]), SKOS.closeMatch, rdflib.URIRef(m["gesdisc_keyword"])))
    graph.serialize(OUTPUT_DIR / "cf_gcmd_crosswalk.ttl", format="turtle")

    mapped = [r for r in records if r["mappings"]]
    linked = [r for r in records if any(m["gesdisc_match"] != "none" for m in r["mappings"])]
    covered_vars = {v["iri"] for r in mapped for v in r["variables"]}
    linked_vars = {v["iri"] for r in linked for v in r["variables"]}

    # Agreement between NVS and the LLM on items both mapped.
    both = [r for r in records if r["kind"] == "cf" and nvs.get(r["cf_standard_name"])
            and any(s["source"] == "llm" for m in r["mappings"] for s in m["sources"])]
    exact_agree = sum(any({"nvs", "llm"} <= {s["source"] for s in m["sources"]} for m in r["mappings"]) for r in both)

    def topic_agree(r):
        nvs_topics = {m["gcmd_path"].split(" > ")[1:3].__str__() for m in r["mappings"] if any(s["source"] == "nvs" for s in m["sources"])}
        llm_topics = {m["gcmd_path"].split(" > ")[1:3].__str__() for m in r["mappings"] if any(s["source"] == "llm" for s in m["sources"])}
        return bool(nvs_topics & llm_topics)

    stats = dict(
        variables_total=len(variables),
        items_total=len(records),
        items_cf=sum(r["kind"] == "cf" for r in records),
        items_variable=sum(r["kind"] == "variable" for r in records),
        items_mapped=len(mapped),
        items_with_nvs=sum(any(s["source"] == "nvs" for m in r["mappings"] for s in m["sources"]) for r in records),
        items_linked_to_gesdisc=len(linked),
        variables_mapped=len(covered_vars),
        variables_linked_to_gesdisc=len(linked_vars),
        variables_linked_to_gesdisc_with_datasets=len({v["iri"] for r in records for m in r["mappings"]
                                                       if m["gesdisc_dataset_anchor"] for v in r["variables"]}),
        nvs_llm_items_compared=len(both),
        nvs_llm_same_keyword=exact_agree,
        nvs_llm_same_topic_term=sum(topic_agree(r) for r in both),
        gesdisc_match_counts=dict(Counter(m["gesdisc_match"] for r in records for m in r["mappings"])),
        top_gesdisc_keywords=Counter(m["gesdisc_label"] for r in records for m in r["mappings"] if m["gesdisc_label"]).most_common(25),
        top_gesdisc_dataset_anchors=Counter(m["gesdisc_dataset_anchor_label"] for r in records for m in r["mappings"]
                                            if m["gesdisc_dataset_anchor_label"]).most_common(25),
    )
    (OUTPUT_DIR / "crosswalk_stats.json").write_text(json.dumps(stats, indent=2))
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--batch-size", type=int, default=40)
    parser.add_argument("--max-workers", type=int, default=6)
    parser.add_argument("--limit", type=int, default=None, help="Map at most N new items with the LLM (for testing).")
    parser.add_argument("--skip-llm", action="store_true", help="Assemble from NVS + cached LLM results only.")
    parser.add_argument("--refresh", action="store_true", help="Re-download all inputs.")
    args = parser.parse_args()

    inputs = fetch_inputs(args.refresh)
    gcmd = load_gcmd()
    cf_definitions, aliases = load_cf_table()
    items, variables = build_items(inputs["variables"], cf_definitions, aliases)
    print(f"{len(variables)} variables -> {len(items)} items "
          f"({sum(i['kind'] == 'cf' for i in items.values())} CF names, "
          f"{sum(i['kind'] == 'variable' for i in items.values())} non-CF variables); "
          f"{len(gcmd)} GCMD concepts")

    nvs = load_nvs_mapping(gcmd)
    print(f"NVS: {len(nvs)} CF names map to current GCMD concepts; "
          f"{sum(1 for i in items.values() if i['kind'] == 'cf' and nvs.get(i['cf_standard_name']))} of ours")

    llm = load_llm_cache() if args.skip_llm else run_llm(
        items, variables, gcmd, cf_definitions, args.model, args.batch_size, args.max_workers, args.limit)

    by_label, counts = build_gesdisc_index(inputs)
    records = assemble(items, variables, gcmd, nvs, llm, by_label, counts)
    stats = write_outputs(records, nvs, items, variables)
    print(json.dumps({k: v for k, v in stats.items() if k != "top_gesdisc_keywords"}, indent=2))


if __name__ == "__main__":
    main()
