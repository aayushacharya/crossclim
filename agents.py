"""
Multi-agent cross-graph retrieval.

  planner  -> decomposes the question into ordered sub-tasks for:
  climate  -> ClimatePub4KG (models, experiments, variables, papers) + crosswalk
  nasa     -> NASA GES-DISC KG (datasets, instruments, platforms, publications)
  esgf     -> ESGF search for the CMIP6 runs behind graph results
  merge    -> deterministic joins on shared keys (merge.py)
  writer   -> final answer grounded in the tables

All graph access goes through the Proto-OKN MCP server (tools.py). Every tool
call and table is streamed to the UI as an event. The planner and climate agent
get the full ClimatePub4KG ontology through a Gemini context cache
(ontology_cache.py).
"""

import json
import os
import threading
import time
import uuid
from dataclasses import dataclass, field

from google import genai
from google.genai import types
from pydantic import BaseModel

from merge import auto_merge
from ontology_cache import OntologyCache
from tools import build_tools, model_view

MODEL = os.getenv("CHATBOT_MODEL", "gemini-2.5-pro")
MAX_TOOL_STEPS = 8
HISTORY_TURNS = 3

_client = None


def client() -> genai.Client:
    global _client
    if _client is None:
        _client = genai.Client()
    return _client


@dataclass
class Conversation:
    id: str = field(default_factory=lambda: uuid.uuid4().hex)
    turns: list = field(default_factory=list)
    tables: list = field(default_factory=list)
    lock: threading.Lock = field(default_factory=threading.Lock)


# ─── Prompts ─────────────────────────────────────────────────────────────────

GRAPHS_OVERVIEW = """Knowledge sources:
- ClimatePub4KG (agent "climate"): global climate models (Source; CMIP source_id such as CESM2, also reanalyses such
  as ERA5), regional climate models (RCM, e.g. CORDEX REMO2015, RegCM4-4) with their CORDEX domains (WAS-22, EUR-11, …),
  driving global models and the places they cover (RCM -COVERS_REGION-> Country, Country_Subdivision, Continent, City),
  experiments (historical, ssp585, rcp85, …), variables (CMIP short names such as pr, tas, with CF standard names),
  institutes, and 10,910 climate papers linked to the models, experiments, variables, instruments, platforms and
  observational datasets they mention. The planner and climate agent also get the full ontology (classes, relations).
- NASA GES-DISC KG (agent "nasa"): 8,058 Earth-observation datasets (short name, long name, DOI, DAAC, time range)
  linked to platforms (satellites) that carry instruments, GCMD science keywords, projects, and 457k publications
  that used the datasets (USES_DATASET).
- ESGF (agent "esgf"): the dataset search for CMIP6 (global runs: source_id, experiment_id, variable_id, member) and
  CORDEX (regional runs: rcm_name, domain, driving_model, experiment), with files and download links.
- Crosswalk (available to climate and nasa): CF variable -> GCMD science keyword -> GES-DISC keyword.

The graphs connect through: paper DOIs (3,660 papers are in both), instrument and platform names (GCMD vocabulary),
and the CF->GCMD crosswalk. ClimatePub4KG names equal ESGF facet values (Source = CMIP6 source_id, RCM = CORDEX
rcm_name, Domain = CORDEX domain). GES-DISC datasets carry no spatial extent, so they cannot be filtered by region.
"NASA GES-DISC datasets" or "GES-DISC data" in a question means datasets in the NASA GES-DISC knowledge graph,
whichever NASA DAAC hosts them (NSIDC, PO.DAAC, LaRC, ...); restrict to the GES DISC DAAC itself only when the user
explicitly asks which data centre hosts a dataset."""

PLANNER_PROMPT = f"""You plan retrieval for a cross-graph climate research assistant.

{GRAPHS_OVERVIEW}

Break the user's question into 1-4 ordered sub-tasks, each for one agent (climate, nasa, esgf).
Later sub-tasks see the tables earlier ones produced (by table id) and should build on them, e.g.
"take the paper_doi column from the climate papers table". Each agent also sees the user's question.
Write each goal as WHAT to find: the entities and the constraints the question states, and which earlier result to
use. Do not prescribe tools, and do not add filters the question does not state. Keep each goal a complete step
(e.g. "find the paper titled X and list the climate models it mentions" is one climate goal, not two).
Do not add sub-tasks the question does not need. Never give two consecutive sub-tasks to the same agent: put both
steps in one goal (e.g. "find the datasets from platform X, then the publications that used them"), because an agent
keeps its full results within its own goal but a hand-off passes only tables.

Common patterns:
- Observations to evaluate a model variable: climate (crosswalk the variable to GCMD/GES-DISC keywords)
  -> nasa (datasets for the gesdisc_keyword, narrowed by relevant name terms). When the question names a platform or
  instrument, the nasa goal is the datasets that are BOTH from that platform/instrument AND tagged with the variable's
  GES-DISC keyword. The keyword tag is the evidence of relevance: keep every dataset that has both, and do not drop
  one by judging its name (keyword lists are capped, so narrow the keyword search with the platform name).
  When the question asks about model runs, add esgf (runs for the variable and experiment; when the user asks for
  datasets or download links, say so in the goal so the agent lists datasets and their files).
- Papers about an instrument/platform plus the NASA datasets they used: climate (papers mentioning it)
  -> nasa (datasets used by those papers via paper_doi; optionally datasets from that instrument).
- Models discussed in papers that USED NASA data from a platform/instrument: nasa (datasets from that
  platform/instrument, then the publications that used those datasets) -> climate (Source entities of those
  publications' paper_doi). Papers merely mentioning the platform are a different, weaker set.
- A paper given by title: climate (find the paper by title and list the entities asked for) -> nasa (datasets that
  paper used, by its paper_doi). Link datasets to papers through DOIs, never by matching dataset names.
- Regional climate models over a place: climate (RCMs covering the place with their CORDEX domains; region only, no
  variable or experiment filter, because paper mentions of variables are sparse) -> esgf (CORDEX datasets for the
  variable and experiment, from the climate RCM table). Add nasa only when observations are wanted. A place, RCM,
  CORDEX, domain or "regional" means RCMs, not global Sources.
For follow-up questions, reuse tables from earlier turns (listed below) instead of repeating retrieval."""

REPLAN_INSTRUCTIONS = """A sub-task just finished without useful results (empty tables or a reported failure).
Given the progress below, give the REMAINING sub-tasks (0-3) needed to answer the user's question. Try a different
route or fewer filters (e.g. drop a filter the question does not require, search by another entity type, or let a
later agent search directly from the question instead of from an empty table). Do not repeat a sub-task that
already failed in the same way. Return an empty subtasks list if the question is already answered or no route
remains."""

AGENT_PROMPTS = {
    "climate": """You are the ClimatePub4KG agent. Retrieve facts with your tools; never invent values.
The ClimatePub4KG ontology is given to you; use it to know which classes and relations exist, and never claim a
relation is missing without checking it there. Resolve uncertain names with climate_find_entities first.
Instrument/platform names in papers follow GCMD (e.g. AIRS, MODIS, Aqua, TRMM, GPM). Global models are Source nodes
(climate_models_for_variable); regional climate models are RCM nodes, found for a place with climate_rcms_for_region.
Prefer the specific tools; use climate_sparql (with clm: terms from the ontology) only when none fits.
Every ClimatePub4KG entity's label is the property clm:name (singular). There is no "names" property: never use
clm:names or "names" in queries or tool arguments; always use clm:name.
For climate_rcms_for_region, pass only the region unless the user explicitly wants RCMs that papers link to a
variable or experiment: the variable and experiment are checked on ESGF instead.
Keep calls purposeful (usually 1-4). When done, reply with a brief factual summary naming the tables you produced
(T<id>), row counts, key values, and caveats.""",
    "nasa": """You are the NASA GES-DISC KG agent. Retrieve facts with your tools; never invent values.
GES-DISC tags datasets with coarse GCMD keywords (e.g. PRECIPITATION, OCEAN TEMPERATURE), so ALWAYS narrow keyword
results with text_filter terms for the specific quantity or products, e.g. "IMERG|TRMM|GPCP|GPROF|precipitation" for
precipitation, "sea surface temperature|SST|GHRSST|MUR" for sea surface temperature, "AIRS|surface air temperature"
for near-surface air temperature (keyword ATMOSPHERIC TEMPERATURE). If a filter returns nothing, retry
with broader terms. Keyword results are capped, so when the datasets must also come from a platform or instrument,
add its name to the text_filter (e.g. "SMAP|soil") and keep the datasets that appear in both the keyword and the
platform/instrument results. Every dataset in this graph counts as a "GES-DISC dataset", whichever DAAC hosts it: never drop
or reject datasets because their DAAC is not GES DISC, and use daac_filter "GESDISC" only when the user explicitly asks
which data centre hosts the data. To link papers, pass
from_table_id of a table with a paper_doi column. Use nasa_sparql only as a last resort. When done, reply with a brief
factual summary naming the tables you produced (T<id>), row counts, key datasets, and caveats (e.g. how many papers
had dataset links). GES-DISC datasets have no spatial extent in the graph: say so when a region was asked for.""",
    "esgf": """You are the ESGF agent. You must answer from ESGF with your ESGF tools, never from memory.
- To say whether or which models have runs, call esgf_model_availability (one row per model with dataset counts).
  If an earlier table has a source_id column, pass its from_table_id.
- When the question asks for datasets, runs or members, call esgf_search to list the actual datasets (use source_ids
  or from_table_id to restrict models; keep limit modest, e.g. 10-20).
- For regional climate models (RCMs, CORDEX), call esgf_cordex_search; pass from_table_id of a table with rcm_name
  and domains columns (e.g. from climate_rcms_for_region) so only the domains covering the region are searched.
  CORDEX experiments are historical, rcp26/45/85 and evaluation (ERA-Interim driven), not CMIP6 names.
- When it asks for files, download links or data access, call esgf_files with from_table_id of the esgf_search or
  esgf_cordex_search table.
- Filter by variable_id or table_id only if the question or goal names them; never invent a variable. For a named
  monthly atmospheric variable, table_id "Amon" is a sensible default (CMIP6 only).
When done, reply with a brief factual summary: the tables (T<id>), how many models have matching runs, notable models,
and caveats (e.g. names that are not CMIP6 source_ids).""",
}
RECOVERY_RULES = """
When a lookup returns no rows, retry before reporting failure: drop filters the user's question does not require,
or try another name variant or entity type. If an earlier table you were told to use is empty or missing, do your
part directly from the user's question instead of stopping. Report "nothing found" only after such a retry."""
AGENT_PROMPTS = {name: prompt + "\n" + RECOVERY_RULES.strip() for name, prompt in AGENT_PROMPTS.items()}

WRITER_PROMPT = """You write the final answer of a cross-graph climate research assistant.

Use only facts in the provided tables and agent summaries. The tables are the evidence; agent summaries are
interpretations and can be wrong. If a summary says nothing was found or nothing is relevant, but a table (including
a merged or intersected one) holds rows that answer the question, answer from those rows. Cite tables inline, one per bracket, e.g. [T1] [T3].
Never name a model, dataset or other entity that does not appear in the tables, and never add examples from your own
knowledge. Take counts of entities from table notes or distinct values, not from row counts.
Each table's row count is its complete size; you see a sample of rows plus every distinct value of its key
columns, so do not call a table truncated unless its note says it was limited. Attribute facts to the right source: ESGF facts come only from esgf tables.
Be concise and structured: a 1-2 sentence direct answer, then short sections or bullets for the climate-model side,
the observation side, and how they connect (the merged tables and the join keys). Mention important limitations
(e.g. sparse dataset-usage links, coarse GES-DISC keywords, model-level vs run-level links, GES-DISC datasets being
global rather than region-specific). Name every entity that answers the question by its short identifier from the
tables (all of them when there are up to about 30; otherwise the most relevant ones plus the total count). When two
tables were both needed (e.g. a platform's datasets and a variable's datasets), the answer is what satisfies both.
Do not paste whole tables; the UI shows them. Never paste URLs or file lists: summarize (e.g. how many datasets and
files per model, total size) and point to the table that holds them. Suggest up to 3 natural follow-up questions."""


# Roles whose calls carry the ontology through a context cache.
ONTOLOGY_ROLES = ("planner", "climate")
ontology = OntologyCache(client, MODEL)
ontology.register("planner", PLANNER_PROMPT)
ontology.register("climate", AGENT_PROMPTS["climate"], build_tools([])["climate"])


class SubTask(BaseModel):
    agent: str
    goal: str


class Plan(BaseModel):
    entities: list[str]
    subtasks: list[SubTask]


class FinalAnswer(BaseModel):
    answer_markdown: str
    followups: list[str]


# ─── Context rendering ───────────────────────────────────────────────────────

def table_catalog(tables: list[dict], sample_rows: int = 3, key_values: bool = False) -> str:
    """Compact table list; with key_values, also every distinct value of each key column (for hand-offs)."""
    lines = []
    for t in tables:
        sample = json.dumps(t["rows"][:sample_rows], default=str)[:600]
        lines.append(f"T{t['id']} [{t['source']}] {t['title']}: {len(t['rows'])} rows in total; columns {t['columns']}; "
                     f"first rows {sample}" + (f"; note: {t['note']}" if t.get("note") else "")
                     + (key_value_lines(t) if key_values else ""))
    return "\n".join(lines) or "(none)"


# Columns whose values are answers (entities); the writer sees all their distinct values.
KEY_VALUE_COLUMNS = ("dataset", "source_id", "rcm_name", "instrument", "platform", "gesdisc_keyword", "experiment_id",
                     "variable_id")
WRITER_SAMPLE_ROWS, WRITER_CELL_CHARS, WRITER_MAX_VALUES = 15, 150, 300


def writer_catalog(tables: list[dict]) -> str:
    """Tables for the writer: sample rows with short cells, plus every distinct value of the key columns."""
    lines = []
    for t in tables:
        sample = [[(c[:WRITER_CELL_CHARS] + "…") if isinstance(c, str) and len(c) > WRITER_CELL_CHARS else c for c in r]
                  for r in t["rows"][:WRITER_SAMPLE_ROWS]]
        lines.append(f"T{t['id']} [{t['source']}] {t['title']}: {len(t['rows'])} rows in total; columns {t['columns']}; "
                     f"first rows {json.dumps(sample, default=str)}" + (f"; note: {t['note']}" if t.get("note") else "")
                     + key_value_lines(t))
    return "\n".join(lines) or "(none)"


def key_value_lines(t: dict) -> str:
    """Every distinct value of a table's key columns (and entity names by type), one indented line per column."""
    line = ""
    if "entity_type" in t["columns"] and "name" in t["columns"]:  # climate_paper_entities
        ti, ni = t["columns"].index("entity_type"), t["columns"].index("name")
        by_type = {}
        for r in t["rows"]:
            if r[ni]:
                by_type.setdefault(r[ti], {})[str(r[ni])] = None
        for kind, names in by_type.items():
            line += f"\n    all {kind} names ({len(names)}): {', '.join(list(names)[:WRITER_MAX_VALUES])}"
    for c in (c for c in KEY_VALUE_COLUMNS if c in t["columns"]):
        i = t["columns"].index(c)
        values = list(dict.fromkeys(str(r[i]) for r in t["rows"] if r[i] not in (None, "")))
        more = f" (first {WRITER_MAX_VALUES})" if len(values) > WRITER_MAX_VALUES else ""
        line += f"\n    all {c} values ({len(values)}){more}: {', '.join(values[:WRITER_MAX_VALUES])}"
    return line


def history_text(conversation: Conversation) -> str:
    lines = []
    for turn in conversation.turns[-HISTORY_TURNS:]:
        lines.append(f"User: {turn['question']}\nAssistant: {turn['answer'][:800]}\nTables: "
                     + ", ".join(f"T{i}" for i in turn["table_ids"]))
    return "\n\n".join(lines) or "(no earlier turns)"


# ─── Agents ──────────────────────────────────────────────────────────────────

def plan(question: str, conversation: Conversation) -> Plan:
    prompt = (f"Conversation so far:\n{history_text(conversation)}\n\n"
              f"Tables available:\n{table_catalog(conversation.tables)}\n\nQuestion: {question}")
    response = ontology.generate("planner", prompt, temperature=0.1,
                                 response_mime_type="application/json", response_schema=Plan)
    result: Plan = response.parsed
    result.subtasks = merge_consecutive([s for s in result.subtasks if s.agent in AGENT_PROMPTS])[:4]
    return result


def merge_consecutive(subtasks: list[SubTask]) -> list[SubTask]:
    """One sub-task per run of the same agent, so an agent keeps its own results instead of handing them off."""
    out = []
    for s in subtasks:
        if out and out[-1].agent == s.agent:
            out[-1] = SubTask(agent=s.agent, goal=f"{out[-1].goal} Then: {s.goal}")
        else:
            out.append(s)
    return out


def run_agent(agent: str, goal: str, context: str, conversation: Conversation, emit) -> str:
    functions = build_tools(conversation.tables)[agent]
    by_name = {f.__name__: f for f in functions}
    no_afc = types.AutomaticFunctionCallingConfig(disable=True)
    config = types.GenerateContentConfig(
        system_instruction=AGENT_PROMPTS[agent], tools=functions, temperature=0.1, automatic_function_calling=no_afc)
    contents = [types.Content(role="user", parts=[types.Part.from_text(text=f"Goal: {goal}\n\n{context}")])]

    for _ in range(MAX_TOOL_STEPS):
        if agent in ONTOLOGY_ROLES:
            response = ontology.generate(agent, contents, temperature=0.1, automatic_function_calling=no_afc)
        else:
            response = client().models.generate_content(model=MODEL, contents=contents, config=config)
        calls = response.function_calls or []
        if not calls:
            return response.text or ""
        contents.append(response.candidates[0].content)
        parts = []
        for call in calls:
            args = dict(call.args or {})
            emit(dict(type="tool_call", agent=agent, tool=call.name, args=args))
            started = time.time()
            try:
                t = by_name[call.name](**args)
                t.update(id=len(conversation.tables), agent=agent, tool=call.name, args=args)
                conversation.tables.append(t)
                emit(dict(type="table", agent=agent, tool=call.name, elapsed=round(time.time() - started, 1), table=t))
                result = model_view(t)
            except Exception as exc:
                emit(dict(type="tool_error", agent=agent, tool=call.name, elapsed=round(time.time() - started, 1),
                          error=str(exc)[:800]))
                result = dict(error=str(exc)[:800])
            parts.append(types.Part.from_function_response(name=call.name, response=result))
        contents.append(types.Content(role="user", parts=parts))

    contents.append(types.Content(role="user", parts=[types.Part.from_text(text="Stop calling tools and summarize now.")]))
    response = client().models.generate_content(
        model=MODEL, contents=contents,
        config=types.GenerateContentConfig(system_instruction=AGENT_PROMPTS[agent], temperature=0.1))
    return response.text or ""


def write_answer(question: str, conversation: Conversation, summaries: list[dict], turn_tables: list[dict]) -> FinalAnswer:
    prompt = (f"Question: {question}\n\nConversation so far:\n{history_text(conversation)}\n\n"
              "Agent summaries:\n" + "\n".join(f"- {s['agent']}: {s['summary']}" for s in summaries)
              + f"\n\nTables from this turn:\n{writer_catalog(turn_tables)}")
    response = client().models.generate_content(
        model=MODEL, contents=prompt,
        config=types.GenerateContentConfig(system_instruction=WRITER_PROMPT, temperature=0.2,
                                           response_mime_type="application/json", response_schema=FinalAnswer))
    return response.parsed


MAX_SUBTASKS = 6  # initial plan (<= 4) plus replanned steps


def agent_context(question: str, conversation: Conversation, summaries: list[dict]) -> str:
    """What every agent sees besides its goal: the user's question, earlier summaries, tables and history."""
    return (f"User's question (your goal is your part of it): {question}\n\n"
            "Earlier agent summaries this turn:\n"
            + ("\n".join(f"- {s['agent']}: {s['summary']}" for s in summaries) or "(none)")
            + f"\n\nTables available (use their ids):\n{table_catalog(conversation.tables, key_values=True)}"
            + f"\n\nConversation so far:\n{history_text(conversation)}")


def step_failed(step_tables: list[dict]) -> bool:
    """A sub-task failed when it produced no table with rows (including when it called no tool at all)."""
    return not any(t["rows"] for t in step_tables)


def replan(question: str, conversation: Conversation, summaries: list[dict], remaining: list[SubTask],
           first_table: int) -> list[SubTask]:
    prompt = (f"{REPLAN_INSTRUCTIONS}\n\nQuestion: {question}\n\nSub-tasks done so far:\n"
              + "\n".join(f"- {s['agent']}: goal: {s['goal']}\n  result: {s['summary'][:600]}" for s in summaries)
              + "\n\nSub-tasks still planned:\n"
              + ("\n".join(f"- {s.agent}: {s.goal}" for s in remaining) or "(none)")
              + f"\n\nTables from this turn:\n{table_catalog(conversation.tables[first_table:])}")
    response = ontology.generate("planner", prompt, temperature=0.1,
                                 response_mime_type="application/json", response_schema=Plan)
    return merge_consecutive([s for s in response.parsed.subtasks if s.agent in AGENT_PROMPTS])[:3]


def execute(question: str, conversation: Conversation, emit, subtasks: list[SubTask], first_table: int,
            run=None, replan_on_failure: bool = True, allowed_agents=None) -> list[dict]:
    """Run sub-tasks in order; when one yields no rows, ask the planner for new remaining sub-tasks (plan-execute-replan).

    run(agent, goal, context, conversation, emit) -> summary defaults to run_agent; allowed_agents (ablations) drops
    replanned sub-tasks for other agents.
    """
    run = run or run_agent
    queue, summaries, replans = list(subtasks), [], 0
    while queue and len(summaries) < MAX_SUBTASKS:
        subtask = queue.pop(0)
        step = len(summaries)
        emit(dict(type="agent_start", step=step, agent=subtask.agent, goal=subtask.goal))
        before = len(conversation.tables)
        summary = run(subtask.agent, subtask.goal, agent_context(question, conversation, summaries), conversation, emit)
        summaries.append(dict(agent=subtask.agent, goal=subtask.goal, summary=summary))
        emit(dict(type="agent_done", step=step, agent=subtask.agent, summary=summary))
        if replan_on_failure and replans < 2 and step_failed(conversation.tables[before:]):
            replans += 1
            queue = replan(question, conversation, summaries, queue, first_table)
            if allowed_agents is not None:
                queue = [s for s in queue if s.agent in allowed_agents]
            emit(dict(type="replan", after_step=step, subtasks=[s.model_dump() for s in queue]))
    return summaries


def answer(question: str, conversation: Conversation, emit) -> None:
    with conversation.lock:
        started = time.time()
        first_table = len(conversation.tables)
        the_plan = plan(question, conversation)
        emit(dict(type="plan", entities=the_plan.entities, subtasks=[s.model_dump() for s in the_plan.subtasks]))

        summaries = execute(question, conversation, emit, the_plan.subtasks, first_table)

        for merged in auto_merge(conversation.tables[first_table:]):
            merged["id"] = len(conversation.tables)
            conversation.tables.append(merged)
            emit(dict(type="table", agent="merge", tool="auto_merge", elapsed=0, table=merged))

        turn_tables = conversation.tables[first_table:]
        final = write_answer(question, conversation, summaries, turn_tables)
        table_ids = [t["id"] for t in turn_tables]
        conversation.turns.append(dict(question=question, answer=final.answer_markdown, table_ids=table_ids))
        emit(dict(type="final", answer=final.answer_markdown, followups=final.followups[:3],
                  table_ids=table_ids, elapsed=round(time.time() - started, 1)))
