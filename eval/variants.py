"""
System variants for the end-to-end comparison (paper Table 2).

Each variant has the signature answer(question, conversation, emit) of agents.answer and emits
the same events (plan, tool_call, table, tool_error, agent_done, final), so run_system.py and
score.py treat all variants alike.

  full          agents.answer: planner -> source agents (replan on an empty step) -> deterministic merge -> writer
  single        one agent with the union of all 16 tools, no planner, no merge; same writer
  nocrosswalk   full pipeline without crosswalk_variable_to_gcmd
  only_climate  full pipeline restricted to one source agent (also only_nasa, only_esgf)
  generic_mcp   one agent with the raw Proto-OKN MCP tools (list_kgs, describe_kg, get_schema,
                get_join_strategy, find_crosswalks, sparql_query) and the server's own instructions;
                SPARQL results become tables so the same writer and citation check apply
  notools       the model answers from its own knowledge

All variants use the model in CHATBOT_MODEL (set before import).
"""

import json
import time
from pathlib import Path

from google.genai import types

import agents
from agents import (AGENT_PROMPTS, GRAPHS_OVERVIEW, MAX_TOOL_STEPS, Conversation, auto_merge, client,
                    ontology, plan, table_catalog, write_answer)
from tools import build_tools, model_view, okn

EVAL_DIR = Path(__file__).resolve().parent
SINGLE_STEPS = 4 * MAX_TOOL_STEPS  # the pipeline allows up to 4 sub-tasks x 8 steps

SINGLE_PROMPT = ("You are a cross-graph climate research assistant with retrieval tools over three sources.\n\n"
                 + GRAPHS_OVERVIEW + "\n\nGuidance for each source's tools:\n\n"
                 + "\n\n".join(f"[{name}]\n{prompt}" for name, prompt in AGENT_PROMPTS.items())
                 + "\n\nRetrieve what the question needs, then reply with a brief factual summary naming the tables "
                   "you produced (T<id>), row counts, key values, and caveats.")

MCP_INSTRUCTIONS = (EVAL_DIR / "output" / "okn_mcp_instructions.txt").read_text()
GENERIC_PROMPT = ("You answer climate research questions with the Proto-OKN MCP tools below. The server's own "
                  "instructions follow.\n\n" + MCP_INSTRUCTIONS
                  + "\n\nWhen done, reply with a brief factual summary naming the tables you produced (T<id>), "
                    "key values, and caveats.")
NOTOOLS_PROMPT = ("You are a climate research assistant. Answer from your own knowledge. Be concise. Name concrete "
                  "models, datasets or regional climate models where you can. If you cannot answer reliably, say so.")


def tool_loop(system_prompt, functions, goal, context, conversation, emit, agent, max_steps, cache_role=None):
    """Bounded function-calling loop (as agents.run_agent), with a configurable tool set and prompt."""
    by_name = {f.__name__: f for f in functions}
    no_afc = types.AutomaticFunctionCallingConfig(disable=True)
    config = types.GenerateContentConfig(system_instruction=system_prompt, tools=functions, temperature=0.1,
                                         automatic_function_calling=no_afc)
    contents = [types.Content(role="user", parts=[types.Part.from_text(text=f"Goal: {goal}\n\n{context}")])]
    for _ in range(max_steps):
        if cache_role:
            response = ontology.generate(cache_role, contents, temperature=0.1, automatic_function_calling=no_afc)
        else:
            response = client().models.generate_content(model=agents.MODEL, contents=contents, config=config)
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
                result = by_name[call.name](**args)
                if isinstance(result, dict) and "columns" in result:  # a table
                    result.update(id=len(conversation.tables), agent=agent, tool=call.name, args=args)
                    conversation.tables.append(result)
                    emit(dict(type="table", agent=agent, tool=call.name, elapsed=round(time.time() - started, 1),
                              table=result))
                    result = model_view(result)
                else:
                    result = dict(text=str(result)[:40000])
            except Exception as exc:
                emit(dict(type="tool_error", agent=agent, tool=call.name, elapsed=round(time.time() - started, 1),
                          error=str(exc)[:800]))
                result = dict(error=str(exc)[:800])
            parts.append(types.Part.from_function_response(name=call.name, response=result))
        contents.append(types.Content(role="user", parts=parts))
    contents.append(types.Content(role="user", parts=[types.Part.from_text(text="Stop calling tools and summarize now.")]))
    response = client().models.generate_content(
        model=agents.MODEL, contents=contents,
        config=types.GenerateContentConfig(system_instruction=system_prompt, temperature=0.1))
    return response.text or ""


def finish(question, conversation, emit, summaries, first_table, started, merge=True):
    if merge:
        for merged in auto_merge(conversation.tables[first_table:]):
            merged["id"] = len(conversation.tables)
            conversation.tables.append(merged)
            emit(dict(type="table", agent="merge", tool="auto_merge", elapsed=0, table=merged))
    turn_tables = conversation.tables[first_table:]
    final = write_answer(question, conversation, summaries, turn_tables)
    emit(dict(type="final", answer=final.answer_markdown, followups=final.followups[:3],
              table_ids=[t["id"] for t in turn_tables], elapsed=round(time.time() - started, 1)))


# ─── single agent ────────────────────────────────────────────────────────────

def _union_tools(tables):
    seen, out = set(), []
    for fs in build_tools(tables).values():
        for f in fs:
            if f.__name__ not in seen:
                seen.add(f.__name__)
                out.append(f)
    return out


ontology.register("single", SINGLE_PROMPT, _union_tools([]))


def single(question, conversation, emit):
    started = time.time()
    emit(dict(type="plan", entities=[], subtasks=[dict(agent="single", goal=question)]))
    summary = tool_loop(SINGLE_PROMPT, _union_tools(conversation.tables), question,
                        agents.agent_context(question, conversation, []),
                        conversation, emit, "single", SINGLE_STEPS, cache_role="single")
    summaries = [dict(agent="single", goal=question, summary=summary)]
    emit(dict(type="agent_done", step=0, agent="single", summary=summary))
    finish(question, conversation, emit, summaries, 0, started, merge=False)


# ─── pipeline with a restricted tool set or agent set ────────────────────────

def _no_crosswalk_tools(tables):
    return {a: [f for f in fs if f.__name__ != "crosswalk_variable_to_gcmd"] for a, fs in build_tools(tables).items()}


ontology.register("climate_nocw", AGENT_PROMPTS["climate"], _no_crosswalk_tools([])["climate"])


def pipeline(question, conversation, emit, tool_sets, cache_roles, allowed_agents=None):
    """agents.answer with a restricted tool set or agent set (same plan-execute-replan loop and writer)."""
    started = time.time()
    the_plan = plan(question, conversation)
    subtasks = the_plan.subtasks
    if allowed_agents is not None:
        subtasks = [s for s in subtasks if s.agent in allowed_agents]
        if not subtasks:  # planner wanted only unavailable sources: give the whole question to the allowed one
            subtasks = [agents.SubTask(agent=sorted(allowed_agents)[0], goal=question)]
    emit(dict(type="plan", entities=the_plan.entities, subtasks=[s.model_dump() for s in subtasks]))

    def run(agent, goal, context, conversation, emit):
        return tool_loop(AGENT_PROMPTS[agent], tool_sets(conversation.tables)[agent], goal, context, conversation,
                         emit, agent, MAX_TOOL_STEPS, cache_role=cache_roles.get(agent))

    summaries = agents.execute(question, conversation, emit, subtasks, 0, run=run, allowed_agents=allowed_agents)
    finish(question, conversation, emit, summaries, 0, started)


def nocrosswalk(question, conversation, emit):
    pipeline(question, conversation, emit, _no_crosswalk_tools, dict(climate="climate_nocw"))


def only(agent_name):
    def run(question, conversation, emit):
        pipeline(question, conversation, emit, build_tools, dict(climate="climate"), allowed_agents={agent_name})
    run.__name__ = f"only_{agent_name}"
    return run


# ─── generic MCP agent ───────────────────────────────────────────────────────

def _mcp_tools():
    def list_kgs() -> str:
        """List the knowledge graphs in the Proto-OKN federation with descriptions."""
        return okn.call_tool("list_kgs", {})

    def describe_kg(shortname: str) -> str:
        """Prose description of one knowledge graph.

        Args:
            shortname: KG shortname from list_kgs.
        """
        return okn.call_tool("describe_kg", {"shortname": shortname})

    def get_schema(shortname: str, match: str = "") -> str:
        """Classes, predicates and properties of one KG. Call before writing SPARQL.

        Args:
            shortname: KG shortname from list_kgs.
            match: Optional search term ('|' separates alternatives) to return only matching schema items.
        """
        args = {"shortname": shortname}
        if match:
            args["match"] = match
        return okn.call_tool("get_schema", args)

    def get_join_strategy(kg_a: str, kg_b: str = "") -> str:
        """Precomputed, verified recipe for joining two KGs.

        Args:
            kg_a: KG shortname.
            kg_b: Optional second KG shortname.
        """
        return okn.call_tool("get_join_strategy", {"kg_a": kg_a, "kg_b": kg_b or None})

    def find_crosswalks(shortname: str) -> str:
        """Identifier crosswalk predicates (seeAlso, sameAs, exactMatch) in a KG.

        Args:
            shortname: KG shortname.
        """
        return okn.call_tool("find_crosswalks", {"shortname": shortname})

    def sparql_query(query: str) -> dict:
        """Run a SPARQL SELECT on the federation. Scope each KG with GRAPH <https://purl.org/okn/frink/kg/{shortname}>.

        Args:
            query: A complete SPARQL query.
        """
        data = json.loads(okn.call_tool("sparql_query", {"query": query, "compact": True}))
        if "columns" not in data:
            raise RuntimeError(json.dumps(data)[:1500])
        note = data.get("hint") or data.get("diagnosis")
        return dict(title="SPARQL query", source="okn-mcp", columns=data["columns"], rows=data.get("data", []),
                    query=query, note=str(note)[:500] if note else None)

    return [list_kgs, describe_kg, get_schema, get_join_strategy, find_crosswalks, sparql_query]


def generic_mcp(question, conversation, emit):
    started = time.time()
    emit(dict(type="plan", entities=[], subtasks=[dict(agent="generic", goal=question)]))
    summary = tool_loop(GENERIC_PROMPT, _mcp_tools(), question, "", conversation, emit, "generic", SINGLE_STEPS)
    summaries = [dict(agent="generic", goal=question, summary=summary)]
    emit(dict(type="agent_done", step=0, agent="generic", summary=summary))
    finish(question, conversation, emit, summaries, 0, started, merge=False)


# ─── no tools ────────────────────────────────────────────────────────────────

def notools(question, conversation, emit):
    started = time.time()
    response = client().models.generate_content(
        model=agents.MODEL, contents=question,
        config=types.GenerateContentConfig(system_instruction=NOTOOLS_PROMPT, temperature=0.2))
    emit(dict(type="final", answer=response.text or "", followups=[], table_ids=[],
              elapsed=round(time.time() - started, 1)))


VARIANTS = dict(full=agents.answer, single=single, nocrosswalk=nocrosswalk, only_climate=only("climate"),
                only_nasa=only("nasa"), only_esgf=only("esgf"), generic_mcp=generic_mcp, notools=notools)
