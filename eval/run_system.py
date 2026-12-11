"""
Run the chatbot (agents.answer) on benchmark items and record everything.

Each item gets a fresh Conversation. Writes output/runs/<run_name>.jsonl with the
question asked, the final answer, every streamed event (plan, tool calls, tables
with all rows), errors, latency and Gemini token usage. Resumable: items already
in the output file are skipped.

Run: cd eval && python run_system.py --model gemini-2.5-flash --field question_draft
     Local model: python run_system.py --backend ollama --model qwen3.8:27b --field question_draft --workers 1
"""

import argparse
import json
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

EVAL_DIR = Path(__file__).resolve().parent
CHATBOT_DIR = EVAL_DIR.parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="gemini-2.5-flash")
    ap.add_argument("--field", default="question", help="question (frozen wording) or question_draft")
    ap.add_argument("--items", default=str(EVAL_DIR / "output" / "benchmark_draft.jsonl"))
    ap.add_argument("--run-name", default=None)
    ap.add_argument("--ids", default="", help="comma-separated item ids (default: all)")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--variant", default="full", help="see variants.py")
    ap.add_argument("--backend", default="gemini", choices=["gemini", "ollama"],
                    help="ollama: run --model on the local Ollama server (local_backend.py)")
    ap.add_argument("--think", default=None,
                    help="ollama thinking: true/false or a level (low/medium/high); default = the model's own default")
    args = ap.parse_args()

    os.environ["CHATBOT_MODEL"] = args.model  # read by agents at import
    os.chdir(CHATBOT_DIR)
    sys.path.insert(0, str(CHATBOT_DIR))
    from dotenv import load_dotenv
    load_dotenv(CHATBOT_DIR / ".env")
    import agents
    sys.path.insert(0, str(EVAL_DIR))
    local = None
    if args.backend == "ollama":
        from local_backend import OllamaClient
        think = {"true": True, "false": False}.get(str(args.think).lower(), args.think)
        agents._client = local = OllamaClient(think=think)
    from variants import VARIANTS
    answer_fn = VARIANTS[args.variant]

    # Count tokens on every Gemini call (planner, agents, writer, cache-backed calls).
    usage = threading.local()
    models = agents.client().models
    original = models.generate_content

    def counted(*a, **kw):
        response = original(*a, **kw)
        u = response.usage_metadata
        if u is not None and hasattr(usage, "totals"):
            t = usage.totals
            t["calls"] += 1
            t["prompt"] += u.prompt_token_count or 0
            t["cached"] += u.cached_content_token_count or 0
            t["output"] += (u.candidates_token_count or 0) + (u.thoughts_token_count or 0)
        return response

    models.generate_content = counted

    items = [json.loads(l) for l in open(args.items)]
    if args.ids:
        wanted = set(args.ids.split(","))
        items = [it for it in items if it["id"] in wanted]
    out = EVAL_DIR / "output" / "runs" / f"{args.run_name or args.variant + '_' + args.model.replace(':', '-') + '_' + args.field}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    done = {json.loads(l)["id"] for l in open(out)} if out.exists() else set()
    todo = [it for it in items if it["id"] not in done and it.get(args.field)]
    print(f"{len(todo)} items to run ({len(done)} already in {out.name}), model {args.model}")
    write_lock = threading.Lock()

    def run(it):
        usage.totals = dict(calls=0, prompt=0, cached=0, output=0)
        events, conversation = [], agents.Conversation()
        started, error = time.time(), None
        try:
            answer_fn(it[args.field], conversation, events.append)
        except Exception as exc:  # record and move on
            error = f"{type(exc).__name__}: {exc}"
        final = next((e for e in events if e["type"] == "final"), None)
        record = dict(id=it["id"], family=it.get("family") or it.get("template_id"), model=args.model, backend=args.backend, think=args.think,
                      field=args.field, variant=args.variant,
                      question=it[args.field], answer=final["answer"] if final else None, error=error,
                      latency_s=round(time.time() - started, 1), usage=usage.totals,
                      n_tool_calls=sum(e["type"] == "tool_call" for e in events),
                      n_tool_errors=sum(e["type"] == "tool_error" for e in events),
                      events=events)
        with write_lock, out.open("a") as f:
            f.write(json.dumps(record, default=str) + "\n")
        return record

    try:
        with ThreadPoolExecutor(args.workers) as pool:
            for fut in as_completed([pool.submit(run, it) for it in todo]):
                r = fut.result()
                print(f"{r['id']:8} {r['latency_s']:6.1f}s tools={r['n_tool_calls']:2d} errs={r['n_tool_errors']} "
                      f"tokens={r['usage']['prompt']}/{r['usage']['output']} {'ERROR ' + r['error'][:80] if r['error'] else ''}",
                      flush=True)
    finally:
        agents.ontology.close()  # stop billing cache storage
    if local is not None:
        print(f"largest prompt ~{local.models.max_prompt_tokens} tokens (num_ctx {__import__('local_backend').NUM_CTX})")
    print(f"-> {out}")


if __name__ == "__main__":
    main()
