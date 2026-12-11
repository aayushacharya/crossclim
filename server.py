"""
Cross-graph retrieval chatbot: ClimatePub4KG x NASA GES-DISC x ESGF.

Run:  uvicorn server:app --port 8010
"""

import json
import queue
import threading
from contextlib import asynccontextmanager
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

from fastapi import FastAPI, HTTPException, Request  # noqa: E402
from fastapi.responses import FileResponse, StreamingResponse  # noqa: E402
from fastapi.staticfiles import StaticFiles  # noqa: E402
from pydantic import BaseModel  # noqa: E402

import agents  # noqa: E402
import limits  # noqa: E402
from tools import CROSSWALK, okn  # noqa: E402

SCRIPT_DIR = Path(__file__).resolve().parent
STATIC_DIR = SCRIPT_DIR / "static"

EXAMPLE_QUESTIONS = [
    "Which NASA satellite datasets could be used to evaluate precipitation (pr) from CMIP6 historical "
    "experiments, and which models have those runs on ESGF?",
    "Which NASA datasets could evaluate sea surface temperature (tos) from CMIP6 ssp585 runs? Also, list the ESGF tos "
    "datasets from ssp585 experiment with their file download links.",
    "Which regional climate models cover the United States for surface air temperature? Please provide satellite measurements of "
    "these datasets from NASA and simulated datasets from ESGF.",
    "Which climate models are discussed in papers that mention TRMM or GPM, and which NASA precipitation datasets did "
    "those papers use?",
    "What NASA datasets come from the MODIS instrument, and which models and experiments appear in climate papers "
    "that mention MODIS?",
]

@asynccontextmanager
async def lifespan(app: FastAPI):
    # Upload the ontology into context caches now (in the background, so startup is not blocked);
    # expired caches are recreated on the next request that needs them.
    limits.install(agents.client())  # price every Gemini call and stop at the spend cap
    threading.Thread(target=agents.ontology.warm, daemon=True).start()
    yield
    agents.ontology.close()


app = FastAPI(title="ClimatePub4KG x NASA Earth observation chatbot", lifespan=lifespan)
conversations: dict[str, agents.Conversation] = {}
conversations_lock = threading.Lock()


class ChatRequest(BaseModel):
    question: str
    conversation_id: str | None = None


@app.get("/api/health")
def health():
    try:
        mcp = okn.server_info()
    except Exception as exc:
        mcp = dict(error=str(exc))
    return dict(model=agents.MODEL, mcp=mcp, crosswalk_entries=len(CROSSWALK), ontology_caches=agents.ontology.status(),
                spend=limits.spend_status())


@app.get("/api/examples")
def examples():
    return EXAMPLE_QUESTIONS


@app.post("/api/chat")
def chat(request: ChatRequest, http_request: Request):
    if not request.question.strip():
        raise HTTPException(400, "empty question")
    if limits.MAX_QUESTION_CHARS and len(request.question) > limits.MAX_QUESTION_CHARS:
        raise HTTPException(400, f"Question too long (at most {limits.MAX_QUESTION_CHARS} characters).")
    if message := limits.cap_message():
        raise HTTPException(503, message)
    if message := limits.check_rate(limits.client_ip(http_request)):
        raise HTTPException(429, message)
    if not limits.acquire_slot():
        raise HTTPException(503, "The demo is busy answering other questions. Please try again in a minute.")
    with conversations_lock:
        conversation = conversations.get(request.conversation_id or "")
        if conversation is None:
            conversation = agents.Conversation()
            conversations[conversation.id] = conversation

    events: queue.Queue = queue.Queue()

    def worker():
        try:
            agents.answer(request.question.strip(), conversation, events.put)
        except limits.SpendCapReached as exc:
            events.put(dict(type="error", message=str(exc)))
        except Exception as exc:
            events.put(dict(type="error", message=f"{type(exc).__name__}: {exc}"))
        finally:
            limits.release_slot()
            events.put(None)

    threading.Thread(target=worker, daemon=True).start()

    def stream():
        yield json.dumps(dict(type="conversation", conversation_id=conversation.id)) + "\n"
        while (event := events.get()) is not None:
            yield json.dumps(event, default=str) + "\n"

    return StreamingResponse(stream(), media_type="application/x-ndjson")


@app.get("/")
def index():
    return FileResponse(STATIC_DIR / "index.html")


app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
