from contextlib import asynccontextmanager

from dotenv import load_dotenv
load_dotenv()  # reads .env in the project root into os.environ (GEMINI_API_KEY)

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from app.memory import session_store
from app.rag import rag_engine


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Load + embed documents once at startup instead of per-request
    rag_engine.load_documents()
    yield


app = FastAPI(title="HR Conversational RAG API", lifespan=lifespan)


# ---------- Schemas ----------

class ChatRequest(BaseModel):
    session_id: str
    question: str = Field(..., min_length=1)


class ChatResponse(BaseModel):
    session_id: str
    answer: str
    sources_used: list[str]
    standalone_question: str  # exposed for transparency/debugging


class NewSessionResponse(BaseModel):
    session_id: str


class HistoryTurn(BaseModel):
    question: str
    standalone_question: str
    answer: str
    sources: list[str]
    timestamp: str


class HistoryResponse(BaseModel):
    session_id: str
    messages: list[HistoryTurn]


# ---------- Endpoints ----------

@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/session/new", response_model=NewSessionResponse)
def new_session():
    session_id = session_store.create_session()
    return {"session_id": session_id}


@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest):
    if not session_store.exists(req.session_id):
        raise HTTPException(status_code=404, detail="session_id not found. Create one via POST /session/new")

    # 1. Build standalone question from history (no-op if first question)
    history_text = session_store.get_recent_turns_as_text(req.session_id)
    standalone_question = rag_engine.rewrite_as_standalone(req.question, history_text)

    # 2. Retrieve relevant chunks for the standalone question
    retrieved = rag_engine.retrieve(standalone_question, top_k=3)

    # 3. Generate a grounded answer
    answer, sources_used = rag_engine.generate_answer(standalone_question, retrieved)

    # 4. Persist turn to session history
    session_store.add_turn(
        session_id=req.session_id,
        question=req.question,
        standalone_question=standalone_question,
        answer=answer,
        sources=sources_used,
    )

    return {
        "session_id": req.session_id,
        "answer": answer,
        "sources_used": sources_used,
        "standalone_question": standalone_question,
    }


@app.get("/session/{session_id}/history", response_model=HistoryResponse)
def get_history(session_id: str):
    history = session_store.get_history(session_id)
    if history is None:
        raise HTTPException(status_code=404, detail="session_id not found")
    return {"session_id": session_id, "messages": history}