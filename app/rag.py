"""
RAG engine built on Google's Gen AI SDK (`google-genai`, imported as
`from google import genai` — the current unified SDK, not the deprecated
`google-generativeai` package).

Pipeline:
  1. On startup: load hr_policy.txt, split into chunks, embed each chunk
     (gemini-embedding-001) and keep vectors in memory (numpy array).
  2. On each /chat call:
       a. Rewrite the incoming question into a standalone question using
          the conversation history (skipped if there is no history).
       b. Embed the standalone question, retrieve top-k chunks by cosine
          similarity.
       c. Ask Gemini to answer using ONLY the retrieved chunks, and report
          which source file(s) were actually used.
"""

import os
import re
import numpy as np
from google import genai
from google.genai import types

GENERATION_MODEL = "gemini-3.1-flash-lite"
EMBEDDING_MODEL = "gemini-embedding-001"

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data")


def _make_client() -> genai.Client:
    if not os.environ.get("GEMINI_API_KEY"):
        raise RuntimeError(
            "GEMINI_API_KEY environment variable is not set. "
            "Get a key from https://aistudio.google.com/apikey and "
            "export GEMINI_API_KEY=... before starting the server."
        )
    # genai.Client() picks up GEMINI_API_KEY from the environment automatically
    return genai.Client()


def _chunk_text(text: str, filename: str) -> list[dict]:
    """Splits on blank lines (each policy section is a natural paragraph
    chunk). Good enough for a handful of short HR documents; swap for a
    token-aware splitter (e.g. langchain's RecursiveCharacterTextSplitter)
    for larger corpora."""
    raw_chunks = [c.strip() for c in re.split(r"\n\s*\n", text) if c.strip()]
    return [{"text": c, "source": filename} for c in raw_chunks]


class RAGEngine:
    def __init__(self):
        self.client: genai.Client | None = None
        self.chunks: list[dict] = []       # [{"text":..., "source":...}, ...]
        self.embeddings: np.ndarray | None = None
        self._loaded = False

    def load_documents(self):
        """Loads and embeds all .txt files in DATA_DIR. Call once at startup."""
        self.client = _make_client()
        self.chunks = []
        for fname in sorted(os.listdir(DATA_DIR)):
            if not fname.endswith(".txt"):
                continue
            path = os.path.join(DATA_DIR, fname)
            with open(path, "r", encoding="utf-8") as f:
                text = f.read()
            self.chunks.extend(_chunk_text(text, fname))

        if not self.chunks:
            raise RuntimeError(f"No .txt documents found in {DATA_DIR}")

        vectors = []
        for chunk in self.chunks:
            result = self.client.models.embed_content(
                model=EMBEDDING_MODEL,
                contents=chunk["text"],
                config=types.EmbedContentConfig(task_type="RETRIEVAL_DOCUMENT"),
            )
            vectors.append(result.embeddings[0].values)
        self.embeddings = np.array(vectors, dtype=np.float32)
        self._loaded = True

    def _embed_query(self, query: str) -> np.ndarray:
        result = self.client.models.embed_content(
            model=EMBEDDING_MODEL,
            contents=query,
            config=types.EmbedContentConfig(task_type="RETRIEVAL_QUERY"),
        )
        return np.array(result.embeddings[0].values, dtype=np.float32)

    def retrieve(self, query: str, top_k: int = 3) -> list[dict]:
        if not self._loaded:
            raise RuntimeError("RAGEngine.load_documents() must be called first")
        q_vec = self._embed_query(query)
        # cosine similarity against all chunk embeddings
        norms = np.linalg.norm(self.embeddings, axis=1) * np.linalg.norm(q_vec)
        norms[norms == 0] = 1e-8
        sims = (self.embeddings @ q_vec) / norms
        top_idx = np.argsort(-sims)[:top_k]
        return [
            {**self.chunks[i], "score": float(sims[i])}
            for i in top_idx
            if sims[i] > 0.3  # basic relevance floor
        ]

    def rewrite_as_standalone(self, question: str, history_text: str) -> str:
        """Turns a context-dependent follow-up into a standalone question.
        If there's no history, the question is already standalone."""
        if not history_text.strip():
            return question

        prompt = f"""Given the conversation history and a follow-up question,
rewrite the follow-up question so it can be understood on its own,
without needing the earlier conversation. Preserve the original intent
exactly. Do not answer the question, only rewrite it. If the follow-up
question is already standalone, return it unchanged.

Conversation history:
{history_text}

Follow-up question: {question}

Standalone question:"""

        response = self.client.models.generate_content(
            model=GENERATION_MODEL,
            contents=prompt,
        )
        return response.text.strip()

    def generate_answer(self, standalone_question: str, retrieved_chunks: list[dict]) -> tuple[str, list[str]]:
        """Generates a grounded answer using only retrieved chunks.
        Returns (answer_text, list_of_source_filenames_used)."""
        if not retrieved_chunks:
            return (
                "I don't have information about that in the HR policy documents.",
                [],
            )

        context_block = "\n\n".join(
            f"[Source: {c['source']}]\n{c['text']}" for c in retrieved_chunks
        )

        prompt = f"""You are an HR assistant. Answer the question using ONLY
the context below. If the context does not contain the answer, say you
don't have that information — do not make anything up.

Context:
{context_block}

Question: {standalone_question}

Answer concisely and accurately, grounded strictly in the context above:"""

        response = self.client.models.generate_content(
            model=GENERATION_MODEL,
            contents=prompt,
        )
        answer_text = response.text.strip()

        sources_used = sorted({c["source"] for c in retrieved_chunks})
        return answer_text, sources_used


# Single shared instance, loaded once at app startup (see main.py)
rag_engine = RAGEngine()