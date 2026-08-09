"""
In-memory session store.

Each session_id maps to an ordered list of turns:
    { "question": str, "standalone_question": str, "answer": str, "sources": [str, ...] }

This is intentionally simple (a Python dict) so it satisfies the assignment's
"store in memory" requirement. Swap this for Redis / a DB in production —
the interface (get, create, add_turn) is the only thing callers depend on.
"""

import uuid
import threading
from datetime import datetime, timezone
from typing import Optional


class SessionStore:
    def __init__(self):
        self._sessions: dict[str, dict] = {}
        self._lock = threading.Lock()  # guards against concurrent request races

    def create_session(self) -> str:
        session_id = str(uuid.uuid4())
        with self._lock:
            self._sessions[session_id] = {
                "created_at": datetime.now(timezone.utc).isoformat(),
                "messages": [],  # list of turn dicts, see module docstring
            }
        return session_id

    def exists(self, session_id: str) -> bool:
        return session_id in self._sessions

    def get_history(self, session_id: str) -> Optional[list[dict]]:
        session = self._sessions.get(session_id)
        return session["messages"] if session else None

    def add_turn(
        self,
        session_id: str,
        question: str,
        standalone_question: str,
        answer: str,
        sources: list[str],
    ) -> None:
        with self._lock:
            self._sessions[session_id]["messages"].append(
                {
                    "question": question,
                    "standalone_question": standalone_question,
                    "answer": answer,
                    "sources": sources,
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                }
            )

    def get_recent_turns_as_text(self, session_id: str, max_turns: int = 6) -> str:
        """Formats the last N turns as plain text for prompting the LLM.
        Uses the *standalone* question (not the raw follow-up) so the
        rewriting step always sees fully-resolved prior context."""
        messages = self._sessions.get(session_id, {}).get("messages", [])
        recent = messages[-max_turns:]
        lines = []
        for turn in recent:
            lines.append(f"User: {turn['standalone_question']}")
            lines.append(f"Assistant: {turn['answer']}")
        return "\n".join(lines)


# Single shared instance used across the app (simple singleton pattern)
session_store = SessionStore()