"""Recent turns of each conversation, held in this process only."""

import time
from collections.abc import Callable
from dataclasses import dataclass
from threading import Lock

from cowbot.rag import MAX_TURNS, Source, Turn


@dataclass(frozen=True)
class StoredTurn(Turn):
    sources: list[Source]


class Conversations:
    def __init__(
        self,
        max_turns: int = MAX_TURNS,
        idle_seconds: float = 3600,
        clock: Callable[[], float] = time.monotonic,
    ):
        self._max_turns = max_turns
        self._idle_seconds = idle_seconds
        self._clock = clock
        self._lock = Lock()
        self._turns: dict[str, tuple[float, list[StoredTurn]]] = {}

    def __len__(self) -> int:
        return len(self._turns)

    def get(self, session_id: str) -> list[StoredTurn]:
        with self._lock:
            return list(self._current(session_id))

    def add(self, session_id: str, turn: StoredTurn) -> None:
        with self._lock:
            turns = [*self._current(session_id), turn][-self._max_turns :]
            self._turns[session_id] = (self._clock(), turns)

    def clear(self, session_id: str) -> None:
        with self._lock:
            self._turns.pop(session_id, None)

    def _current(self, session_id: str) -> list[StoredTurn]:
        """Drop every idle conversation, then return this one. The lock must be held."""
        oldest = self._clock() - self._idle_seconds
        self._turns = {key: value for key, value in self._turns.items() if value[0] >= oldest}
        return self._turns.get(session_id, (0, []))[1]
