from contextlib import contextmanager
from datetime import datetime

from .console import GameConsole
from .recorder import SessionRecorder


class SessionLog:
    """
    Jedno miejsce, przez które przechodzi wszystko, co dzieje się w sesji: zdarzenie jest pokazywane
    w terminalu (GameConsole) i – jeśli jest rejestrator – zapisywane do events.jsonl i raportu HTML.

    Typy zdarzeń: header, phase, narration, dialog, action, mechanics, state_change, system, status, ending.
    """

    def __init__(self, console: GameConsole | None = None, recorder: SessionRecorder | None = None):
        self.console = console or GameConsole()
        self.recorder = recorder
        self._next_id = 0

    def emit(self, type: str, text: str = "", speaker: str | None = None, turn: int = 0, **extra) -> int:
        event = {
            "id": self._next_id,
            "time": datetime.now().isoformat(timespec="seconds"),
            "turn": turn,
            "type": type,
            "speaker": speaker,
            "text": text,
            **extra,
        }
        self._next_id += 1
        self.console.show(event)
        if self.recorder:
            self.recorder.record(event)
        return event["id"]

    def update_meta(self, **fields) -> None:
        if self.recorder:
            self.recorder.update_meta(**fields)

    def checkpoint(self) -> None:
        """Odświeża raport HTML (można go oglądać w przeglądarce w trakcie gry)."""
        if self.recorder:
            self.recorder.build_report()

    def finish(self, status: str):
        """Zamyka sesję: zapisuje wynik i buduje końcowy raport. Zwraca ścieżkę raportu albo None."""
        return self.recorder.finish(status) if self.recorder else None

    @contextmanager
    def waiting(self, label: str):
        with self.console.waiting(label):
            yield
