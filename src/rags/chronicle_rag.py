import json
import re
from datetime import datetime
from pathlib import Path
from src.agents.text_utils import safe_complete

from .base_rag import BaseRAG

SUMMARY_PROMPT = (
    "Podsumuj zwięźle poniższe zdarzenia z rozgrywki RPG w maksymalnie 3 zdaniach.\n"
    "Pisz WYŁĄCZNIE po polsku, w czasie przeszłym, używając imion postaci. "
    "Zwróć samo podsumowanie: bez wstępu (np. „Oto podsumowanie”), nagłówków i komentarzy.\n\n"
    "Zdarzenia:\n"
)
RETRY_NOTE = "Poprzednie podsumowanie nie było napisane po polsku. Napisz je jeszcze raz, tylko po polsku.\n\n"
# Powyżej takiego udziału angielskich słów funkcyjnych streszczenie uznajemy za angielskie.
MAX_ENGLISH_RATIO = 0.08
# Wstęp typu "Here is a brief summary of the events in 3 sentences:" albo "Oto podsumowanie:".
PREAMBLE = re.compile(r"^\s*(?:here\s+is|here's|sure|oto|poniżej|podsumowanie)\b[^\n:]*:\s*", re.IGNORECASE)


def clean_summary(text: str) -> str:
    """Usuwa wstęp modelu przed właściwym streszczeniem."""
    return PREAMBLE.sub("", text.strip(), count=1).strip()


def is_polish(text: str) -> bool:
    # Import lokalny: src.orchestrator importuje moduły RAG, więc import na górze pliku byłby cykliczny.
    from src.orchestrator.transcript_metrics import english_word_ratio

    return english_word_ratio(text) <= MAX_ENGLISH_RATIO


class ChronicleRAG(BaseRAG):
    """
    Kronikarz RAG – pamięć całej opowieści.
    Odpowiada za:
    - Przeszłe wydarzenia, imiona NPC-ów spotkanych dawno temu, sojusze i zdrady.
    - Cykliczne kompresowanie dziennika i wyszukiwanie danych.
    - Toolcalling do zapisu nowych wpisów w historii rozgrywki.
    """

    COLLECTION_NAME = "chronicle"
    DATA_DIR = "./data/chronicle"
    JOURNAL_FILE = "./data/chronicle/journal.json"

    @classmethod
    def start_session(cls) -> Path | None:
        """Archiwizuje dziennik poprzedniej sesji (data/chronicle/archive/) i zaczyna z pustym. Zwraca ścieżkę archiwum."""
        journal_path = Path(cls.JOURNAL_FILE)
        if not journal_path.exists():
            return None
        archived = None
        try:
            has_entries = bool(json.loads(journal_path.read_text(encoding="utf-8")))
        except json.JSONDecodeError:
            has_entries = True  # uszkodzony plik też archiwizujemy, nie kasujemy
        if has_entries:
            archive_dir = journal_path.parent / "archive"
            archive_dir.mkdir(parents=True, exist_ok=True)
            archived = archive_dir / f"journal_{datetime.now():%Y%m%d_%H%M%S}.json"
            journal_path.replace(archived)
        journal_path.write_text("[]", encoding="utf-8")
        return archived

    def entry_count(self) -> int:
        journal_path = Path(self.JOURNAL_FILE)
        if not journal_path.exists():
            return 0
        return len(json.loads(journal_path.read_text(encoding="utf-8")))

    def latest_summary(self) -> str:
        """Ostatnie streszczenie z kompresji dziennika (puste, jeśli dziennik nie był jeszcze kompresowany)."""
        journal_path = Path(self.JOURNAL_FILE)
        if not journal_path.exists():
            return ""
        entries = json.loads(journal_path.read_text(encoding="utf-8"))
        prefix = "[PODSUMOWANIE] "
        for entry in entries:
            if isinstance(entry, str) and entry.startswith(prefix):
                return entry[len(prefix):]
        return ""

    def add_entry(self, entry: str) -> None:
        """Zapisuje nowe zdarzenie do dziennika rozgrywki."""
        journal_path = Path(self.JOURNAL_FILE)
        journal_path.parent.mkdir(parents=True, exist_ok=True)

        entries: list = []
        if journal_path.exists():
            with open(journal_path, "r", encoding="utf-8") as f:
                entries = json.load(f)

        entries.append(entry)

        with open(journal_path, "w", encoding="utf-8") as f:
            json.dump(entries, f, ensure_ascii=False, indent=2)

    def compress_journal(self) -> str:
        """
        Kompresuje dziennik – podsumowuje starsze wpisy za pomocą LLM,
        aby ograniczyć zużycie tokenów przy długich rozgrywkach.
        """
        journal_path = Path(self.JOURNAL_FILE)
        if not journal_path.exists():
            return "Brak wpisów do skompresowania."

        with open(journal_path, "r", encoding="utf-8") as f:
            entries: list = json.load(f)

        if len(entries) < 10:
            return "Za mało wpisów do kompresji."

        old_entries = entries[:-5]
        recent_entries = entries[-5:]

        summary_prompt = SUMMARY_PROMPT + "\n".join(old_entries)
        summary = clean_summary(safe_complete(self.llm, summary_prompt))
        if not is_polish(summary):
            # Streszczenie trafia do kontekstu graczy, więc angielski tekst psułby język całej rozgrywki.
            summary = clean_summary(safe_complete(self.llm, RETRY_NOTE + summary_prompt))

        compressed = [f"[PODSUMOWANIE] {summary}"] + recent_entries
        with open(journal_path, "w", encoding="utf-8") as f:
            json.dump(compressed, f, ensure_ascii=False, indent=2)

        return summary
