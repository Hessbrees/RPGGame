import json

from src.rags.chronicle_rag import ChronicleRAG, clean_summary, is_polish


class QueueLLM:
    """Atrapa LLM zwracająca kolejne odpowiedzi z listy."""

    def __init__(self, *answers):
        self.answers = list(answers)
        self.prompts: list[str] = []

    def complete(self, prompt):
        self.prompts.append(prompt)
        return self.answers.pop(0)


def make_chronicle(tmp_path, monkeypatch, llm, entries=12):
    journal = tmp_path / "journal.json"
    journal.write_text(json.dumps([f"Tura {i}: Arin idzie dalej." for i in range(entries)]), encoding="utf-8")
    monkeypatch.setattr(ChronicleRAG, "JOURNAL_FILE", str(journal))
    chronicle = ChronicleRAG.__new__(ChronicleRAG)  # bez budowania indeksu: kompresja używa tylko LLM i pliku
    chronicle.llm = llm
    return chronicle


def test_clean_summary_strips_model_preamble():
    assert clean_summary("Here is a brief summary of the events in 3 sentences:\n\nArin uciekł.") == "Arin uciekł."
    assert clean_summary("Oto podsumowanie: Theron pokonał goblina.") == "Theron pokonał goblina."
    assert clean_summary("Theron pokonał goblina: jednym ciosem.") == "Theron pokonał goblina: jednym ciosem."


def test_language_check():
    assert is_polish("Arin i Theron weszli do lasu, gdzie pokonali goblina.")
    assert not is_polish("Theron killed one goblin and was then attacked by the second goblin.")


def test_compression_retries_when_summary_is_english(tmp_path, monkeypatch):
    llm = QueueLLM(
        "Here is a brief summary:\n\nTheron killed the goblin and Arin was wounded by the wolf.",
        "Theron zabił goblina, a wilk zranił Arina.",
    )
    chronicle = make_chronicle(tmp_path, monkeypatch, llm)
    assert chronicle.compress_journal() == "Theron zabił goblina, a wilk zranił Arina."
    assert len(llm.prompts) == 2 and "WYŁĄCZNIE po polsku" in llm.prompts[0]
    assert chronicle.latest_summary() == "Theron zabił goblina, a wilk zranił Arina."
    assert chronicle.entry_count() == 6


def test_polish_summary_needs_one_call(tmp_path, monkeypatch):
    llm = QueueLLM("Oto podsumowanie: Arin i Theron przeszli przez las.")
    chronicle = make_chronicle(tmp_path, monkeypatch, llm)
    assert chronicle.compress_journal() == "Arin i Theron przeszli przez las."
    assert len(llm.prompts) == 1
