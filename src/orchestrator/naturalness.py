"""
Metryki naturalności sesji liczone z zapisu zdarzeń (outputs/sessions/*/events.jsonl), bez udziału LLM.

Mierzą to, czym nasze sesje różniły się od prawdziwych: proporcję walki do rozmowy, monotonię akcji w walce,
sztywną kolejkę mówienia (każdy dokładnie raz, zawsze w tej samej kolejności), brak reakcji na upadek
towarzysza, pytania graczy bez odpowiedzi, zwroty nadużywane przez MG i rozmowy z NPC, których już nie ma.
Wszystkie wskaźniki to heurystyki - służą do porównania sesji przed i po zmianach, a nie do oceny absolutnej.
"""
import json
import re
from pathlib import Path

from src.agents.text_utils import STOPWORDS, _words, overused_phrases

DECLARED_ATTACK = re.compile(r"AKCJA\s*:\s*(?:atak|atakuj)", re.IGNORECASE)
# Zwrot uznajemy za natrętny, gdy pojawia się w tylu różnych opisach MG.
OVERUSED_MIN = 5
# Ile kolejnych wypowiedzi graczy po upadku towarzysza sprawdzamy, szukając reakcji.
DOWNED_WINDOW = 6
# Ile wydarzeń po pytaniu do MG szukamy odpowiedzi.
ANSWER_WINDOW = 8


def load_events(path: str | Path) -> list[dict]:
    """Zdarzenia sesji z pliku events.jsonl (albo z folderu sesji)."""
    path = Path(path)
    if path.is_dir():
        path = path / "events.jsonl"
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _content_stems(text: str) -> set[str]:
    return {w[:5] for w in _words(text) if len(w) >= 5 and w not in STOPWORDS}


def _free_rounds(events: list[dict]) -> list[list[dict]]:
    """Rundy rozmowy: wypowiedzi graczy między kolejnymi odpowiedziami MG w fazie swobodnej."""
    rounds: list[list[dict]] = []
    current: list[dict] = []
    phase = "free"
    for e in events:
        if e.get("type") == "phase":
            phase = e.get("phase", phase)
            current = []
            continue
        if phase != "free":
            continue
        if e.get("type") == "dialog" and not e.get("npc") and not e.get("ooc"):
            current.append(e)
        elif e.get("type") == "narration" and current:
            rounds.append(current)
            current = []
    return rounds


def _party(events: list[dict]) -> list[str]:
    header = next((e for e in events if e.get("type") == "header"), {})
    return [p["name"] for p in header.get("players", []) if p.get("name")]


def naturalness_metrics(events: list[dict]) -> dict:
    """Zestaw wskaźników naturalności jednej sesji (patrz opis modułu)."""
    party = _party(events)
    phases = [e.get("phase") for e in events if e.get("type") == "phase"]
    actions = [e for e in events if e.get("type") == "action"]
    dialogs = [e for e in events if e.get("type") == "dialog"]
    fights = [e for e in events if e.get("type") == "system" and (e.get("text") or "").startswith("Koniec starcia")]
    player_dialogs = [e for e in dialogs if not e.get("npc") and not e.get("ooc")]
    gm = [e.get("text", "") for e in events if e.get("type") == "narration"]

    rounds = _free_rounds(events)
    fixed = sum(1 for r in rounds if [e.get("speaker") for e in r] == party) if party else 0
    lines_per_round = [len(r) for r in rounds]

    # Reakcja drużyny na upadek towarzysza: czy w kolejnych wypowiedziach graczy pada jego imię.
    downed_total = downed_reacted = 0
    for i, e in enumerate(events):
        text = e.get("text", "")
        if e.get("type") != "system" or "nieprzytomn" not in text:
            continue
        name = next((p for p in party if text.startswith(p)), "")
        if not name or any(p.get("type") == "system" and p.get("text") == text for p in events[max(0, i - 12):i]):
            continue   # ten sam komunikat w kolejnej rundzie to nie nowy upadek
        downed_total += 1
        stem = name[:-1] if name.lower().endswith("a") else name
        later = [x for x in events[i + 1:] if x.get("type") in ("dialog", "action") and x.get("speaker") in party
                 and x.get("speaker") != name][:DOWNED_WINDOW]
        if any(stem.lower() in x.get("text", "").lower() for x in later):
            downed_reacted += 1

    # Pytania do MG bez odpowiedzi: żadna z kolejnych narracji MG nie dzieli z pytaniem słowa treściowego.
    questions = answered = 0
    for i, e in enumerate(events):
        question = e.get("question") or ""
        if e.get("type") != "dialog" or not question:
            continue
        questions += 1
        stems = _content_stems(question)
        replies = [x.get("text", "") for x in events[i + 1:i + 1 + ANSWER_WINDOW] if x.get("type") == "narration"]
        if stems and any(stems & _content_stems(r) for r in replies):
            answered += 1

    # Zwroty do NPC, który już odszedł (komunikat systemu "X odchodzi…", "X znika…").
    gone: list[str] = []
    absent_addressed = 0
    npc_names = {e.get("speaker") for e in dialogs if e.get("npc")}
    for e in events:
        text = e.get("text", "")
        if e.get("type") == "system":
            for name in npc_names:
                if name and text.startswith(name) and name not in gone:
                    gone.append(name)
        elif e.get("type") in ("dialog", "action") and e.get("speaker") in party:
            if any(name.lower()[:4] in text.lower() for name in gone if name):
                absent_addressed += 1

    attack_actions = sum(1 for a in actions if DECLARED_ATTACK.search(a.get("text", "")))
    combat_rounds = sum(1 for p in phases if p == "combat")
    return {
        "rounds_total": len(phases),
        "combat_round_share": combat_rounds / len(phases) if phases else 0.0,
        "scenes": sum(1 for e in events if e.get("type") == "system" and e.get("text", "").startswith("Scena:")),
        "attack_action_share": attack_actions / len(actions) if actions else 0.0,
        "free_rounds": len(rounds),
        "fixed_order_round_share": fixed / len(rounds) if rounds else 0.0,
        "lines_per_round_min": min(lines_per_round) if lines_per_round else 0,
        "lines_per_round_max": max(lines_per_round) if lines_per_round else 0,
        "player_lines": len(player_dialogs),
        "npc_lines": sum(1 for e in dialogs if e.get("npc")),
        "table_talk_lines": sum(1 for e in dialogs if e.get("ooc")),
        "avoid_attempts": sum(1 for e in dialogs if e.get("intent") == "ominięcie"),
        "threats_avoided": sum(1 for e in events if e.get("type") == "system"
                               and (e.get("text") or "").startswith(("Drużyna omija zagrożenie",
                                                                     "Drużyna odchodzi bez walki"))),
        "fights": len(fights),
        "rounds_per_fight": phases.count("combat") / len(fights) if fights else None,
        "enemies_broken": sum(1 for e in events if e.get("type") == "system"
                              and (e.get("text") or "").endswith(("poddaje się.", "traci ducha walki i ucieka."))),
        "downed_events": downed_total,
        "downed_reaction_share": downed_reacted / downed_total if downed_total else None,
        "questions": questions,
        "unanswered_question_share": (questions - answered) / questions if questions else None,
        "absent_npc_addressed": absent_addressed,
        "gm_words_mean": sum(len(_words(t)) for t in gm) / len(gm) if gm else 0.0,
        "gm_overused_phrases": overused_phrases(gm, min_count=OVERUSED_MIN),
    }
