"""
Porównanie naturalności zapisanych sesji (metryki z src/orchestrator/naturalness.py).

Przykład:
  python -m scripts.session_naturalness outputs/sessions/20261208_141958_las_szeptow outputs/sessions/20261209_031611_las_szeptow
  python -m scripts.session_naturalness --last 3
"""
import argparse
import sys
from pathlib import Path

from src.orchestrator.naturalness import load_events, naturalness_metrics

SESSIONS_DIR = Path("outputs/sessions")
LABELS = {
    "rounds_total": "tury",
    "combat_round_share": "udział tur walki",
    "scenes": "sceny",
    "attack_action_share": "akcje „Atakuję” w walce",
    "free_rounds": "rundy rozmowy",
    "fixed_order_round_share": "rundy w sztywnej kolejce",
    "lines_per_round_min": "wypowiedzi w rundzie (min)",
    "lines_per_round_max": "wypowiedzi w rundzie (max)",
    "player_lines": "wypowiedzi graczy",
    "npc_lines": "wypowiedzi NPC",
    "table_talk_lines": "rozmowa przy stole (poza postacią)",
    "avoid_attempts": "próby ominięcia zagrożenia",
    "threats_avoided": "ominięte zagrożenia (także odejście bez walki)",
    "fights": "rozegrane walki",
    "rounds_per_fight": "rundy na walkę",
    "enemies_broken": "wrogowie złamani (ucieczka, poddanie)",
    "downed_events": "upadki bohaterów",
    "downed_reaction_share": "reakcja drużyny na upadek",
    "questions": "pytania do MG",
    "unanswered_question_share": "pytania bez odpowiedzi",
    "absent_npc_addressed": "zwroty do NPC, których już nie ma",
    "gm_words_mean": "średnia długość opisu MG (słowa)",
}


def _fmt(value) -> str:
    if value is None:
        return "-"
    if isinstance(value, float):
        return f"{value:.0%}" if value <= 1 else f"{value:.1f}"
    return str(value)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("sessions", nargs="*", help="Foldery sesji albo pliki events.jsonl")
    parser.add_argument("--last", type=int, default=0, help="Ostatnie N sesji z outputs/sessions")
    args = parser.parse_args(argv)

    paths = [Path(p) for p in args.sessions]
    if args.last:
        paths += sorted(p for p in SESSIONS_DIR.iterdir() if (p / "events.jsonl").is_file())[-args.last:]
    if not paths:
        parser.error("podaj foldery sesji albo --last N")

    results = [(p.name if p.is_dir() else p.parent.name, naturalness_metrics(load_events(p))) for p in paths]
    width = max(len(label) for label in LABELS.values())
    print(" " * width + "  " + "  ".join(f"{name[:15]:>15}" for name, _ in results))
    for key, label in LABELS.items():
        print(f"{label:<{width}}  " + "  ".join(f"{_fmt(m[key]):>15}" for _, m in results))
    for name, metrics in results:
        phrases = ", ".join(f"„{p}” ×{c}" for p, c in metrics["gm_overused_phrases"]) or "brak"
        print(f"\nNatrętne zwroty MG ({name}): {phrases}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
