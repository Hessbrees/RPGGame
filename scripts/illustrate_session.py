"""
Ilustracje do zapisanej sesji, która skończyła się bez obrazów (np. gra uruchomiona bez PyTorch).

Narracje z events.jsonl przechodzą kolejno przez ten sam tor co w grze (tryb deferred: limit obrazów, tempo,
odstęp tur, ważność sceny), ze stanem gry odtworzonym z zapisanych statusów. Pojawienie się wrogów dostaje
pierwszeństwo jak w grze. Kontekstu z lore RAG nie ma - reżyser sceny widzi tylko ostatnie wypowiedzi.
Na koniec raport i PDF sesji są budowane od nowa.

Użycie (w środowisku z PyTorch):
    .venv\\Scripts\\python -m scripts.illustrate_session outputs/sessions/20261207_104806_las_szeptow
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.rerender_session import history_until, make_llm, read_jsonl, state_before  # noqa: E402
from src.game_state.scenario import load_scenario  # noqa: E402
from src.image_gen import IllustrationPipeline, ImageGenConfig  # noqa: E402
from src.orchestrator.game_orchestrator import TURNS_PER_ENCOUNTER  # noqa: E402
from src.session.pdf import html_to_pdf  # noqa: E402
from src.session.recorder import SessionRecorder  # noqa: E402


def enemies_arrive(events: list[dict], event_id: int) -> bool:
    """Narracja o pojawieniu się wrogów: przed nią status bez wrogów, po niej - z wrogami."""
    statuses = [e for e in events if e["type"] == "status"]
    before = [e for e in statuses if e["id"] < event_id]
    after = [e for e in statuses if e["id"] > event_id]
    return bool(after and after[0].get("enemies") and not (before and before[-1].get("enemies")))


def main() -> None:
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description="Dorabia ilustracje do zapisanej sesji")
    parser.add_argument("session", help="Folder sesji (outputs/sessions/...)")
    parser.add_argument("--scenario", default=None, help="Scenariusz (domyślnie z nazwy folderu)")
    parser.add_argument("--no-pdf", action="store_true")
    args = parser.parse_args()

    session = Path(args.session)
    if (session / "images" / "index.jsonl").exists():
        raise SystemExit(f"{session} ma już ilustracje (images/index.jsonl).")
    events = read_jsonl(session / "events.jsonl")
    scenario = load_scenario(args.scenario or session.name.split("_", 2)[2])

    config = ImageGenConfig()
    config.mode = "deferred"
    config.output_dir = str(session / "images")
    # Tak jak w grze: obrazy rozłożone na spodziewaną długość sesji.
    last_turn = max(e.get("turn", 0) for e in events)
    config.planned_turns = min(max(last_turn, 1), TURNS_PER_ENCOUNTER * len(scenario.encounters))
    pipeline = IllustrationPipeline(make_llm(), config, setting=scenario.visual)

    for event in events:
        if event["type"] != "narration":
            continue
        message = {"type": "narration", "turn": event["turn"], "event_id": event["id"],
                   "speaker": event.get("speaker"), "content": event["text"]}
        if enemies_arrive(events, event["id"]):
            message["priority"] = True
        before = len(pipeline.queue)
        pipeline.on_event(message, state_before(events, event["id"]), history_until(events, event["id"]))
        if len(pipeline.queue) > before:
            print(f"tura {event['turn']:>2}: scena {len(pipeline.queue)} | {event['text'][:90]}")

    print(f"Renderuję {len(pipeline.queue)} ilustracji…")
    pipeline.close()
    report = SessionRecorder.load(session).build_report()
    print(f"Raport: {report.resolve().as_uri()}")
    if not args.no_pdf:
        print(f"PDF:    {html_to_pdf(report).as_uri()}")


if __name__ == "__main__":
    main()
