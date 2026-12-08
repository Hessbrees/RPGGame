import json
from pathlib import Path

from src.session import GameConsole, SessionLog, SessionRecorder
from src.session.console import split_declared_action
from src.session.report import render_index, render_session

STATUS = {
    "type": "status", "turn": 1, "difficulty": 1.0, "mode": "turowa",
    "players": [{"name": "Arin", "hp": 90, "max_hp": 100, "active": True, "inventory": ["sztylet"]}],
    "enemies": [{"name": "Goblin 1", "hp": 10, "max_hp": 18}],
}


def sample_events():
    events = [
        {"type": "header", "turn": 0, "scenario": "Las Szeptów", "vibe": "trudna",
         "players": [{"name": "Arin", "class": "złodziej"}]},
        {"type": "narration", "turn": 0, "speaker": "GM", "text": "Mgła gęstnieje.\n\nSłychać **szepty**."},
        {"type": "phase", "turn": 1, "phase": "combat"},
        dict(STATUS),
        {"type": "action", "turn": 1, "speaker": "Arin", "text": "Skradam się <cicho>.\nAKCJA: Atakuję Goblina 1"},
        {"type": "mechanics", "turn": 1, "speaker": "Arin", "lines": [
            "Arin atakuje: Goblin 1 (sztylet): k20=15+3=18 vs AC 12 - trafienie, 8 obrażeń (Goblin 1: HP 18 -> 10).",
            "Goblin 2 atakuje: Arin: k20=2+3=5 vs AC 13 - pudło.",
        ]},
        {"type": "narration", "turn": 1, "speaker": "GM", "text": "Ostrze trafia."},
        {"type": "state_change", "turn": 1, "speaker": "Arin", "changes": ["HP 100 -> 90"]},
        {"type": "ending", "turn": 2, "text": "Limit tur wyczerpany."},
    ]
    for i, e in enumerate(events):
        e["id"] = i
    return events


def test_declared_action_is_split_from_description():
    assert split_declared_action("Patrzę.\n**AKCJA:** Obrona") == ("Patrzę.", "Obrona")
    assert split_declared_action("Tylko opis") == ("Tylko opis", "")


def test_report_shows_conversation_rolls_party_and_illustration_next_to_its_narration():
    images = [{"image_file": "turn_001_000.png", "turn": 1, "event_id": 6, "prompt": "a goblin", "seed": 42,
               "scene": {"importance": 5}}]
    page = render_session({"scenario": "Las Szeptów", "status": "limit", "players": [{"name": "Arin", "class": "złodziej"}]},
                          sample_events(), images)
    assert "Las Szeptów" in page and "Limit tur" in page
    assert "Deklaracja:</b>Atakuję Goblina 1" in page
    assert "&lt;cicho&gt;" in page                       # tekst modelu jest escapowany
    assert "<strong>szepty</strong>" in page
    assert "roll hit" in page and "roll miss" in page and "8 obrażeń" in page
    assert "HP 90/100" in page and "Goblin 1 10/18" in page
    assert page.index("Ostrze trafia.") < page.index("images/turn_001_000.png")
    assert "Limit tur wyczerpany." in page
    assert "http-equiv='refresh'" not in page


def test_running_session_refreshes_and_unmatched_image_goes_to_its_turn():
    images = [{"image_file": "a.png", "turn": 1, "event_id": None}]
    page = render_session({"scenario": "X", "status": "running"}, sample_events(), images)
    assert "http-equiv='refresh'" in page and "Sesja w toku" in page
    assert page.index("id='tura-1'") < page.index("images/a.png")


def test_recorder_writes_events_meta_report_and_index(tmp_path):
    rec = SessionRecorder(tmp_path, name="Las Szeptów", meta={"scenario": "Las Szeptów"})
    assert rec.dir.name.endswith("las_szeptow")
    log = SessionLog(GameConsole(fancy=False), rec)
    log.emit("narration", "Witajcie.", speaker="GM", turn=0)
    narration_id = log.emit("narration", "Goblin wyskakuje.", speaker="GM", turn=1)
    rec.images_dir.mkdir()
    (rec.images_dir / "turn_001_000.png").write_bytes(b"png")
    (rec.images_dir / "index.jsonl").write_text(
        json.dumps({"image_file": "turn_001_000.png", "turn": 1, "event_id": narration_id}) + "\n", encoding="utf-8")

    report = log.finish("victory")

    lines = rec.events_path.read_text(encoding="utf-8").splitlines()
    assert [json.loads(line)["text"] for line in lines] == ["Witajcie.", "Goblin wyskakuje."]
    meta = json.loads(rec.meta_path.read_text(encoding="utf-8"))
    assert meta["status"] == "victory" and meta["images"] == 1 and meta["turns"] == 1
    html = report.read_text(encoding="utf-8")
    assert "src='data:image/png;base64,cG5n'" in html        # obraz osadzony: raport to jeden plik
    assert "images/turn_001_000.png" not in html
    index = rec.index_path.read_text(encoding="utf-8")
    assert f"{rec.dir.name}/session.html" in index and "Zwycięstwo" in index


def test_index_lists_newest_session_first():
    page = render_index([
        {"folder": "b", "scenario": "Nowa", "started": "2026-12-06T10:00:00"},
        {"folder": "a", "scenario": "Stara", "started": "2026-12-01T10:00:00"},
    ])
    assert page.index("Nowa") < page.index("Stara")


def test_plain_console_keeps_transcript_format(capsys):
    console = GameConsole(fancy=False)
    for e in sample_events():
        console.show(e)
    out = capsys.readouterr().out
    assert "GM: Ostrze trafia." in out
    assert "[Mechanika] Arin atakuje" in out
    assert "[Stan] Arin: HP 100 -> 90" in out
    assert "--- STARCIE (TRYB TUROWY) ---" in out
    assert "Koniec gry!" in out


def test_rich_console_renders_every_event_type(capsys):
    console = GameConsole(fancy=True)
    for e in sample_events():
        console.show(e)
    with console.waiting("Mistrz Gry myśli…"):
        pass
    out = capsys.readouterr().out
    assert "Mistrz Gry" in out and "Atakuję Goblina 1" in out and "Goblin 1" in out


def test_launcher_opens_newest_report_in_browser(tmp_path, monkeypatch):
    import sys
    from src.session import __main__ as launcher
    for name in ("20261201_100000_a", "20261206_100000_b"):
        (tmp_path / name).mkdir()
        (tmp_path / name / "session.html").write_text("x", encoding="utf-8")
        (tmp_path / name / "session.json").write_text("{}", encoding="utf-8")
        (tmp_path / name / "events.jsonl").write_text("", encoding="utf-8")
    opened = []
    monkeypatch.setattr(launcher.webbrowser, "open", opened.append)
    monkeypatch.setattr(sys, "argv", ["launcher", "--root", str(tmp_path)])
    launcher.main()
    assert opened == [(tmp_path / "20261206_100000_b" / "session.html").resolve().as_uri()]


def test_free_talk_shows_speech_deed_and_question_separately(capsys):
    event = {"id": 1, "type": "dialog", "turn": 0, "speaker": "Arin", "text": "„Idziemy.” (robi: badam ślady)",
             "speech": "Idziemy.", "deed": "badam ślady", "question": "Czyje to ślady?"}
    page = render_session({"scenario": "X", "status": "limit"}, [event], [])
    assert "„Idziemy.”" in page and "Robi:</b>badam ślady" in page and "Pyta MG:</b>Czyje to ślady?" in page
    GameConsole(fancy=True).show(event)
    out = capsys.readouterr().out
    assert "robi: badam ślady" in out and "pyta MG: Czyje to ślady?" in out


def test_inline_declared_action_is_split_too():
    from src.game_state.combat import extract_declared_action
    text = "Widzę, że Theron jest gotów do walki. AKCJA: Obrona, stawiam się w pozycji gotowej."
    assert split_declared_action(text) == ("Widzę, że Theron jest gotów do walki.", "Obrona, stawiam się w pozycji gotowej.")
    assert extract_declared_action(text) == "Obrona, stawiam się w pozycji gotowej."
    assert split_declared_action("REAKCJA: brak")[1] == ""   # tylko samodzielne słowo AKCJA


def test_launcher_pdf_rebuilds_report_and_prints_every_session(tmp_path, monkeypatch):
    import sys
    from src.session import __main__ as launcher
    for name in ("20261201_100000_a", "20261206_100000_b"):
        rec = SessionRecorder(tmp_path, name=name)
        SessionLog(GameConsole(fancy=False), rec).finish("limit")
    printed = []
    monkeypatch.setattr(launcher, "find_browser", lambda: "edge.exe")
    monkeypatch.setattr(launcher, "html_to_pdf", lambda report, browser: printed.append(report) or report.with_suffix(".pdf"))
    monkeypatch.setattr(sys, "argv", ["launcher", "--root", str(tmp_path), "--pdf", "--all"])
    launcher.main()
    assert len(printed) == 2 and all(p.name == "session.html" and p.exists() for p in printed)


def test_pdf_export_calls_headless_browser_and_report_has_print_style(tmp_path, monkeypatch):
    from src.session import pdf
    report = tmp_path / "session.html"
    report.write_text(render_session({"scenario": "X", "status": "limit"}, sample_events(), []), encoding="utf-8")
    assert "@media print" in report.read_text(encoding="utf-8")
    calls = []

    def fake_run(cmd, **kwargs):
        calls.append(cmd)
        target = next(a for a in cmd if a.startswith("--print-to-pdf=")).split("=", 1)[1]
        Path(target).write_bytes(b"%PDF-1.7")

    monkeypatch.setattr(pdf.subprocess, "run", fake_run)
    out = pdf.html_to_pdf(report, browser="edge.exe")
    assert out == report.with_suffix(".pdf").resolve() and out.read_bytes().startswith(b"%PDF")
    assert "--headless=new" in calls[0] and calls[0][-1] == report.resolve().as_uri()


def test_pdf_export_without_browser_raises_clear_error(tmp_path, monkeypatch):
    import pytest
    from src.session import pdf
    monkeypatch.setattr(pdf, "find_browser", lambda: None)
    with pytest.raises(RuntimeError, match="Edge ani Chrome"):
        pdf.html_to_pdf(tmp_path / "session.html")


def test_item_uses_are_read_from_mechanics_and_shown_with_icons(tmp_path, monkeypatch):
    import json as _json

    from PIL import Image

    from src.session import recorder as recorder_module
    from src.session.items import item_uses, parse_line, session_items, summarize

    assert parse_line("Lyra atakuje: Goblin 1 (łuk): k20=15+3=18 vs AC 12 - trafienie, 6 obrażeń").item == "łuk"
    assert parse_line("Goblin 1 atakuje: Lyra: k20=4+2=6 vs AC 13 - pudło.") is None        # atak wroga
    use = parse_line("Brom używa: mikstura leczenia na Lyra (HP 78 -> 95).")
    assert (use.item, use.kind, use.target) == ("mikstura leczenia", "use", "Lyra")
    give = parse_line("Lyra przekazuje: pochodnia -> Theron.")
    assert (give.item, give.kind, give.target) == ("pochodnia", "give", "Theron")

    events = [
        {"id": 1, "turn": 1, "type": "status", "players": [
            {"name": "Lyra", "hp": 90, "max_hp": 100, "active": True, "inventory": ["łuk", "mikstura leczenia"]}]},
        {"id": 2, "turn": 2, "type": "mechanics", "lines": [
            "Lyra atakuje: Goblin 1 (łuk): k20=15+3=18 vs AC 12 - trafienie, 6 obrażeń (Goblin 1: HP 7 -> 1).",
            "Lyra atakuje: Goblin 1 (łuk): k20=2+3=5 vs AC 12 - pudło.",
            "Lyra używa: mikstura leczenia (HP 60 -> 80)."]},
    ]
    bow, potion = summarize(item_uses(events))
    assert (bow.attacks, bow.hits, potion.uses) == (2, 1, 1)
    assert session_items(events) == ["łuk", "mikstura leczenia"]

    icons = tmp_path / "items"
    icons.mkdir()
    Image.new("RGB", (16, 16), "red").save(icons / "luk.png")
    (icons / "index.json").write_text(_json.dumps({"łuk": {"file": "luk.png"}}), encoding="utf-8")
    monkeypatch.setattr(recorder_module, "ITEM_ICON_DIR", str(icons))
    rec = SessionRecorder(tmp_path / "sessions", name="test", meta={"players": [{"name": "Lyra"}]})
    for e in events:
        rec.record(e)
    html = rec.build_report().read_text(encoding="utf-8")
    assert "Przedmioty w użyciu" in html and "ataki: 2 (trafienia 1)" in html
    assert html.count("alt='łuk'") >= 3      # karta drużyny, moduł przedmiotów, dwie linie ataku
    assert "🎒" in html                       # mikstura bez ikony w bibliotece - zastępczy znak
