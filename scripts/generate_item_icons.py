"""
Ikonki przedmiotów do raportów sesji: dorabia brakujące ikony w bibliotece (assets/items) i przebudowuje raporty
podanych sesji, żeby je pokazały. Bez argumentów - ikony wszystkich przedmiotów ze słownika (ekwipunek startowy).

Użycie (w środowisku z PyTorch):
    .venv\\Scripts\\python -m scripts.generate_item_icons
    .venv\\Scripts\\python -m scripts.generate_item_icons outputs/sessions/20261207_104806_las_szeptow
"""
import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.image_gen import ImageGenConfig  # noqa: E402
from src.image_gen.item_icons import ITEM_VISUALS, ItemIconLibrary  # noqa: E402
from src.session.items import session_items  # noqa: E402
from src.session.pdf import html_to_pdf  # noqa: E402
from src.session.recorder import SessionRecorder  # noqa: E402


def main() -> None:
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8", errors="replace")
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description="Generuje ikonki przedmiotów i odświeża raporty sesji")
    parser.add_argument("sessions", nargs="*", help="Foldery sesji (outputs/sessions/...)")
    parser.add_argument("--no-pdf", action="store_true")
    args = parser.parse_args()

    config = ImageGenConfig()
    library = ItemIconLibrary(config.item_icon_dir)
    recorders = [SessionRecorder.load(s) for s in args.sessions]
    names = list(ITEM_VISUALS) + [n for r in recorders for n in session_items(r.events)]
    todo = library.missing(names)
    print(f"Brakujące ikony: {len(todo)} ({', '.join(todo) or '-'})")
    for path in library.generate(todo, config.icon_model_id):
        print(f"  {path}")
    for recorder in recorders:
        report = recorder.build_report()
        print(f"Raport: {report.resolve().as_uri()}")
        if not args.no_pdf:
            print(f"PDF:    {html_to_pdf(report).as_uri()}")


if __name__ == "__main__":
    main()
