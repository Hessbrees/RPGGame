"""
Raporty zapisanych sesji.

    python -m src.session              # otwórz raport ostatniej sesji w przeglądarce
    python -m src.session --all        # otwórz spis wszystkich sesji
    python -m src.session --pdf        # odbuduj raport ostatniej sesji i zapisz session.pdf
    python -m src.session --pdf --all  # to samo dla wszystkich sesji
"""
import argparse
import webbrowser
from pathlib import Path

from .pdf import find_browser, html_to_pdf
from .recorder import DEFAULT_ROOT, SessionRecorder


def _export_pdfs(folders: list[Path]) -> None:
    browser = find_browser()
    if browser is None:
        raise SystemExit("Nie znaleziono Edge ani Chrome (ustaw PDF_BROWSER na ścieżkę do przeglądarki).")
    for folder in folders:
        # Raport powstaje od nowa z events.jsonl, więc stare sesje dostają aktualny wygląd i styl do druku.
        report = SessionRecorder.load(folder).build_report()
        try:
            print(html_to_pdf(report, browser=browser).as_uri())
        except RuntimeError as exc:
            print(f"{folder.name}: {exc}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Raporty sesji RPGGame: otwieranie w przeglądarce i PDF")
    parser.add_argument("--all", action="store_true", help="Spis wszystkich sesji (z --pdf: PDF każdej sesji)")
    parser.add_argument("--pdf", action="store_true", help="Zapisz session.pdf zamiast otwierać raport")
    parser.add_argument("--root", default=DEFAULT_ROOT, help="Folder z sesjami")
    args = parser.parse_args()

    root = Path(args.root)
    folders = sorted((p.parent for p in root.glob("*/session.json")), key=lambda p: p.name)
    if not folders:
        raise SystemExit(f"Brak zapisanych sesji w {root.resolve()}. Najpierw uruchom grę: python main.py")

    if args.pdf:
        _export_pdfs(folders if args.all else folders[-1:])
        return

    target = root / "index.html" if args.all else folders[-1] / "session.html"
    if not target.exists():
        raise SystemExit(f"Brak pliku {target.resolve()}.")
    uri = target.resolve().as_uri()
    print(uri)
    webbrowser.open(uri)


if __name__ == "__main__":
    main()
