"""
Otwiera raport sesji w domyślnej przeglądarce systemu.

    python -m src.session            # raport ostatniej sesji
    python -m src.session --all      # spis wszystkich sesji
"""
import argparse
import webbrowser
from pathlib import Path

from .recorder import DEFAULT_ROOT


def main() -> None:
    parser = argparse.ArgumentParser(description="Otwórz raport sesji RPGGame w przeglądarce")
    parser.add_argument("--all", action="store_true", help="Otwórz spis wszystkich sesji zamiast ostatniej")
    parser.add_argument("--root", default=DEFAULT_ROOT, help="Folder z sesjami")
    args = parser.parse_args()

    root = Path(args.root)
    reports = sorted(root.glob("*/session.html"), key=lambda p: p.parent.name)
    target = root / "index.html" if args.all else (reports[-1] if reports else None)
    if target is None or not target.exists():
        raise SystemExit(f"Brak zapisanych sesji w {root.resolve()}. Najpierw uruchom grę: python main.py")
    uri = target.resolve().as_uri()
    print(uri)
    webbrowser.open(uri)


if __name__ == "__main__":
    main()
