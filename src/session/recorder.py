import base64
import io
import json
import mimetypes
import os
import re
import unicodedata
from datetime import datetime
from pathlib import Path

from .items import session_items
from .report import render_index, render_session

DEFAULT_ROOT = "./outputs/sessions"
# Biblioteka ikon przedmiotów (image_gen.item_icons) - wspólna dla wszystkich sesji.
ITEM_ICON_DIR = os.getenv("IMAGE_ITEM_ICON_DIR", "assets/items")
JPEG_QUALITY = 82


def _slug(text: str) -> str:
    ascii_text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode("ascii")
    return re.sub(r"[^a-z0-9]+", "_", ascii_text.lower()).strip("_") or "sesja"


def _data_uri(path: Path) -> str:
    """Obraz jako data URI. PNG z SD zamieniamy na JPEG (~8x mniejszy), żeby raport pozostał lekki."""
    try:
        from PIL import Image
        buf = io.BytesIO()
        with Image.open(path) as im:
            im.convert("RGB").save(buf, "JPEG", quality=JPEG_QUALITY)
        mime, data = "image/jpeg", buf.getvalue()
    except Exception:  # brak Pillow albo nietypowy plik - osadzamy oryginał
        mime, data = mimetypes.guess_type(path.name)[0] or "image/png", path.read_bytes()
    return f"data:{mime};base64," + base64.b64encode(data).decode("ascii")


class SessionRecorder:
    """
    Zapisuje przebieg sesji w folderze outputs/sessions/<data>_<scenariusz>/:
    - events.jsonl  – zdarzenia (jedno na linię), dane do analizy,
    - session.json  – metadane sesji (scenariusz, modele, wynik),
    - session.html  – czytelny raport z ilustracjami (images/),
    a w outputs/sessions/index.html – spis wszystkich sesji.
    """

    def __init__(self, root: str | Path = DEFAULT_ROOT, name: str = "", meta: dict | None = None):
        self.root = Path(root)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        base = f"{stamp}_{_slug(name)}" if name else stamp
        self.dir = self.root / base
        suffix = 1
        while self.dir.exists():
            suffix += 1
            self.dir = self.root / f"{base}_{suffix}"
        self.dir.mkdir(parents=True)
        self.events_path = self.dir / "events.jsonl"
        self.meta_path = self.dir / "session.json"
        self.report_path = self.dir / "session.html"
        self.index_path = self.root / "index.html"
        self.events: list[dict] = []
        self.meta: dict = {"started": datetime.now().isoformat(timespec="seconds"), "status": "running"}
        self.meta.update(meta or {})

    @classmethod
    def load(cls, folder: str | Path) -> "SessionRecorder":
        """Wczytuje zapisaną sesję (np. żeby odbudować raport nowszą wersją kodu)."""
        rec = cls.__new__(cls)
        rec.dir = Path(folder)
        rec.root = rec.dir.parent
        rec.events_path = rec.dir / "events.jsonl"
        rec.meta_path = rec.dir / "session.json"
        rec.report_path = rec.dir / "session.html"
        rec.index_path = rec.root / "index.html"
        rec.meta = json.loads(rec.meta_path.read_text(encoding="utf-8"))
        rec.events = []
        if rec.events_path.exists():  # sesja przerwana przed pierwszym zdarzeniem nie ma tego pliku
            with open(rec.events_path, encoding="utf-8") as f:
                rec.events = [json.loads(line) for line in f if line.strip()]
        return rec

    @property
    def images_dir(self) -> Path:
        return self.dir / "images"

    def record(self, event: dict) -> None:
        self.events.append(event)
        with open(self.events_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(event, ensure_ascii=False) + "\n")

    def update_meta(self, **fields) -> None:
        self.meta.update({k: v for k, v in fields.items() if v is not None})

    def _images(self) -> list[dict]:
        index = self.images_dir / "index.jsonl"
        if not index.exists():
            return []
        with open(index, encoding="utf-8") as f:
            records = [json.loads(line) for line in f if line.strip()]
        images = []
        for r in records:
            path = self.images_dir / r.get("image_file", "")
            if path.is_file():
                # Obrazy osadzone w HTML: raport to jeden samodzielny plik (działa też w podglądzie pliku).
                r["data_uri"] = _data_uri(path)
                images.append(r)
        return images

    def _item_icons(self) -> dict[str, str]:
        """Ikonki przedmiotów tej sesji, które są już w bibliotece (nazwa małymi literami -> data URI)."""
        from src.image_gen.item_icons import ItemIconLibrary

        library = ItemIconLibrary(ITEM_ICON_DIR)
        icons = {}
        for name in session_items(self.events):
            if path := library.path(name):
                icons[name] = _data_uri(path)
        return icons

    def build_report(self) -> Path:
        """Zapisuje metadane, raport sesji i odświeża spis sesji. Zwraca ścieżkę raportu."""
        images = self._images()
        self.meta["images"] = len(images)
        self.meta["turns"] = max((e.get("turn", 0) for e in self.events), default=0)
        self.meta_path.write_text(json.dumps(self.meta, ensure_ascii=False, indent=2), encoding="utf-8")
        self.report_path.write_text(render_session(self.meta, self.events, images, self._item_icons()), encoding="utf-8")
        self.build_index()
        return self.report_path

    def finish(self, status: str) -> Path:
        self.update_meta(status=status, finished=datetime.now().isoformat(timespec="seconds"))
        return self.build_report()

    def build_index(self) -> Path:
        sessions = []
        for meta_path in self.root.glob("*/session.json"):
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            meta["folder"] = meta_path.parent.name
            sessions.append(meta)
        sessions.sort(key=lambda m: m.get("started", ""), reverse=True)
        self.index_path.write_text(render_index(sessions), encoding="utf-8")
        return self.index_path
