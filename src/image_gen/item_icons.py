"""
Ikonki przedmiotów z ekwipunku (małe obrazki do raportu sesji).

Ikona każdego przedmiotu powstaje raz i trafia do wspólnej biblioteki (domyślnie assets/items/): obrazek PNG
128 px i wpis w index.json (nazwa, opis dla modelu, seed). Raport sesji tylko je odczytuje. Nazwy przedmiotów
są polskie, a model dyfuzyjny rozumie angielski - opis wizualny pochodzi ze słownika: najpierw pełna nazwa,
potem rdzenie słów ("mikstura siły" -> fiolka), na końcu ogólny mieszek podróżny.
"""
import json
import logging
import re
import unicodedata
from pathlib import Path

logger = logging.getLogger(__name__)

DEFAULT_ICON_DIR = "assets/items"
ICON_SIZE = 128
ICON_CANDIDATES = 4

# Pełne nazwy przedmiotów z gry (party.PLAYER_PRESETS) -> wygląd po angielsku.
ITEM_VISUALS: dict[str, str] = {
    # Miecz i sztylet w 40 px wyglądały tak samo (pionowe ostrze) - różnią się kształtem, kierunkiem i kolorem.
    "sztylet": "a short curved dagger with a dark wooden handle and a small brass guard, tilted diagonally",
    "miecz długi": "a straight steel longsword lying flat on a dark wooden table, top-down view, golden cross-guard",
    "łuk": "a simple wooden longbow standing upright, string and one arrow, object only",
    "maczuga": "a spiked iron morning star mace on a wooden handle, object only",
    "pochodnia": "a burning wooden torch",
    "prowiant": "travel rations, a loaf of bread and cheese wrapped in cloth",
    "mikstura leczenia": "a round glass flask with glowing red healing potion, cork stopper",
    "bandaż": "a rolled linen bandage",
    "pięści": "a pair of leather knuckle wraps",   # atak bez broni
}
# Rdzenie słów (nowe przedmioty od Mistrza Gry: "stary klucz", "mikstura siły") -> wygląd.
ITEM_STEMS: list[tuple[str, str]] = [
    ("mikstur", "a small glass vial with a glowing potion"), ("eliksir", "a small glass vial with a glowing elixir"),
    ("klucz", "an old iron key"), ("amulet", "a silver amulet on a chain"), ("medalion", "a silver medallion"),
    ("pierście", "a golden ring with a gem"), ("map", "a rolled parchment map"), ("zwój", "a sealed parchment scroll"),
    ("księg", "an old leather-bound book"), ("list", "a folded letter with a wax seal"),
    ("lin", "a coil of rope"), ("kamie", "a glowing runestone"), ("kryształ", "a glowing crystal"),
    ("monet", "a pile of gold coins"), ("złot", "a pile of gold coins"), ("sakiew", "a leather coin purse"),
    ("tarcz", "a round wooden shield"), ("topór", "a battle axe"), ("toporek", "a hand axe"),
    ("włóczni", "a spear"), ("sztylet", "a steel dagger"), ("miecz", "a steel sword"), ("nóż", "a hunting knife"), ("noż", "a hunting knife"),
    ("łuk", "a wooden bow"), ("strzał", "a bundle of arrows"), ("kusz", "a crossbow"), ("maczug", "a mace"),
    ("młot", "a war hammer"), ("kostur", "a wooden staff"), ("laska", "a wooden staff"), ("różdżk", "a magic wand"),
    ("latarni", "an oil lantern"), ("lamp", "an oil lantern"), ("pochodni", "a burning torch"),
    ("świec", "a lit candle"), ("róg", "a hunting horn"), ("hełm", "an iron helmet"), ("zbroj", "a chainmail armor"),
    ("płaszcz", "a folded travel cloak"), ("buty", "a pair of leather boots"), ("rękawic", "leather gloves"),
    ("bandaż", "a rolled linen bandage"), ("zioł", "a bundle of healing herbs"), ("prowiant", "travel rations"),
    ("chleb", "a loaf of bread"), ("bukłak", "a leather waterskin"), ("manierk", "a leather waterskin"),
    ("kość", "an old bone"), ("czaszk", "a small skull"), ("totem", "a carved wooden totem"),
    ("figurk", "a small carved figurine"), ("pióro", "a feather quill"), ("wytrych", "a set of lockpicks"),
]
FALLBACK_VISUAL = "a small leather adventurer's pouch"

ICON_STYLE = ("fantasy rpg inventory icon of {visual}, single object centered, isolated on a dark background, "
              "painterly game asset, soft rim light, highly detailed")
ICON_NEGATIVE = ("text, letters, watermark, signature, frame, border, hand, person, face, multiple objects, "
                 "cropped, blurry, low quality")


def item_visual(name: str) -> str:
    """Angielski opis wyglądu przedmiotu (słownik pełnych nazw, potem rdzenie słów, potem mieszek)."""
    key = name.strip().lower()
    if key in ITEM_VISUALS:
        return ITEM_VISUALS[key]
    for stem, visual in ITEM_STEMS:
        if re.search(rf"\b{re.escape(stem)}", key):
            return visual
    return FALLBACK_VISUAL


def item_slug(name: str) -> str:
    """Nazwa pliku ikony: "Mikstura leczenia" -> "mikstura_leczenia"."""
    ascii_name = unicodedata.normalize("NFKD", name.strip().lower().replace("ł", "l"))
    ascii_name = ascii_name.encode("ascii", "ignore").decode("ascii")
    return re.sub(r"[^a-z0-9]+", "_", ascii_name).strip("_") or "item"


class ItemIconLibrary:
    """Biblioteka ikon na dysku: odczyt dla raportu i dorabianie brakujących (DreamShaper + wybór przez CLIP)."""

    def __init__(self, directory: str | Path = DEFAULT_ICON_DIR):
        self.dir = Path(directory)
        self.index_path = self.dir / "index.json"

    def index(self) -> dict:
        if not self.index_path.exists():
            return {}
        try:
            return json.loads(self.index_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}

    def path(self, name: str) -> Path | None:
        entry = self.index().get(name.strip().lower())
        path = self.dir / entry["file"] if entry else None
        return path if path and path.exists() else None

    def missing(self, names) -> list[str]:
        known = self.index()
        seen = dict.fromkeys(n.strip().lower() for n in names if n and n.strip())
        return [n for n in seen if n not in known or not (self.dir / known[n]["file"]).exists()]

    def generate(self, names, model_id: str, seed: int = 7, picker=None) -> list[Path]:
        """
        Dorabia ikony brakujących przedmiotów. Każda ikona: ICON_CANDIDATES wariantów 512 px, CLIP wybiera
        najbardziej podobny do opisu, zapis w ICON_SIZE px. Zwraca ścieżki nowych ikon.
        """
        todo = self.missing(names)
        if not todo:
            return []
        pipe = _load_text2image(model_id)
        if picker is None:
            from .evaluation import ImageEvaluator

            picker = ImageEvaluator()
        import torch

        self.dir.mkdir(parents=True, exist_ok=True)
        index, made = self.index(), []
        try:
            for name in todo:
                visual = item_visual(name)
                prompt = ICON_STYLE.format(visual=visual)
                seeds = [seed + k for k in range(ICON_CANDIDATES)]
                images = [pipe(prompt=prompt, negative_prompt=ICON_NEGATIVE, width=512, height=512,
                               num_inference_steps=25, guidance_scale=7.0,
                               generator=torch.Generator(device="cpu").manual_seed(s)).images[0] for s in seeds]
                # Kara za postać w kadrze: "łuk" dawał łuczniczkę, a CLIP i tak oceniał ją wysoko.
                scores = [s - 0.5 * person for s, person in zip(
                    picker.clip_score(images, [f"an icon of {visual}"] * len(images)),
                    picker.clip_score(images, ["a photo of a person"] * len(images)))]
                best = max(range(len(images)), key=lambda i: scores[i])
                file = f"{item_slug(name)}.png"
                images[best].resize((ICON_SIZE, ICON_SIZE), _lanczos()).save(self.dir / file)
                index[name] = {"file": file, "visual": visual, "prompt": prompt, "seed": seeds[best],
                               "model_id": model_id, "clip": round(scores[best], 2)}
                self.index_path.write_text(json.dumps(index, ensure_ascii=False, indent=1), encoding="utf-8")
                made.append(self.dir / file)
                logger.info("Ikona przedmiotu: %s -> %s", name, file)
        finally:
            del pipe
            _free_gpu()
        return made


def _lanczos():
    from PIL import Image

    return Image.LANCZOS


def _load_text2image(model_id: str):
    import torch
    from diffusers import DPMSolverMultistepScheduler, StableDiffusionPipeline

    cuda = torch.cuda.is_available()
    options = dict(dtype=torch.float16 if cuda else torch.float32, safety_checker=None,
                   feature_extractor=None, requires_safety_checker=False)
    try:
        pipe = StableDiffusionPipeline.from_pretrained(model_id, variant="fp16" if cuda else None, **options)
    except (OSError, ValueError):
        pipe = StableDiffusionPipeline.from_pretrained(model_id, **options)
    pipe.scheduler = DPMSolverMultistepScheduler.from_config(
        pipe.scheduler.config, algorithm_type="dpmsolver++", use_karras_sigmas=True)
    if cuda:
        pipe.enable_model_cpu_offload()
    pipe.set_progress_bar_config(disable=True)
    return pipe


def _free_gpu() -> None:
    import gc

    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass
