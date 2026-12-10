"""Scenariusze i profile stylu rozgrywki wczytywane z plików w data/."""
import re
from dataclasses import dataclass, field
from pathlib import Path

from .game_state import GameVibe

SCENARIO_DIR = "./data/scenarios"
VIBE_PROFILE_FILE = "./data/player_preferences/vibe_profiles.md"
DEFAULT_SCENARIO = "las_szeptow"
TEMPLATE_PREFIX = "scenario_template"

SECTION_NAMES = {
    "miejsce": "location",
    "obraz miejsca": "visual",
    "wstęp": "intro",
    "cel": "goal",
    "spotkania": "encounters",
    "postacie niezależne": "npcs",
    "zakończenia": "endings",
    "wskazówki dla mistrza gry": "gm_notes",
    "sceny": "scenes",
}
# Typy scen. Walka może wybuchnąć w każdej scenie, która ma wrogów; typ mówi, czym scena jest poza tym.
SCENE_KINDS = ("eksploracja", "spotkanie", "walka", "odpoczynek", "finał")
# Sposoby ominięcia walki (pole "Ominięcie") i rdzenie słów, po których rozpoznajemy taką próbę w czynności gracza.
AVOID_METHODS: dict[str, tuple[str, ...]] = {
    "skradanie": ("skrad", "zakrad", "przemyk", "przemkn", "przekrad", "omij", "omin", "obchodz", "obejd", "okrąż",
                  "chowam", "kryj", "ukryw", "cicho", "po cichu", "na palcach", "bokiem", "czołg", "pełzn", "przecisk",
                  "wycofuj się po"),
    "przekonanie": ("przekon", "negocj", "targ", "blef", "okłam", "zastrasz", "odstrasz", "przemaw", "zagaduj",
                    "uspok", "proszę", "przysięg", "błag", "modlę", "odmawiam modlitw", "odpraw", "pertrakt"),
    "przekupstwo": ("przekup", "zapłac", "płac", "rzucam mu", "rzucam im", "rzucam mięs", "rzucam jedzen",
                    "rzucam kawał", "rzucam monet", "rzucam złot", "oddaj", "daję", "dam ", "częstuj", "karmi",
                    "podsuwam", "kładę"),
    "odwrócenie uwagi": ("odwróc", "odciąg", "zwab", "hałas", "rzucam kamień", "rzucam kamyk", "podpal", "pozoruj",
                         "wabi"),
}
SCENE_FIELD = re.compile(r"^[-*]\s*(?P<label>[^:]+?)\s*:\s*(?P<value>.+?)\s*$")
DC_VALUE = re.compile(r"\bDC\s*(\d+)", re.IGNORECASE)
DEFAULT_AVOID_DC = 13
DEFAULT_GOAL_DC = 14
# "- po 1. starciu: Szeptucha Maru" albo "- na początku: Thalion" (kiedy NPC staje na drodze drużyny).
NPC_LINE = re.compile(
    r"^[-*]\s*(?:po\s+(?P<after>\d+)\.?\s*starci\w*|(?P<start>na\s+początku|na\s+start\w*))\s*:\s*(?P<name>.+?)\s*$",
    re.IGNORECASE,
)
ENCOUNTER_LINE = re.compile(r"^[-*]\s*(?P<key>[\wąćęłńóśźż]+)\s*(?:[x×]\s*(?P<count>\d+))?\s*$", re.IGNORECASE)


@dataclass
class VibeSettings:
    """Parametry mechaniczne stylu rozgrywki."""

    start_difficulty: float
    min_enemies: int
    max_enemies: int


VIBE_SETTINGS: dict[GameVibe, VibeSettings] = {
    GameVibe.CALM: VibeSettings(0.7, 1, 1),
    GameVibe.BALANCED: VibeSettings(1.0, 1, 2),
    GameVibe.HARD: VibeSettings(1.5, 2, 3),
    GameVibe.CHAOTIC: VibeSettings(1.0, 1, 3),
}


@dataclass
class Scene:
    """
    Jedna scena przygody: miejsce z własnym charakterem, tropami, ewentualnie wrogami i postacią niezależną.
    Walka nie jest obowiązkowa - wrogów da się czasem ominąć (`avoid`), a finał kończy przygodę dopiero
    wykonanie celu (`goal`), nie samo przetrwanie.
    """

    title: str
    kind: str = "eksploracja"
    description: str = ""          # co tu jest (dla MG; gracze poznają to z narracji)
    clues: list[str] = field(default_factory=list)
    enemies: list[tuple[str, int]] = field(default_factory=list)
    avoid: list[str] = field(default_factory=list)    # sposoby ominięcia walki (klucze AVOID_METHODS)
    avoid_dc: int = DEFAULT_AVOID_DC
    npc: str = ""
    goal: str = ""                 # finał: co trzeba zrobić ("zniszczyć kamień szeptów")
    goal_verbs: tuple[str, ...] = ()
    goal_object: tuple[str, ...] = ()
    goal_dc: int = DEFAULT_GOAL_DC

    @property
    def avoid_stems(self) -> tuple[str, ...]:
        return tuple(stem for method in self.avoid for stem in AVOID_METHODS.get(method, ()))


@dataclass
class Scenario:
    slug: str
    name: str
    location: str = ""
    intro: str = ""
    goal: str = ""
    encounters: list[tuple[str, int]] = field(default_factory=list)  # (klucz wroga, liczba)
    # (po ilu rozstrzygniętych starciach się pojawia, imię z data/npcs) - spotkania poza walką
    npcs: list[tuple[int, str]] = field(default_factory=list)
    endings: str = ""
    gm_notes: str = ""   # wiedza tylko dla Mistrza Gry (trafia do hidden_info)
    # Sceneria po angielsku dla ilustracji (miejsce i pora dnia) - obrazy zostają w miejscu przygody.
    visual: str = ""
    # Sceny przygody (sekcja "Sceny"). Starsze scenariusze mają tylko "Spotkania" - wtedy sceny buduje
    # `scenes_or_legacy()`: jedna scena na starcie, NPC w scenie przed kolejnym starciem.
    scenes: list[Scene] = field(default_factory=list)

    @property
    def goal_scene(self) -> "Scene | None":
        return next((s for s in self.scenes if s.goal), None)

    def scenes_or_legacy(self) -> list[Scene]:
        if self.scenes:
            return [Scene(**{**s.__dict__, "clues": list(s.clues), "enemies": list(s.enemies),
                             "avoid": list(s.avoid)}) for s in self.scenes]
        scenes = [Scene(title=f"Starcie {i + 1}", kind="walka", enemies=[enc]) for i, enc in enumerate(self.encounters)]
        for after, name in self.npcs:
            if scenes:
                index = min(after, len(scenes) - 1)
                if not scenes[index].npc:
                    scenes[index].npc = name
                    scenes[index].kind = "spotkanie" if not scenes[index].enemies else scenes[index].kind
        return scenes


DEFAULT_SCENARIO_FALLBACK = Scenario(
    slug=DEFAULT_SCENARIO,
    name="Las Szeptów",
    location="Las Szeptów",
    intro="Początek przygody w Lesie Szeptów",
    goal="Przetrwać w lesie i odkryć źródło szeptów.",
    encounters=[("goblin", 2), ("wilk", 1)],
    visual="dark misty forest at night, black tree trunks, silver leaves, pale blue wisps of light",
)


def list_scenarios(directory: str = SCENARIO_DIR) -> list[str]:
    """Slugi dostępnych scenariuszy (bez szablonu)."""
    path = Path(directory)
    if not path.is_dir():
        return []
    return sorted(f.stem for f in path.glob("*.md") if not f.stem.startswith(TEMPLATE_PREFIX))


def parse_scenario(slug: str, text: str) -> Scenario:
    scenario = Scenario(slug=slug, name=slug.replace("_", " ").title())
    title = re.search(r"^#\s+(.+)$", text, re.MULTILINE)
    if title:
        scenario.name = title.group(1).strip()

    current: str | None = None
    buffers: dict[str, list[str]] = {}
    for line in text.splitlines():
        heading = re.match(r"^##\s+([^#].*?)\s*$", line)
        if heading:
            current = SECTION_NAMES.get(heading.group(1).strip().lower())
            if current:
                buffers[current] = []
        elif current:
            buffers[current].append(line)

    for key, lines in buffers.items():
        body = "\n".join(lines).strip()
        if key == "encounters":
            for line in lines:
                match = ENCOUNTER_LINE.match(line.strip())
                if match:
                    scenario.encounters.append((match["key"].lower(), int(match["count"] or 1)))
        elif key == "npcs":
            for line in lines:
                match = NPC_LINE.match(line.strip())
                if match:
                    scenario.npcs.append((int(match["after"] or 0), match["name"]))
            scenario.npcs.sort(key=lambda item: item[0])
        elif key == "scenes":
            scenario.scenes = parse_scenes(lines)
        else:
            setattr(scenario, key, body)
    if scenario.scenes:
        # Spotkania i NPC wynikają ze scen (metryki, ilustracje i notatki MG korzystają z tych list).
        scenario.encounters = [enc for scene in scenario.scenes for enc in scene.enemies]
        scenario.npcs, met = [], 0
        for scene in scenario.scenes:
            if scene.npc:
                scenario.npcs.append((met, scene.npc))
            met += len(scene.enemies)
    return scenario


def _stems(text: str) -> tuple[str, ...]:
    return tuple(w.strip().lower() for w in re.split(r"[,;]", text) if w.strip())


def parse_scenes(lines: list[str]) -> list[Scene]:
    """
    Sceny z sekcji "## Sceny": każda pod nagłówkiem "### Tytuł", pola w liniach "- Pole: wartość"
    (Typ, Opis, Trop - wiele razy, Wrogowie, Ominięcie, NPC, Cel sceny).
    """
    scenes: list[Scene] = []
    for line in lines:
        heading = re.match(r"^###\s+(.+?)\s*$", line)
        if heading:
            scenes.append(Scene(title=heading.group(1).strip()))
            continue
        match = SCENE_FIELD.match(line.strip())
        if not match or not scenes:
            continue
        scene, label, value = scenes[-1], match["label"].strip().lower(), match["value"].strip()
        if label == "typ":
            scene.kind = value.lower() if value.lower() in SCENE_KINDS else scene.kind
        elif label == "opis":
            scene.description = value
        elif label == "trop":
            scene.clues.append(value)
        elif label == "wrogowie":
            for part in value.split(","):
                enc = ENCOUNTER_LINE.match(f"- {part.strip()}")
                if enc:
                    scene.enemies.append((enc["key"].lower(), int(enc["count"] or 1)))
        elif label in ("ominięcie", "ominiecie"):
            dc = DC_VALUE.search(value)
            scene.avoid_dc = int(dc.group(1)) if dc else scene.avoid_dc
            scene.avoid = [m for m in (w.strip().lower() for w in re.split(r"[,;]", DC_VALUE.sub("", value).strip(" ()")))
                           if m in AVOID_METHODS]
        elif label == "npc":
            scene.npc = value
        elif label == "cel sceny":
            # "zniszczyć kamień szeptów | czasowniki: rozbij, zniszcz | obiekt: kamie | DC 14"
            parts = [p.strip() for p in value.split("|")]
            scene.goal = parts[0]
            for part in parts[1:]:
                if part.lower().startswith("czasowniki:"):
                    scene.goal_verbs = _stems(part.split(":", 1)[1])
                elif part.lower().startswith("obiekt:"):
                    scene.goal_object = _stems(part.split(":", 1)[1])
                elif DC_VALUE.search(part):
                    scene.goal_dc = int(DC_VALUE.search(part).group(1))
    return scenes


def matches_goal(scene: Scene, text: str) -> bool:
    """Czy czynność gracza jest próbą wykonania celu sceny (czasownik i obiekt, np. "rozbijam kamień")."""
    if not scene.goal or not text:
        return False
    words = re.findall(r"\w+", text.lower())
    verb = any(w.startswith(v) for w in words for v in scene.goal_verbs) if scene.goal_verbs else True
    obj = any(w.startswith(o) for w in words for o in scene.goal_object) if scene.goal_object else True
    return verb and obj


def matches_avoid(scene: Scene, text: str) -> bool:
    """Czy czynność gracza jest próbą ominięcia walki w tej scenie (skradanie, przekonanie, przekupstwo...)."""
    low = f" {text.lower()} "
    return any((f" {s}" in low) if " " in s else re.search(rf"\b{re.escape(s)}", low) for s in scene.avoid_stems)


def load_scenario(name: str | None = None, directory: str = SCENARIO_DIR) -> Scenario:
    """Wczytuje scenariusz po slugu (nazwie pliku bez .md). Bez nazwy używa domyślnego."""
    slug = (name or DEFAULT_SCENARIO).strip().lower()
    path = Path(directory) / f"{slug}.md"
    if not path.is_file():
        if slug == DEFAULT_SCENARIO:
            return DEFAULT_SCENARIO_FALLBACK
        available = ", ".join(list_scenarios(directory)) or "brak"
        raise ValueError(f"Nieznany scenariusz '{name}'. Dostępne: {available}")
    return parse_scenario(slug, path.read_text(encoding="utf-8"))


def _stem(key: str) -> str:
    """Rdzeń nazwy wroga odporny na odmianę ("widmo" -> "widm": Widma, Widmem; "goblin" -> "gobli": goblini)."""
    key = key.lower()
    if len(key) <= 4:
        return key
    return key[:4] if len(key) == 5 else key[:5]


def visible_gm_notes(notes: str, unmet: list[str]) -> str:
    """
    Wskazówki dla GM bez zdań o wrogach, których drużyna jeszcze nie spotkała (`unmet` - klucze starć).
    Mały model zdradzał graczom cały plan scenariusza naraz, więc GM poznaje go po kawałku, razem z drużyną.
    Notatki piszemy jednym faktem na zdanie, żeby dało się je tak filtrować.
    """
    stems = [_stem(key) for key in unmet if key]
    if not stems:
        return notes
    hidden = re.compile(rf"\b(?:{'|'.join(map(re.escape, stems))})", re.IGNORECASE)
    sentences = re.split(r"(?<=[.!?])\s+", notes.strip())
    return " ".join(s for s in sentences if s and not hidden.search(s))


def load_vibe_profile(vibe: GameVibe | str, path: str = VIBE_PROFILE_FILE) -> str:
    """Opis stylu rozgrywki (lista cech) z data/player_preferences; pusty, gdy brak pliku lub sekcji."""
    file = Path(path)
    if not file.is_file():
        return ""
    vibe_value = vibe.value if isinstance(vibe, GameVibe) else str(vibe)
    lines: list[str] = []
    capture = False
    for line in file.read_text(encoding="utf-8").splitlines():
        heading = re.match(r"^###\s+(.+?)\s*(?:\(.*\))?\s*$", line)
        if heading:
            capture = heading.group(1).strip().lower() == vibe_value.lower()
            continue
        if capture and line.strip().startswith("-"):
            lines.append(line.strip().lstrip("- ").strip())
    return "; ".join(lines)
