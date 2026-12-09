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
}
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
        heading = re.match(r"^##\s+(.+?)\s*$", line)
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
        else:
            setattr(scenario, key, body)
    return scenario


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
