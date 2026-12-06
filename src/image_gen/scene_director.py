import json
import re
from dataclasses import dataclass, field, asdict

from .character_sheets import ENEMY_WORDS

DIRECTOR_PROMPT = """You are a visual scene director for a fantasy RPG illustrator.
Read the game events (they are in Polish) and describe the MOMENT TO ILLUSTRATE as an image brief.
Earlier events are only context. Answer with a single JSON object and nothing else. All values must be in ENGLISH.

Required keys:
- "location": short visual description of the place (max 12 words)
- "characters_present": list of player characters who are physically visible and acting in THIS moment
- "action": what is happening visually, one sentence (max 20 words); name enemies exactly as listed below
- "mood": 2-3 mood words in one string
- "time_of_day": e.g. "night", "dusk", "dawn", "day"
- "lighting": e.g. "torchlight", "moonlight", "foggy daylight"
- "importance": integer 1-5, how visually significant and story-relevant this moment is
  (1 = idle talk, 3 = exploration, 5 = combat, discovery, death or climax)

{setting_block}Player characters (use only these weapons and items): {characters}
{enemies_block}{context_block}
Earlier events (context only):
{earlier}

MOMENT TO ILLUSTRATE:
{moment}

JSON:"""

JSON_BLOCK = re.compile(r"\{.*\}", re.DOTALL)
ENGLISH_NOTE = ("\nIMPORTANT: your previous answer was in Polish. Translate everything: every JSON value "
                "must be written in English.\nJSON:")
POLISH_TEXT = re.compile(r"[ąćęłńśźżĄĆĘŁŃŚŹŻ]|\b(?:i|się|oraz|jest|który|przez|na|w|z)\b", re.IGNORECASE)


def is_polish(text: str) -> bool:
    """Czy pole opisu sceny jest po polsku (polskie litery albo częste polskie słowa)."""
    return bool(text) and len(POLISH_TEXT.findall(text)) >= 2


@dataclass
class SceneSpec:
    """Ustrukturyzowany opis sceny przekazywany do PromptBuilder."""

    location: str = "dark forest"
    characters_present: list[str] = field(default_factory=list)
    action: str = ""
    mood: str = "tense"
    time_of_day: str = "night"
    lighting: str = "dim light"
    importance: int = 3
    source_text: str = ""
    # Wygląd wrogów obecnych w scenie - z kodu (stan gry), nie z LLM, więc zawsze zgodny z grą.
    enemies: list[str] = field(default_factory=list)
    # Żywi wrogowie jako pary (klucz szablonu, liczba) - do nagłówka kompozycji i sprawdzania liczby postaci.
    enemy_groups: list = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


def _text_value(value) -> str:
    """Wartość pola jako tekst (model zwraca czasem listę: ["tense", "agitated"])."""
    if isinstance(value, (list, tuple)):
        return ", ".join(str(v).strip() for v in value if str(v).strip())
    return str(value).strip() if value else ""


def fix_enemy_names(action: str, enemy_kinds: list[str]) -> str:
    """Zamienia polskie i błędne nazwy wrogów w opisie akcji na właściwe angielskie (np. werewolf -> wolf)."""
    for kind in enemy_kinds:
        english, wrong = ENEMY_WORDS.get(kind, ("", []))
        for word in wrong:
            if english and word != english:
                action = re.sub(rf"\b{re.escape(word)}\b", english, action, flags=re.IGNORECASE)
    return action


# Bez "knife/blade": gobliny walczą nożami, a "theron dodges the goblin's knife" nie dotyczy broni Therona.
WEAPON_WORDS = r"(?:long)?swords?|daggers?|stilettos?|shurikens?|axes?|sabres?|sztylet\w*|miecz\w*"
# Dłuższy opis akcji wypychał z promptu (limit 75 tokenów CLIP) miejsce i światło.
MAX_ACTION_WORDS = 22


def fix_character_weapons(action: str, weapons: dict[str, str]) -> str:
    """
    Broń postaci w opisie akcji zgodna z ekwipunkiem (reżyser dawał Arinowi miecz i shurikeny).
    Broń jest przypisywana do ostatniej wymienionej wcześniej postaci, także po przecinku
    ("Arin dodges, his sword missing"), ale nie przez imię innej postaci.
    """
    for name, weapon in weapons.items():
        if not weapon:
            continue
        others = "|".join(re.escape(n) for n in weapons if n != name) or "(?!)"
        pattern = re.compile(rf"(\b{re.escape(name)}\b(?:(?!\b(?:{others})\b)[^.;])*?)\b(?:{WEAPON_WORDS})\b",
                             re.IGNORECASE)
        action = pattern.sub(lambda m: m.group(1) + weapon, action)
    return action


GENDER_EN = {"mężczyzna": "male", "kobieta": "female"}


def fix_pronouns(action: str, genders: dict[str, str]) -> str:
    """W drużynie samych mężczyzn reżyser pisał o Arinie "her sword" - SD rysował wtedy kobietę."""
    known = {GENDER_EN.get(g, g) for g in genders.values() if g}
    if known != {"male"}:
        return action
    action = re.sub(r"\bherself\b", "himself", action, flags=re.IGNORECASE)
    action = re.sub(r"\bshe\b", "he", action, flags=re.IGNORECASE)
    # "her" przed rzeczownikiem to "his", w pozostałych miejscach "him".
    action = re.sub(r"\bher\b(?=\s+[a-z])(?!\s+(?:and|as|while|with|to|in|on|at|from|before|after)\b)",
                    "his", action, flags=re.IGNORECASE)
    return re.sub(r"\bher\b", "him", action, flags=re.IGNORECASE)


# Momenty, których SD 1.5 nie umie narysować (podanie mikstury, rozmowa) - dawały przypadkowe obrazy.
NON_VISUAL_ACTION = re.compile(
    r"\b(?:hands?|handing|passes|passing|gives?|giving|offers?|offering|speaks?|speaking|says|saying|"
    r"talks?|talking|whispers?|asks?|asking|nods?|thinks?|ponders?)\b",
    re.IGNORECASE,
)
NON_VISUAL_IMPORTANCE = 2

# Miejsca spoza scenerii scenariusza (reżyser wymyślał w lesie zaułki, korytarze i tunele).
FOREIGN_PLACES = re.compile(
    r"\b(?:alley|street|city|town|corridor|tunnel|labyrinth|dungeon|castle|hall|chamber|room|tavern|"
    r"ruins?|temple|cave|cavern|village)\b",
    re.IGNORECASE,
)
PLACE_WORDS = re.compile(
    r"\b(?:forest|woods?|glade|clearing|trees?|grove|thicket|ruins?|columns?|arch(?:es)?|statues?|temple|"
    r"cave|cavern|village|castle|swamp|marsh|hills?|mountains?|road|river|lake)\b",
    re.IGNORECASE,
)
TIME_WORDS = re.compile(r"\b(?:night|dusk|dawn|day|evening|morning|midnight|twilight)\b", re.IGNORECASE)
LIGHT_SOURCE = re.compile(r"\b(?:torch\w*|fire\w*|flame\w*|lantern\w*|campfire)\b", re.IGNORECASE)


def anchor_location(location: str, setting: str) -> str:
    """
    Miejsce akcji zgodne ze scenerią scenariusza. Zostaje opis reżysera, jeśli dotyczy tej samej scenerii
    (np. "misty forest glade" w lesie), w przeciwnym razie (zaułek, korytarz, ruiny w lesie) - sceneria.
    """
    if not setting:
        return location
    own = {w.lower() for w in PLACE_WORDS.findall(setting)}
    words = {w.lower() for w in PLACE_WORDS.findall(location or "")}
    foreign = {w.lower() for w in FOREIGN_PLACES.findall(location or "")} - own
    if words & own and not foreign:
        return location
    return setting


def shorten_action(action: str, limit: int = MAX_ACTION_WORDS) -> str:
    words = action.split()
    if len(words) <= limit:
        return action
    return " ".join(words[:limit]).rstrip(" ,;:-")


class SceneDirector:
    """
    Zamienia polskie zdarzenia z gry na ustrukturyzowany opis sceny (JSON) przy pomocy LLM.
    Wynik zawiera też ocenę ważności, która służy do filtrowania momentów wartych zilustrowania.
    Ilustrowany jest ostatni moment (narracja, która wywołała zdarzenie); wcześniejsze są tylko tłem -
    inaczej obraz pokazywał np. obronę Therona pod narracją o chybionym ciosie Arina.
    """

    def __init__(self, llm):
        self.llm = llm

    def analyze(
        self,
        events: list[str],
        character_names: list[str],
        lore_context: str = "",
        character_info: str = "",
        enemies: list[tuple[str, str]] | None = None,
        weapons: dict[str, str] | None = None,
        genders: dict[str, str] | None = None,
        setting: str = "",
    ) -> SceneSpec:
        """
        `enemies` to pary (klucz szablonu, angielski opis wyglądu) wrogów obecnych w scenie,
        `weapons` - angielska nazwa broni każdej postaci (z ekwipunku), `genders` - płeć postaci,
        `setting` - angielski opis scenerii scenariusza (miejsce, pora dnia), który kotwiczy obraz.
        """
        enemies = enemies or []
        context_block = f"World lore (for visual details):\n{lore_context[:600]}\n" if lore_context else ""
        enemies_block = (
            "Enemies in this scene (describe them exactly like this): "
            + "; ".join(visual for _, visual in enemies) + "\n"
            if enemies else "There are no enemies in this scene - do not add any monsters.\n"
        )
        recent = events[-4:]
        prompt = DIRECTOR_PROMPT.format(
            setting_block=(f"The whole adventure takes place here (the location must fit it): {setting}\n"
                           if setting else ""),
            characters=character_info or ", ".join(character_names) or "none",
            enemies_block=enemies_block,
            context_block=context_block,
            earlier="\n".join(recent[:-1]) or "(none)",
            moment=recent[-1] if recent else "",
        )
        raw = str(self.llm.complete(prompt))
        spec = self.parse(raw, character_names)
        if any(is_polish(v) for v in (spec.action, spec.location)):
            # qwen2.5 przy wstępie przepisał polską narrację jako "action": polskie słowa SD rozumie słabo,
            # a ich tokeny wypchnęły z promptu miejsce akcji (wyszedł zamek zamiast lasu).
            spec = self.parse(str(self.llm.complete(prompt + ENGLISH_NOTE)), character_names)
            if is_polish(spec.action):
                spec.action = ""
            if is_polish(spec.location):
                spec.location = "dark forest"
        spec.source_text = recent[-1] if recent else ""
        spec.enemies = [visual for _, visual in enemies]
        action = fix_enemy_names(spec.action, [kind for kind, _ in enemies])
        action = fix_pronouns(action, genders or {})
        spec.action = shorten_action(fix_character_weapons(action, weapons or {}))
        if NON_VISUAL_ACTION.search(spec.action):
            spec.importance = min(spec.importance, NON_VISUAL_IMPORTANCE)
        if setting:
            spec.location = anchor_location(spec.location, setting)
            # Pora dnia i światło ze scenerii: wcześniej poranne słońce i księżyc przeplatały się co turę.
            time = TIME_WORDS.search(setting)
            spec.time_of_day = "" if time else spec.time_of_day   # pora jest już w opisie scenerii
            if spec.location != setting and time:
                spec.location = f"{spec.location}, {time.group(0).lower()}"
            spec.lighting = spec.lighting if LIGHT_SOURCE.search(spec.lighting) else ""
        return spec

    @staticmethod
    def parse(raw: str, character_names: list[str]) -> SceneSpec:
        """Odporny parser odpowiedzi LLM; przy błędzie zwraca scenę domyślną o średniej ważności."""
        data: dict = {}
        match = JSON_BLOCK.search(raw)
        if match:
            try:
                data = json.loads(match.group(0))
            except json.JSONDecodeError:
                data = {}
        if not isinstance(data, dict):
            data = {}

        def text(key: str, default: str) -> str:
            return _text_value(data.get(key)) or default

        present = data.get("characters_present", [])
        if not isinstance(present, list):
            present = []
        # Zostawiamy tylko znane postacie graczy; pozostali (NPC) opisani są w "action".
        present = [n for n in character_names if any(n.lower() in str(p).lower() for p in present)]
        action = text("action", "")
        # Gdy opis akcji wymienia z imienia tylko część postaci, rysujemy tylko je (reszta to tło dla modelu,
        # a dwie postacie bez wroga SD rysował jako pojedynek bohaterów między sobą).
        named = [n for n in present if n.lower() in action.lower()]
        if named:
            present = named

        try:
            importance = max(1, min(5, int(data.get("importance", 3))))
        except (TypeError, ValueError):
            importance = 3

        return SceneSpec(
            location=text("location", "dark forest"),
            characters_present=present,
            action=action,
            mood=text("mood", "tense"),
            time_of_day=text("time_of_day", "night"),
            lighting=text("lighting", "dim light"),
            importance=importance,
        )
