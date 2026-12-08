from dataclasses import dataclass, field

# Wspólny blok stylu – dołączany do każdego promptu, aby obrazy z jednej sesji były spójne.
# Opis odpowiada stylowi zbioru treningowego LoRA, więc porównanie base vs LoRA jest uczciwe.
STYLE_PREFIX = "realistic fantasy digital art, concept art, dramatic lighting, highly detailed"

# Token aktywujący LoRA stylu (musi być taki sam jak --trigger w scripts.prepare_dataset).
STYLE_TRIGGER = "rpgstyle"

# Wspólny negatywny prompt.
NEGATIVE_PROMPT = (
    "blurry, low quality, deformed, extra limbs, extra fingers, bad anatomy, "
    "text, watermark, signature, cropped, out of frame, modern clothing, "
    "comic panels, collage, split screen, lightsaber, glowing sword, sci-fi, "
    # Konie, armie i tłumy pojawiały się zamiast drużyny (rycerz na koniu z armią przy podaniu mikstury).
    "horse, rider, mounted knight, army, crowd, castle, city street"
)


@dataclass
class CharacterSheet:
    """Stały opis wizualny postaci (po angielsku – modele dyfuzyjne są trenowane na angielskich opisach)."""

    name: str
    appearance: str
    trigger_token: str = ""          # token aktywujący LoRA postaci (pusty, jeśli brak LoRA)
    aliases: list[str] = field(default_factory=list)
    # Krótki opis na sceny z kilkoma postaciami: dwie pełne karty zajmowały ~45 z 75 tokenów CLIP
    # i z promptu wypadali wrogowie, miejsce i światło.
    short: str = ""

    def matches(self, text: str) -> bool:
        text_lower = text.lower()
        return any(n.lower() in text_lower for n in [self.name, *self.aliases])

    def render(self, use_trigger: bool = True, compact: bool = False) -> str:
        token = f"{self.trigger_token} " if (use_trigger and self.trigger_token) else ""
        return f"{token}{self.short if compact and self.short else self.appearance}"


# Karty zgodne z ekwipunkiem z gry (Theron nie ma tarczy, Arin ma jeden sztylet).
DEFAULT_SHEETS: dict[str, CharacterSheet] = {
    "Arin": CharacterSheet(
        name="Arin",
        appearance="a lean young thief, dark hooded cloak, short black hair, sharp green eyes, leather armor, a single dagger",
        short="young hooded male thief with a dagger",
    ),
    "Theron": CharacterSheet(
        name="Theron",
        appearance="a broad-shouldered veteran warrior, silver-trimmed plate armor, short brown beard, scarred face, a longsword",
        short="bearded male warrior in plate armor with a longsword",
    ),
    "Lyra": CharacterSheet(
        name="Lyra",
        appearance="a slender young female ranger, green hooded cloak, long auburn braid, leather armor, a longbow and quiver",
        short="young female ranger with a bow",
    ),
    # Ogolona głowa odróżnia go od brodatego Therona.
    "Brom": CharacterSheet(
        name="Brom",
        appearance="a stocky middle-aged male priest, grey wool robes over chainmail, shaved head, thick grey beard, a mace",
        short="bald male priest in grey robes with a mace",
    ),
}

# Wygląd wrogów po angielsku (polskie nazwy typu "wilk" model dyfuzyjny ignoruje), klucz = szablon wroga.
ENEMY_VISUALS: dict[str, str] = {
    "goblin": "small green-skinned goblin with pointed ears and a rusty knife",
    "wilk": "huge grey wolf with bared fangs",
    # "undead skeleton warrior" był zbyt podobny do wojownika w zbroi - GLIGEN zamieniał bohaterów w szkielety.
    # "grinning skull" dawał czasem samą wielką czaszkę na pół ramki zamiast całej postaci, a "white" - biały
    # panel albo prześcieradło za szkieletem.
    "szkielet": "full-body bony skeleton standing upright, pale bones, ribcage, arms and legs, rusty sword, no armor",
    "bandyta": "masked bandit with a club",
    # "guardian" dawał anioła w zbroi, a "translucent ghost" we mgle rozpływał się w samą mgłę.
    "widmo": "pale spectral wraith in tattered grey robes with glowing eyes",
    "strażnik": "giant stone guardian golem with a halberd",
    "troll": "hulking mossy forest troll",
}
ENEMY_VISUALS_PLURAL: dict[str, str] = {
    "goblin": "small green-skinned goblins with pointed ears and rusty knives",
    "wilk": "huge grey wolves with bared fangs",
    "szkielet": "full-body bony skeletons standing upright, pale bones, ribcages, arms and legs, rusty swords, no armor",
    "bandyta": "masked bandits with clubs",
    "widmo": "pale spectral wraiths in tattered grey robes with glowing eyes",
    "troll": "hulking mossy forest trolls",
}
# Krótka nazwa wroga (liczba pojedyncza, mnoga) do nagłówka kompozycji: "two adventurers fighting two goblins".
ENEMY_NOUNS: dict[str, tuple[str, str]] = {
    "goblin": ("goblin", "goblins"), "wilk": ("wolf", "wolves"), "szkielet": ("skeleton", "skeletons"),
    "bandyta": ("bandit", "bandits"), "widmo": ("wraith", "wraiths"), "strażnik": ("stone golem", "stone golems"),
    "troll": ("troll", "trolls"),
}
# Dodatki do negatywnego promptu zależne od wroga w scenie.
ENEMY_NEGATIVES: dict[str, str] = {
    "wilk": "werewolf, anthropomorphic wolf, wolf standing on two legs, wolf holding a weapon",
    "widmo": "angel, wings",
    "goblin": "orc army",
    # Szkielety wychodziły jak figurki na szarym tle zamiast w lesie.
    "szkielet": "figurine, toy, action figure, armored skeleton knight, giant skull, oversized skull, anatomy chart, white background",
}
NUMBER_WORDS = {1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six"}
# Broń z ekwipunku po angielsku (dłuższe nazwy przed krótszymi).
WEAPONS_EN: dict[str, str] = {
    "miecz długi": "longsword", "miecz krótki": "short sword", "miecz": "sword", "sztylet": "dagger",
    "nóż": "knife", "topór": "axe", "włócznia": "spear", "kusza": "crossbow", "łuk": "bow",
    "maczuga": "mace", "kostur": "staff", "pałka": "club",
}

# Słowa, którymi reżyser sceny (LLM) nazywa wrogów błędnie albo po polsku -> poprawna angielska nazwa.
ENEMY_WORDS: dict[str, tuple[str, list[str]]] = {
    "goblin": ("goblin", ["goblin"]),
    "wilk": ("wolf", ["werewolf", "wilk mgły", "wilka", "wilk"]),
    "szkielet": ("skeleton", ["szkielet"]),
    "bandyta": ("bandit", ["bandyta"]),
    "widmo": ("wraith", ["translucent ghost", "ghost", "spirit", "widmo", "widma"]),
    "strażnik": ("stone guardian", ["strażnik ruin", "strażnik"]),
    "troll": ("troll", ["troll leśny"]),
}


def sheet_for(name: str, persona: dict | None = None) -> CharacterSheet:
    """Zwraca kartę postaci; dla nieznanej postaci buduje opis z persony."""
    if name in DEFAULT_SHEETS:
        return DEFAULT_SHEETS[name]
    persona = persona or {}
    char_class = persona.get("class", "adventurer")
    return CharacterSheet(name=name, appearance=f"a {char_class}, fantasy adventurer")


def state_modifiers(hp: int, max_hp: int = 100) -> str:
    """
    Krótki modyfikator wyglądu zależny od HP. Długie "severely wounded, bloodied, exhausted" dla dwóch
    postaci wypychało z promptu (limit 75 tokenów CLIP) miejsce akcji i SD rysował zamki zamiast lasu.
    """
    if hp <= 0:
        return "lying unconscious on the ground"
    ratio = hp / max_hp if max_hp else 1.0
    if ratio <= 0.25:
        return "bloodied"
    if ratio <= 0.6:
        return "wounded"
    return ""
