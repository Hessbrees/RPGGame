"""
Układ kadru ze stanu gry: każda postać (bohater albo pojedynczy wróg) dostaje własną ramkę i własny opis.

Używany przez GLIGEN (StableDiffusionGLIGENPipeline): model dostaje ramki z opisami i rysuje w każdej z nich
osobną postać. Dzięki temu liczba postaci wynika z liczby ramek, a cechy jednej postaci (np. kaptur Arina)
nie przechodzą na inne (gobliny w kapturach przy samym prompcie tekstowym SD 1.5).
"""
import re
from dataclasses import dataclass

from .character_sheets import ENEMY_NOUNS, ENEMY_VISUALS, sheet_for, state_modifiers
from .scene_director import SceneSpec

# Pionowy zasięg ramki (góra, dół) zależny od rodzaju postaci: goblin jest niski, troll ogromny,
# wilk niski i szeroki. Współrzędne względne 0-1, (0, 0) to lewy górny róg.
HEIGHTS: dict[str, tuple[float, float]] = {
    "hero": (0.22, 0.97),
    "goblin": (0.45, 0.97),
    "wilk": (0.50, 0.97),
    "szkielet": (0.22, 0.97),
    "widmo": (0.12, 0.92),
    "troll": (0.05, 0.97),
    "bandyta": (0.22, 0.97),
    "strażnik": (0.05, 0.97),
}
UNCONSCIOUS = (0.72, 0.98)
LEFT, RIGHT, CENTER = (0.02, 0.48), (0.52, 0.98), (0.12, 0.88)
GAP = 0.02
# Najszersza ramka postaci danego rodzaju: szerokość / wysokość w pikselach. Jeden szkielet w ramce na pół
# kadru wychodził jako dwa szkielety albo kolaż z kilku paneli, w ramce pasującej do sylwetki stoi jeden.
MAX_ASPECT: dict[str, float] = {
    "hero": 0.6, "bandyta": 0.6, "szkielet": 0.6, "widmo": 0.75, "goblin": 0.85, "troll": 0.9,
    "strażnik": 0.9, "wilk": 1.8,
}

# Określenia każdej klasy dla detektora OWLv2 (klasa = "hero" albo klucz wroga). Kilka określeń na klasę,
# bo zakapturzonych bohaterów samo "a person" przegrywało z "a ghost", a szkielety z innymi klasami.
DETECTOR_QUERIES: dict[str, list[str]] = {
    "hero": ["a person", "a warrior", "a hooded man", "a knight"],
    "bandyta": ["a bandit"],
    "goblin": ["a goblin"],
    "wilk": ["a wolf"],
    "szkielet": ["a skeleton", "an undead skeleton warrior"],
    "widmo": ["a ghost", "a wraith"],
    "troll": ["a troll", "an ogre"],
    "strażnik": ["a statue", "a stone golem"],
    # Napisy i znaki wodne (SD 1.5 nauczony na zdjęciach z bazy stockowej) - kara przy wyborze wariantu.
    "watermark": ["a watermark"],
}

# Opisy dla CLIP przy sprawdzaniu zawartości każdej ramki osobno (wycinek obrazu: kto w niej stoi).
BOX_LABELS: dict[str, str] = {
    "hero": "a person in a hooded cloak or armor",
    "bandyta": "a bandit with a weapon",
    "goblin": "a small green goblin",
    "wilk": "a wolf",
    "szkielet": "a bony skeleton",
    "widmo": "a ghostly hooded wraith",
    "troll": "a huge troll",
    "strażnik": "a stone statue guardian",
}
EMPTY_LABEL = "empty misty forest with trees, no one"


@dataclass
class Figure:
    phrase: str
    box: tuple[float, float, float, float]   # x0, y0, x1, y1 (0-1)
    kind: str                                 # "hero" albo klucz szablonu wroga (klasa detektora)
    lying: bool = False                       # nieprzytomny bohater leżący przy dolnej krawędzi
    # Pełny opis do przebiegu na postać (karta postaci + akcja); pusty - jak phrase.
    detail: str = ""
    action: str = ""                          # czynność z opisu tury (poses.pose_for wybiera z niej pozę)


# Fragment akcji jednej postaci ma najwyżej tyle słów (opis ramki GLIGEN i przebiegu na postać).
CLAUSE_WORDS = 9
_CLAUSES = re.compile(r"[,;.:!]\s*|\s+(?:and|while|as)\s+(?=[A-Z])|\s+(?:while|as)\s+(?=the\s)")
# Nazwy wrogów (z dzierżawczym "'s", także z apostrofem typograficznym albo zepsutym kodowaniem).
_ENEMY_WORDS = re.compile(
    r"\b(?:(?:the|an?|two|three|four|five|several|\d+)\s+)?(?:skeletal\s+enemy|" + "|".join(
        re.escape(w) for w in sorted({w for pair in ENEMY_NOUNS.values() for w in pair} | {"enemy"},
                                     key=len, reverse=True)) + r")(?:\s+\d+)?(?P<pos>['’�]s)?\b", re.IGNORECASE)


def action_clause(action: str, name: str, others: list[str] = ()) -> str:
    """
    Co robi postać według opisu tury: zdanie składowe, którego podmiotem jest ta postać, bez imienia.
    "Theron blocks troll's strike with his longsword, protecting Brom" -> "blocks the enemy's strike with his
    longsword". Wrogowie stają się "the enemy" - ich nazwa w ramce bohatera rysowała w niej goblina czy trolla.
    """
    clauses = [c.strip() for c in _CLAUSES.split(action or "")]
    for i, clause in enumerate(clauses):
        # Podmiotem jest postać ("Theron blocks"), a nie jej rzecz ("Theron's sword glows").
        if not re.match(rf"{re.escape(name)}\b(?!['’�]s\b)", clause):
            continue
        rest = clause[len(name):].strip()
        # Podmiot złożony: "Theron and Lyra charge" - czynność jest w następnym członie, po imieniu.
        if not rest and i + 1 < len(clauses):
            follow = next((o for o in others if clauses[i + 1].startswith(o)), "")
            rest = clauses[i + 1][len(follow):].strip() if follow else ""
        rest = _ENEMY_WORDS.sub(lambda m: "the enemy's" if m.group("pos") else "the enemy", rest)
        rest = re.sub(r"\b(the|an?) (\w+) the enemy\b", r"\1 \2 enemy", rest)   # "the fallen goblin"
        for other in others:
            rest = re.sub(rf"\b{re.escape(other)}\b", "an ally", rest)
        return " ".join(rest.split()[:CLAUSE_WORDS]).rstrip(" ,;:-")
    return ""


def _row(count: int, span: tuple[float, float]) -> list[tuple[float, float]]:
    """Dzieli poziomy zakres na `count` równych pasów z odstępami."""
    start, end = span
    width = (end - start - GAP * (count - 1)) / count
    return [(start + i * (width + GAP), start + i * (width + GAP) + width) for i in range(count)]


def _staggered(span: tuple[float, float], index: int) -> tuple[float, float]:
    """Co druga postać nieco dalej (wyżej i mniejsza) - równy rząd figur GLIGEN rysował jak arkusz postaci."""
    top, bottom = span
    if index % 2 == 0:
        return top, bottom
    shift = (bottom - top) * 0.12
    return top + shift * 0.4, bottom - shift


def _fit(kind: str, x0: float, x1: float, top: float, bottom: float, aspect: float) -> tuple[float, float]:
    """Zwęża ramkę do sylwetki postaci (MAX_ASPECT), środkiem w jej pasie; `aspect` = szerokość / wysokość kadru."""
    widest = MAX_ASPECT.get(kind, MAX_ASPECT["hero"]) * (bottom - top) / aspect
    if x1 - x0 <= widest:
        return x0, x1
    middle = (x0 + x1) / 2
    return middle - widest / 2, middle + widest / 2


def plan_layout(scene: SceneSpec, player_states: list | None = None, aspect: float = 1.0) -> list[Figure]:
    """
    Ramki bohaterów (z lewej) i każdego żywego wroga osobno (z prawej). Bez wrogów - bohaterowie na środku.
    Postacie, które w opisie tury coś robią, stoją najbliżej wrogów i z przodu, a ich ramka dostaje tę akcję -
    wcześniej wszyscy stali w równym szeregu, a np. blokujący cios trolla Theron stał najdalej od niego.
    """
    by_name = {p.name: p for p in player_states or []}
    enemies = [kind for kind, count in scene.enemy_groups for _ in range(count) if kind in ENEMY_VISUALS]
    heroes = list(scene.characters_present)
    clauses = {name: action_clause(scene.action, name, [h for h in heroes if h != name]) for name in heroes}
    if enemies:   # działający bohaterowie z prawej, przy wrogach (kolejność pozostałych bez zmian)
        heroes = [h for h in heroes if not clauses[h]] + [h for h in heroes if clauses[h]]
    figures: list[Figure] = []

    hero_span = LEFT if enemies else CENTER
    passive = 0
    for name, (x0, x1) in zip(heroes, _row(len(heroes), hero_span) if heroes else []):
        state = by_name.get(name)
        sheet = sheet_for(name, state.persona if state else None)
        modifier = state_modifiers(state.hp) if state else ""
        extras = [x for x in (modifier, clauses[name]) if x]
        phrase = ", ".join([sheet.short or sheet.appearance, *extras])
        detail = ", ".join([sheet.appearance, *extras])
        # Nieprzytomny bohater leży: niska, szeroka ramka przy dolnej krawędzi.
        lying = state is not None and state.hp <= 0
        if lying:
            top, bottom = UNCONSCIOUS
        elif clauses[name]:
            top, bottom = HEIGHTS["hero"]
        else:   # bez akcji - co druga postać dalej; gdy ktoś działa, bierni zaczynają od dalszego planu
            top, bottom = _staggered(HEIGHTS["hero"], passive + (1 if any(clauses.values()) else 0))
            passive += 1
        if not lying:
            x0, x1 = _fit("hero", x0, x1, top, bottom, aspect)
        figures.append(Figure(phrase, (x0, top, x1, bottom), "hero", lying, detail, clauses[name]))

    enemy_span = RIGHT if heroes else CENTER
    for kind, (x0, x1) in zip(enemies, _row(len(enemies), enemy_span) if enemies else []):
        top, bottom = _staggered(HEIGHTS.get(kind, HEIGHTS["hero"]), len(figures))
        x0, x1 = _fit(kind, x0, x1, top, bottom, aspect)
        figures.append(Figure(ENEMY_VISUALS[kind], (x0, top, x1, bottom), kind))
    return figures


def expected_counts(figures: list[Figure]) -> dict[str, int]:
    """Oczekiwana liczba obiektów każdej klasy detektora (np. {"hero": 2, "goblin": 2})."""
    counts: dict[str, int] = {}
    for figure in figures:
        counts[figure.kind] = counts.get(figure.kind, 0) + 1
    return counts
