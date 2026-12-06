"""
Układ kadru ze stanu gry: każda postać (bohater albo pojedynczy wróg) dostaje własną ramkę i własny opis.

Używany przez GLIGEN (StableDiffusionGLIGENPipeline): model dostaje ramki z opisami i rysuje w każdej z nich
osobną postać. Dzięki temu liczba postaci wynika z liczby ramek, a cechy jednej postaci (np. kaptur Arina)
nie przechodzą na inne (gobliny w kapturach przy samym prompcie tekstowym SD 1.5).
"""
from dataclasses import dataclass

from .character_sheets import ENEMY_VISUALS, sheet_for, state_modifiers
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
}


@dataclass
class Figure:
    phrase: str
    box: tuple[float, float, float, float]   # x0, y0, x1, y1 (0-1)
    kind: str                                 # "hero" albo klucz szablonu wroga (klasa detektora)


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


def plan_layout(scene: SceneSpec, player_states: list | None = None) -> list[Figure]:
    """Ramki bohaterów (z lewej) i każdego żywego wroga osobno (z prawej). Bez wrogów - bohaterowie na środku."""
    by_name = {p.name: p for p in player_states or []}
    enemies = [kind for kind, count in scene.enemy_groups for _ in range(count) if kind in ENEMY_VISUALS]
    heroes = list(scene.characters_present)
    figures: list[Figure] = []

    hero_span = LEFT if enemies else CENTER
    for name, (x0, x1) in zip(heroes, _row(len(heroes), hero_span) if heroes else []):
        state = by_name.get(name)
        sheet = sheet_for(name, state.persona if state else None)
        phrase = sheet.short or sheet.appearance
        modifier = state_modifiers(state.hp) if state else ""
        if modifier:
            phrase = f"{phrase}, {modifier}"
        # Nieprzytomny bohater leży: niska, szeroka ramka przy dolnej krawędzi.
        top, bottom = UNCONSCIOUS if state is not None and state.hp <= 0 else _staggered(HEIGHTS["hero"], len(figures))
        figures.append(Figure(phrase, (x0, top, x1, bottom), "hero"))

    enemy_span = RIGHT if heroes else CENTER
    for kind, (x0, x1) in zip(enemies, _row(len(enemies), enemy_span) if enemies else []):
        top, bottom = _staggered(HEIGHTS.get(kind, HEIGHTS["hero"]), len(figures))
        figures.append(Figure(ENEMY_VISUALS[kind], (x0, top, x1, bottom), kind))
    return figures


def expected_counts(figures: list[Figure]) -> dict[str, int]:
    """Oczekiwana liczba obiektów każdej klasy detektora (np. {"hero": 2, "goblin": 2})."""
    counts: dict[str, int] = {}
    for figure in figures:
        counts[figure.kind] = counts.get(figure.kind, 0) + 1
    return counts
