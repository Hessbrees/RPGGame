"""Mechanika gry liczona w kodzie: kości, ataki, testy umiejętności i wrogowie.

Skala HP bohaterów to 100, więc obrażenia wrogów i premie bohaterów są dobrane do tej skali
(podręcznik w data/rules opisuje te same zasady w skali tabletop).
"""
import random
import re
from dataclasses import dataclass

from .game_state import NpcState

DICE_PATTERN = re.compile(r"^\s*(\d*)\s*[kd]\s*(\d+)\s*([+-]\s*\d+)?\s*$", re.IGNORECASE)

# Kolejność ma znaczenie: dłuższe nazwy przed krótszymi ("miecz długi" przed "miecz").
WEAPONS: list[tuple[str, str]] = [
    ("topór", "1k12"),
    ("miecz długi", "1k8"),
    ("miecz krótki", "1k6"),
    ("miecz", "1k6"),
    ("włócznia", "1k8"),
    ("kusza", "1k8"),
    ("łuk", "1k6"),
    ("maczuga", "1k6"),
    ("kostur", "1k6"),
    ("sztylet", "1k4"),
    ("nóż", "1k4"),
    ("pałka", "1k4"),
]
UNARMED = ("pięści", "1k2")

DEFENDING_AC_BONUS = 4
HEAL_ITEMS = {"mikstura": "2k8+6", "eliksir": "2k8+6", "bandaż": "1k8+4", "maść": "1k8+4", "prowiant": "1k4+2"}

# nazwa, HP, AC, bonus do ataku, obrażenia
ENEMY_TEMPLATES: dict[str, tuple[str, int, int, int, str]] = {
    "goblin": ("Goblin", 18, 12, 3, "1k8+4"),
    "wilk": ("Wilk", 22, 13, 4, "1k10+4"),
    "szkielet": ("Szkielet", 26, 13, 3, "1k8+5"),
    "bandyta": ("Bandyta", 30, 13, 4, "1k10+5"),
    "widmo": ("Widmo", 34, 14, 5, "2k6+4"),
    "strażnik": ("Strażnik Ruin", 45, 16, 5, "2k8+5"),
    "troll": ("Troll Leśny", 60, 14, 6, "2k10+6"),
}

# Czym walczy dany wróg (narrator bez tego daje wilkom miecze, a widmom zęby).
ENEMY_ATTACKS: dict[str, str] = {
    "goblin": "zardzewiały nóż i ostre zęby",
    "wilk": "kły i pazury (to zwierzę - nie ma broni)",
    "szkielet": "wyszczerbiony stary miecz",
    "bandyta": "pałka i nóż",
    "widmo": "lodowaty dotyk widmowych dłoni (to duch - nie ma ciała ani krwi)",
    "strażnik": "kamienna halabarda",
    "troll": "potężne pięści i wyrwany konar",
}


def roll_dice(spec: str, rng: random.Random) -> int:
    """Rzuca kośćmi w notacji '2k6+3' (lub '2d6+3'); wynik nie jest mniejszy od 0."""
    match = DICE_PATTERN.match(spec)
    if not match:
        raise ValueError(f"Niepoprawna notacja kości: {spec!r}")
    count = int(match.group(1) or 1)
    sides = int(match.group(2))
    bonus = int((match.group(3) or "0").replace(" ", ""))
    return max(0, sum(rng.randint(1, sides) for _ in range(count)) + bonus)


def dice_average(spec: str) -> float:
    match = DICE_PATTERN.match(spec)
    if not match:
        return 0.0
    count = int(match.group(1) or 1)
    sides = int(match.group(2))
    bonus = int((match.group(3) or "0").replace(" ", ""))
    return count * (sides + 1) / 2 + bonus


def pick_weapon(inventory: list[str]) -> tuple[str, str]:
    """Najlepsza broń z ekwipunku (po średnich obrażeniach); bez broni walczy się pięściami."""
    found: list[tuple[str, str]] = []
    for item in inventory:
        lowered = item.lower()
        for keyword, dice in WEAPONS:
            if keyword in lowered:
                found.append((item, dice))
                break
    return max(found, key=lambda w: dice_average(w[1])) if found else UNARMED


@dataclass
class AttackResult:
    roll: int
    total: int
    target_ac: int
    hit: bool
    critical: bool
    fumble: bool
    damage: int


def resolve_attack(
    attack_bonus: int,
    target_ac: int,
    damage_dice: str,
    rng: random.Random,
    damage_bonus: int = 0,
    damage_mult: float = 1.0,
) -> AttackResult:
    """Rzut k20 + bonus vs AC. 20 zawsze trafia i podwaja obrażenia, 1 zawsze pudłuje."""
    roll = rng.randint(1, 20)
    total = roll + attack_bonus
    critical, fumble = roll == 20, roll == 1
    hit = critical or (not fumble and total >= target_ac)
    damage = 0
    if hit:
        damage = max(1, round((roll_dice(damage_dice, rng) + damage_bonus) * damage_mult))
        if critical:
            damage *= 2
    return AttackResult(roll, total, target_ac, hit, critical, fumble, damage)


@dataclass
class CheckResult:
    roll: int
    total: int
    dc: int
    success: bool


def skill_check(bonus: int, dc: int, rng: random.Random) -> CheckResult:
    roll = rng.randint(1, 20)
    return CheckResult(roll, roll + bonus, dc, roll + bonus >= dc)


# Morale (jak w klasycznych zasadach: wróg, który dostał mocno albo widzi, jak pada towarzysz, sprawdza, czy walczy
# dalej). Wróg łamie się, gdy k20 < próg: gobliny tchórzą często, troll rzadko, a nieumarli i konstrukty nie mają
# morale wcale. Rozumne istoty zamiast uciekać czasem się poddają (niski rzut). Bez morale walki ciągnęły się po
# 8-10 rund i kończyły dopiero wymuszonym odwrotem po limicie.
MORALE: dict[str, int] = {"goblin": 12, "bandyta": 10, "wilk": 11, "troll": 7}
SURRENDERS = frozenset({"goblin", "bandyta"})
# Życie wrogów zależy od wielkości drużyny (szablony są dla czterech bohaterów): dwóch graczy zadaje o połowę mniej
# obrażeń na rundę, więc z pełnym HP wrogów każda walka trwała dwa razy dłużej.
FULL_PARTY = 4


def party_hp_factor(party_size: int) -> float:
    """Mnożnik HP wrogów: 1 gracz 0,4; 2 - 0,6; 3 - 0,8; 4 - 1,0 (więcej graczy - do 1,2)."""
    return max(0.4, min(1.2, (party_size + 1) / (FULL_PARTY + 1)))


def create_enemies(key: str, count: int, difficulty: float = 1.0, party_size: int = FULL_PARTY) -> list[NpcState]:
    """Tworzy wrogów z szablonu; trudność skaluje HP, bonus do ataku i obrażenia, wielkość drużyny - HP."""
    name, hp, ac, bonus, damage = ENEMY_TEMPLATES[key]
    scaled_hp = max(1, round(hp * difficulty * party_hp_factor(party_size)))
    scaled_bonus = bonus + round((difficulty - 1.0) * 2)
    enemies = []
    for i in range(count):
        label = f"{name} {i + 1}" if count > 1 else name
        enemies.append(NpcState(
            name=label,
            description=f"{name}, walczy: {ENEMY_ATTACKS.get(key, 'bronią')}",
            hp=scaled_hp,
            max_hp=scaled_hp,
            ac=ac,
            attack_bonus=scaled_bonus,
            damage=damage,
            damage_mult=difficulty,
            kind=key,
        ))
    return enemies
