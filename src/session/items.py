"""
Użycie przedmiotów w sesji, odczytane z linii mechaniki (combat.py zapisuje je w stałych formatach):
- "Lyra atakuje: Goblin 1 (łuk): k20=... - trafienie, ..."  -> atak bronią,
- "Brom używa: mikstura leczenia na Lyra (HP 78 -> 95)."   -> zużycie przedmiotu,
- "Lyra przekazuje: pochodnia -> Theron."                   -> przekazanie.
"""
import re
from dataclasses import dataclass, field

ATTACK = re.compile(r"^(?P<actor>.+?) atakuje: (?P<target>.+?) \((?P<item>[^()]+)\): k20")
USE = re.compile(r"^(?P<actor>.+?) używa: (?P<item>.+?)(?: na (?P<target>[^()]+?))? \(")
GIVE = re.compile(r"^(?P<actor>.+?) przekazuje: (?P<item>.+?) -> (?P<target>.+?)\.?$")


@dataclass
class ItemUse:
    turn: int
    actor: str
    item: str
    kind: str            # "attack" | "use" | "give"
    target: str = ""
    success: bool = True  # atak: trafienie


@dataclass
class ItemSummary:
    item: str
    attacks: int = 0
    hits: int = 0
    uses: int = 0
    gives: int = 0
    actors: list[str] = field(default_factory=list)
    first_turn: int = 0

    @property
    def total(self) -> int:
        return self.attacks + self.uses + self.gives


def parse_line(line: str, turn: int = 0) -> ItemUse | None:
    """Użycie przedmiotu z jednej linii mechaniki albo None (rzut testu, atak wroga, obrona)."""
    if match := ATTACK.match(line):
        return ItemUse(turn, match["actor"], match["item"].strip(), "attack", match["target"],
                       success="trafienie" in line)
    if match := USE.match(line):
        return ItemUse(turn, match["actor"], match["item"].strip(), "use", match["target"] or "")
    if match := GIVE.match(line):
        return ItemUse(turn, match["actor"], match["item"].strip(), "give", match["target"])
    return None


def item_uses(events: list[dict]) -> list[ItemUse]:
    uses = []
    for e in events:
        if e.get("type") == "mechanics":
            for line in e.get("lines", []):
                if use := parse_line(line, e.get("turn", 0)):
                    uses.append(use)
    return uses


def summarize(uses: list[ItemUse]) -> list[ItemSummary]:
    """Podsumowanie każdego przedmiotu, w kolejności pierwszego użycia."""
    out: dict[str, ItemSummary] = {}
    for use in uses:
        key = use.item.lower()
        s = out.setdefault(key, ItemSummary(use.item, first_turn=use.turn))
        if use.kind == "attack":
            s.attacks += 1
            s.hits += use.success
        elif use.kind == "use":
            s.uses += 1
        else:
            s.gives += 1
        if use.actor not in s.actors:
            s.actors.append(use.actor)
    return list(out.values())


def session_items(events: list[dict]) -> list[str]:
    """Wszystkie przedmioty sesji: z ekwipunku w zapisach stanu i z linii mechaniki (np. broń z ataku)."""
    names: dict[str, None] = {}
    for e in events:
        if e.get("type") == "status":
            for p in e.get("players", []):
                names.update(dict.fromkeys(i.strip().lower() for i in p.get("inventory", []) if i.strip()))
    names.update(dict.fromkeys(u.item.lower() for u in item_uses(events)))
    return list(names)
