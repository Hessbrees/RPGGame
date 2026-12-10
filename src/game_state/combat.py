"""Rozstrzyganie akcji graczy i wrogów w kodzie (wynik trafia do GM jako wiążący fakt)."""
import difflib
import json
import random
import re
from dataclasses import dataclass, field

from .game_state import GameState, NpcState, PlayerState
from .mechanics import (
    DEFENDING_AC_BONUS,
    HEAL_ITEMS,
    MORALE,
    SURRENDERS,
    pick_weapon,
    resolve_attack,
    roll_dice,
    skill_check,
)
from .state_updater import MAX_HP, MAX_INVENTORY, StateUpdate, apply_state_update

INTENT_KINDS = {"attack", "defend", "use_item", "give", "flee", "check", "other"}
JSON_BLOCK = re.compile(r"\{.*\}", re.DOTALL)

# Rdzenie słów (polska fleksja), dopasowywane na początku wyrazu.
ATTACK_STEMS = ("atak", "uderz", "tnę", "rąb", "dźg", "dzg", "strzel", "zabij", "zabić", "walcz", "ciąć", "pchnę")
DEFEND_STEMS = ("bronię", "bronić", "obron", "osłani", "osłon", "blokuj", "unik", "zasłani", "tarcz")
FLEE_STEMS = ("ucie", "wycof", "czmych", "zwiew")
ITEM_STEMS = ("używ", "użyj", "użyc", "wypij", "piję", "pij", "zażyw", "opatru", "zjadam")
# Podanie przedmiotu towarzyszowi ("podaję Theronowi miksturę", "daję mu sztylet").
GIVE_STEMS = ("poda", "daj", "daję", "dam", "przekaz", "wręcz", "oddaj", "oddaję")
# Czynności poza walką, których wynik nie jest pewny - rozstrzyga je test k20.
CHECK_STEMS = (
    "szuk", "przeszuk", "bada", "badam", "zbada", "nasłuch", "nasluch", "śledz", "śledź", "tropi", "skrad",
    "zakrad", "wspina", "wspin", "otwier", "otwor", "rozpozn", "odczyt", "wypatr", "przekon", "zagaduj", "wyważ",
)
FREE_CHECK_DC = 12


@dataclass
class ActionIntent:
    """Sklasyfikowana akcja gracza."""

    kind: str = "other"       # attack | defend | use_item | flee | check | other
    target: str = ""
    item: str = ""
    dc: int = 12
    from_llm: bool = True     # False, gdy użyto heurystyki zamiast odpowiedzi LLM


@dataclass
class Resolution:
    """Wynik rozstrzygnięcia: linie dla GM/konsoli i liczniki do metryk."""

    lines: list[str] = field(default_factory=list)
    kind: str = "other"
    attacks: int = 0
    hits: int = 0
    pvp_blocked: bool = False
    invalid_item: bool = False
    defeated: list[str] = field(default_factory=list)


# "AKCJA: ..." na początku linii albo dopisana po zdaniu (llama3 często pisze ją w tej samej linii).
DECLARED_ACTION = re.compile(
    r"(?:^|(?<=[\s.!?\"'„”]))[*_>\"'-]*AKCJA[\s*_]*:[\s*_]*(.+?)[\s*_]*$", re.IGNORECASE | re.MULTILINE
)


def extract_declared_action(text: str) -> str:
    """Ostatnia deklaracja 'AKCJA: ...' z odpowiedzi gracza (pusta, gdy gracz jej nie podał)."""
    matches = DECLARED_ACTION.findall(text)
    return matches[-1].strip(" *_\"'") if matches else ""


def _word_starts(text: str, stems: tuple[str, ...]) -> bool:
    words = re.findall(r"\w+", text.lower())
    return any(w.startswith(s) for w in words for s in stems)


def heuristic_intent(action: str) -> ActionIntent:
    """Zapasowa klasyfikacja akcji po słowach kluczowych, gdy LLM nie zwrócił poprawnego JSON-a."""
    if _word_starts(action, FLEE_STEMS):
        kind = "flee"
    elif _word_starts(action, ATTACK_STEMS):
        kind = "attack"
    elif _word_starts(action, DEFEND_STEMS):
        kind = "defend"
    elif _word_starts(action, GIVE_STEMS):
        kind = "give"
    elif _word_starts(action, ITEM_STEMS):
        kind = "use_item"
    else:
        kind = "other"
    return ActionIntent(kind=kind, from_llm=False)


def free_deed_intent(deed: str) -> ActionIntent | None:
    """Czynność z rozmowy swobodnej wymagająca testu (badanie, skradanie, nasłuchiwanie); None = bez rzutu."""
    if deed and _word_starts(deed, CHECK_STEMS):
        return ActionIntent(kind="check", dc=FREE_CHECK_DC, from_llm=False)
    return None


def parse_intent(raw: str) -> ActionIntent | None:
    """Parser odpowiedzi LLM (JSON); None, gdy odpowiedź jest nieczytelna."""
    match = JSON_BLOCK.search(raw)
    if not match:
        return None
    try:
        data = json.loads(match.group(0))
    except json.JSONDecodeError:
        return None
    if not isinstance(data, dict):
        return None
    kind = str(data.get("type", "")).strip().lower()
    if kind not in INTENT_KINDS:
        return None
    try:
        dc = int(float(data.get("dc", 12)))
    except (TypeError, ValueError):
        dc = 12
    return ActionIntent(
        kind=kind,
        target=str(data.get("target") or "").strip(),
        item=str(data.get("item") or "").strip(),
        dc=max(5, min(25, dc)),
    )


def _mentions(text: str, name: str) -> bool:
    """Czy tekst wspomina o nazwie (z tolerancją na odmianę: porównanie rdzenia pierwszego słowa)."""
    base = name.split()[0].lower()
    stem = base[: max(4, len(base) - 2)]
    return any(w.startswith(stem) for w in re.findall(r"\w+", text.lower()))


def _pick_enemy(text: str, enemies: list[NpcState]) -> NpcState | None:
    matches = [e for e in enemies if _mentions(text, e.name)]
    if not matches:
        return None
    digits = re.findall(r"\d+", text)
    for enemy in matches:
        if any(enemy.name.endswith(f" {d}") for d in digits):
            return enemy
    return matches[0]


def find_target(
    intent: ActionIntent, action_text: str, actor: PlayerState, state: GameState
) -> tuple[NpcState | None, bool]:
    """Zwraca (wróg, czy_to_PvP). Brak wskazania celu = pierwszy żywy wróg."""
    enemies = state.alive_enemies()
    for text in (intent.target, action_text):
        if not text:
            continue
        enemy = _pick_enemy(text, enemies)
        if enemy is not None:
            return enemy, False
        if any(p is not actor and _mentions(text, p.name) for p in state.players):
            return None, True
    return (enemies[0] if enemies else None), False


def _find_item(item_text: str, inventory: list[str]) -> str | None:
    wanted = item_text.lower().strip()
    if not wanted:
        return None
    for item in inventory:
        lowered = item.lower()
        if wanted in lowered or lowered in wanted:
            return item
    wanted_words = {w[:5] for w in re.findall(r"\w+", wanted) if len(w) > 2}
    for item in inventory:
        if wanted_words & {w[:5] for w in re.findall(r"\w+", item.lower())}:
            return item
    # Literówki klasyfikatora ("proviant", "prowad") - dopasowanie przybliżone do nazw z ekwipunku.
    lowered = {i.lower(): i for i in inventory}
    close = difflib.get_close_matches(wanted, lowered, n=1, cutoff=0.6)
    return lowered[close[0]] if close else None


def resolve_player_action(
    player: PlayerState,
    intent: ActionIntent,
    state: GameState,
    rng: random.Random,
    action_text: str = "",
) -> Resolution:
    """Rozstrzyga akcję gracza w kodzie (rzuty k20, obrażenia, ekwipunek); wynik jest wiążący dla GM."""
    player.defending = False
    player.evading = False
    result = Resolution(kind=intent.kind)

    if intent.kind == "attack":
        enemy, pvp = find_target(intent, action_text, player, state)
        if pvp:
            result.pvp_blocked = True
            result.lines.append(f"{player.name} chce zaatakować sojusznika - system odrzuca tę akcję, nic się nie dzieje.")
        elif enemy is not None:
            weapon, dice = pick_weapon(player.inventory)
            attack = resolve_attack(player.attack_bonus, enemy.ac, dice, rng, player.damage_bonus)
            result.attacks = 1
            sign = f"+{player.attack_bonus}" if player.attack_bonus >= 0 else str(player.attack_bonus)
            line = f"{player.name} atakuje: {enemy.name} ({weapon}): k20={attack.roll}{sign}={attack.total} vs AC {enemy.ac}"
            if attack.hit:
                result.hits = 1
                before = enemy.hp
                enemy.hp = max(0, enemy.hp - attack.damage)
                crit = " krytyczne" if attack.critical else ""
                line += f" - trafienie{crit}, {attack.damage} obrażeń ({enemy.name}: HP {before} -> {enemy.hp})"
                if enemy.hp == 0:
                    enemy.active = False
                    result.defeated.append(enemy.name)
                    line += f". {enemy.name} pada"
            else:
                line += " - pudło" + (" (krytyczna porażka)" if attack.fumble else "")
            result.lines.append(line + ".")
        # brak wrogów: atak jest czysto narracyjny (np. cios w drzwi), bez mechaniki

    elif intent.kind == "defend":
        player.defending = True
        result.lines.append(f"{player.name} przyjmuje postawę obronną (+{DEFENDING_AC_BONUS} AC do swojej następnej akcji).")

    elif intent.kind == "flee":
        enemies = state.alive_enemies()
        if enemies:
            dc = 10 + len(enemies)
            check = skill_check(player.attack_bonus, dc, rng)
            player.evading = check.success
            outcome = "udana - wrogowie nie dosięgną go w tej rundzie" if check.success else "nieudana"
            result.lines.append(f"{player.name} próbuje uciec: k20={check.roll}+{player.attack_bonus}={check.total} vs DC {dc} - {outcome}.")

    elif intent.kind == "check":
        check = skill_check(player.attack_bonus // 2, intent.dc, rng)
        outcome = "sukces" if check.success else "porażka"
        result.lines.append(f"{player.name}: sprawdzenie k20={check.roll}+{player.attack_bonus // 2}={check.total} vs DC {check.dc} - {outcome}.")

    elif intent.kind in ("use_item", "give"):
        _resolve_item(player, intent, rng, result, state, action_text)

    return result


def _ally_target(intent: ActionIntent, player: PlayerState, state: GameState | None,
                 action_text: str = "") -> PlayerState | None:
    """
    Sojusznik, któremu gracz podaje przedmiot albo którego leczy. Klasyfikator często nie podaje celu
    ("podam Theronowi miksturę" bez pola target) - wtedy szukamy imienia w treści akcji z czasownikiem
    podawania, a przy jawnym "give" i jednym towarzyszu bierzemy właśnie jego.
    """
    if state is None:
        return None
    allies = [p for p in state.players if p is not player]
    if intent.target:
        found = next((p for p in allies if _mentions(intent.target, p.name)), None)
        if found is not None:
            return found
    giving = intent.kind == "give" or _word_starts(action_text, GIVE_STEMS)
    if giving and action_text:
        found = next((p for p in allies if _mentions(action_text, p.name)), None)
        if found is not None:
            return found
    if intent.kind == "give" and len(allies) == 1:
        return allies[0]
    return None


def _named_item(text: str, inventory: list[str]) -> str:
    """Przedmiot z ekwipunku wspomniany w treści akcji (gdy klasyfikator nie podał pola item)."""
    return next((item for item in inventory if text and _mentions(text, item)), "")


def _resolve_item(player: PlayerState, intent: ActionIntent, rng: random.Random, result: Resolution,
                  state: GameState | None = None, action_text: str = "") -> None:
    item_text = intent.item or _named_item(action_text, player.inventory)
    if not item_text:
        return  # nie wiadomo, o jaki przedmiot chodzi - zostaje opis narracyjny
    owned = _find_item(item_text, player.inventory)
    if owned is None:
        result.invalid_item = True
        result.lines.append(f"{player.name} nie ma przedmiotu \"{item_text}\" w ekwipunku - akcja się nie udaje.")
        return
    ally = _ally_target(intent, player, state, action_text)
    heal_dice = next((d for key, d in HEAL_ITEMS.items() if key in owned.lower()), None)
    if heal_dice is None:
        if ally is not None:
            _give_item(player, ally, owned, result)
        return  # przedmiot bez efektu mechanicznego (np. pochodnia) - opisuje go GM
    patient = ally or player
    redirected = ""
    if patient.hp >= MAX_HP:
        # "Podaj miksturę do Lyry" przy zdrowej Lyrze i Theronie z 18 HP: gracze w walce chcą leczyć rannego,
        # a zdanie wskazuje kogoś innego (trzy zmarnowane tury w jednej rundzie). Mikstura trafia do najbardziej
        # rannego członka drużyny, także nieprzytomnego.
        wounded = [p for p in (state.players if state else [player]) if p.hp < MAX_HP]
        if not wounded:
            result.lines.append(f"{patient.name} ma pełne zdrowie - {player.name} nie zużywa przedmiotu: {owned}.")
            return
        redirected = f"{patient.name} ma pełne zdrowie, więc "
        patient = min(wounded, key=lambda p: p.hp)
    apply_state_update(player, StateUpdate(items_lost=[owned]))
    changes = apply_state_update(patient, StateUpdate(hp_change=roll_dice(heal_dice, rng)))
    if not patient.active and patient.hp > 0:
        patient.active = True   # mikstura stawia na nogi nieprzytomnego towarzysza
        changes.append("odzyskuje przytomność")
    target = "" if patient is player else f" na {patient.name}"
    note = f" ({redirected}przedmiot trafia do najbardziej rannego)" if redirected else ""
    result.lines.append(f"{player.name} używa: {owned}{target} ({', '.join(changes) or 'bez efektu'}){note}.")


def _give_item(giver: PlayerState, receiver: PlayerState, item: str, result: Resolution) -> None:
    """Przekazanie przedmiotu między graczami (naprawdę zmienia ekwipunki - wcześniej robiła to tylko narracja)."""
    if len(receiver.inventory) >= MAX_INVENTORY:
        result.lines.append(f"{receiver.name} nie ma miejsca na {item} - {giver.name} zatrzymuje przedmiot.")
        return
    giver.inventory.remove(item)
    receiver.inventory.append(item)
    result.kind = "give"
    result.lines.append(f"{giver.name} przekazuje: {item} -> {receiver.name}.")


def morale_check(state: GameState, rng: random.Random, checked: set[str], ally_fell: bool) -> list[str]:
    """
    Sprawdzenie morale wrogów (po akcjach drużyny, przed turą wrogów). Rzuca wróg, który właśnie stracił połowę
    HP (raz) albo widział, jak pada towarzysz. Złamany wróg ucieka albo się poddaje - schodzi z pola walki.
    Zwraca linie mechaniki (k20 vs próg).
    """
    lines = []
    for enemy in state.alive_enemies():
        threshold = MORALE.get(enemy.kind, 0)
        bloodied = enemy.hp * 2 <= enemy.max_hp and enemy.name not in checked
        if not threshold or not (bloodied or ally_fell):
            continue
        if bloodied:
            checked.add(enemy.name)
        roll = rng.randint(1, 20)
        if roll >= threshold:
            lines.append(f"Morale: {enemy.name} k20={roll} vs {threshold} - walczy dalej.")
            continue
        enemy.active = False
        enemy.status = "poddał się" if enemy.kind in SURRENDERS and roll * 2 < threshold else "uciekł"
        lines.append(f"Morale: {enemy.name} k20={roll} vs {threshold} - {enemy.status}.")
    return lines


def resolve_enemy_turn(state: GameState, rng: random.Random) -> Resolution:
    """Każdy żywy wróg atakuje losowego aktywnego gracza; obrażenia są stosowane w kodzie."""
    result = Resolution(kind="enemy_turn")
    for enemy in state.alive_enemies():
        targets = [p for p in state.players if p.active and not p.evading]
        if not targets:
            if any(p.active for p in state.players):
                result.lines.append(f"{enemy.name} nie może dosięgnąć nikogo w tej rundzie.")
            break
        target = rng.choice(targets)
        ac = target.ac + (DEFENDING_AC_BONUS if target.defending else 0)
        attack = resolve_attack(enemy.attack_bonus, ac, enemy.damage, rng, damage_mult=enemy.damage_mult)
        result.attacks += 1
        line = f"{enemy.name} atakuje: {target.name}: k20={attack.roll}+{enemy.attack_bonus}={attack.total} vs AC {ac}"
        if attack.hit:
            result.hits += 1
            changes = apply_state_update(target, StateUpdate(hp_change=-attack.damage))
            crit = " krytyczne" if attack.critical else ""
            line += f" - trafienie{crit}, {attack.damage} obrażeń ({', '.join(changes)})"
        else:
            line += " - pudło"
        result.lines.append(line + ".")
    return result


def difficulty_delta(state: GameState) -> float:
    """Dynamiczna trudność po starciu: dobrze radzący sobie gracze dostają trudniejsze starcia, ranni - łatwiejsze."""
    if not state.players:
        return 0.0
    ratio = sum(p.hp for p in state.players) / (100 * len(state.players))
    if any(not p.active for p in state.players) or ratio < 0.4:
        return -0.2
    if ratio > 0.75:
        return 0.15
    return 0.0
