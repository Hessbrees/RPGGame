import random
from types import SimpleNamespace

import pytest

from helpers import ConstRng
from src.game_state.combat import (
    ActionIntent,
    difficulty_delta,
    extract_declared_action,
    heuristic_intent,
    parse_intent,
    resolve_enemy_turn,
    resolve_player_action,
)
from src.game_state.game_state import GameState, GameVibe, PlayerState
from src.game_state.mechanics import create_enemies, dice_average, pick_weapon, resolve_attack, roll_dice
from src.game_state.scenario import list_scenarios, load_scenario, load_vibe_profile, parse_scenario
from src.game_state.state_updater import strip_state_dump


def make_state(enemy_key="goblin", count=1, difficulty=1.0):
    state = GameState(difficulty=difficulty)
    state.players = [
        PlayerState("Arin", hp=100, inventory=["sztylet", "mikstura leczenia"], ac=13, attack_bonus=3, damage_bonus=4),
        PlayerState("Theron", hp=100, inventory=["miecz długi"], ac=15, attack_bonus=4, damage_bonus=6),
    ]
    if enemy_key:
        for enemy in create_enemies(enemy_key, count, difficulty):
            state.add_npc(enemy)
    return state


def test_roll_dice_notation_and_bounds():
    rng = random.Random(1)
    for _ in range(50):
        assert 3 <= roll_dice("2k6+1", rng) <= 13
    assert roll_dice("1d4", ConstRng(3)) == 3
    assert dice_average("2k6+3") == 10
    with pytest.raises(ValueError):
        roll_dice("kostka", rng)


def test_pick_weapon_prefers_strongest_and_falls_back_to_fists():
    assert pick_weapon(["sztylet", "miecz długi", "pochodnia"]) == ("miecz długi", "1k8")
    assert pick_weapon(["pochodnia", "prowiant"])[0] == "pięści"


def test_attack_rules_natural_20_always_hits_and_doubles_and_natural_1_misses():
    crit = resolve_attack(-10, 99, "1k6", ConstRng(20))
    assert crit.hit and crit.critical and crit.damage == 40
    fumble = resolve_attack(50, 1, "1k6", ConstRng(1))
    assert not fumble.hit and fumble.fumble and fumble.damage == 0


def test_enemy_stats_scale_with_difficulty():
    easy = create_enemies("goblin", 1, 0.5)[0]
    hard = create_enemies("goblin", 1, 1.5)[0]
    assert hard.hp > easy.hp and hard.attack_bonus > easy.attack_bonus and hard.damage_mult > easy.damage_mult
    assert [e.name for e in create_enemies("wilk", 2)] == ["Wilk 1", "Wilk 2"]


def test_attack_is_resolved_in_code_and_can_defeat_enemy():
    state = make_state("goblin", 1)
    result = resolve_player_action(state.players[0], ActionIntent("attack", "goblina"), state, ConstRng(20))
    goblin = state.active_npcs[0]
    assert result.hits == 1 and goblin.hp == 0 and not goblin.active
    assert result.defeated == ["Goblin"] and "pada" in result.lines[0]


def test_attack_picks_target_by_declined_name_and_number():
    state = make_state("goblin", 2)
    resolve_player_action(state.players[1], ActionIntent("attack"), state, ConstRng(20), action_text="Tnę goblina 2 mieczem")
    first, second = state.active_npcs
    assert first.active and not second.active


def test_attacking_an_ally_is_blocked():
    state = make_state("goblin", 1)
    result = resolve_player_action(state.players[0], ActionIntent("attack", "Theron"), state, ConstRng(20))
    assert result.pvp_blocked and state.players[1].hp == 100 and state.active_npcs[0].hp == state.active_npcs[0].max_hp


def test_attack_without_enemies_has_no_mechanics():
    state = make_state(None)
    result = resolve_player_action(state.players[0], ActionIntent("attack"), state, ConstRng(20))
    assert result.lines == [] and result.attacks == 0


def test_using_missing_item_fails_and_potion_heals_and_is_consumed():
    state = make_state("goblin", 1)
    arin = state.players[0]
    missing = resolve_player_action(arin, ActionIntent("use_item", item="granat"), state, ConstRng(1))
    assert missing.invalid_item and "nie ma przedmiotu" in missing.lines[0]

    wasted = resolve_player_action(arin, ActionIntent("use_item", item="mikstura"), state, ConstRng(3))
    assert "pełne zdrowie" in wasted.lines[0] and "mikstura leczenia" in arin.inventory  # przy 100 HP nie marnuje

    arin.hp = 40
    healed = resolve_player_action(arin, ActionIntent("use_item", item="mikstury"), state, ConstRng(3))
    assert arin.hp > 40 and "mikstura leczenia" not in arin.inventory and not healed.invalid_item


def test_enemy_turn_uses_defense_bonus_and_deals_damage_in_code():
    state = make_state("goblin", 1)
    arin = state.players[0]
    arin.defending = True
    hit = resolve_enemy_turn(state, ConstRng(20))
    assert hit.hits == 1 and arin.hp < 100
    arin.hp = 100
    miss = resolve_enemy_turn(state, ConstRng(1))
    assert miss.hits == 0 and arin.hp == 100


def test_successful_flee_protects_from_enemy_attacks_this_round():
    state = make_state("goblin", 1)
    for player in state.players:
        resolve_player_action(player, ActionIntent("flee"), state, ConstRng(20))
    result = resolve_enemy_turn(state, ConstRng(20))
    assert result.attacks == 0 and all(p.hp == 100 for p in state.players)


def test_defend_resets_on_next_action():
    state = make_state("goblin", 1)
    arin = state.players[0]
    resolve_player_action(arin, ActionIntent("defend"), state, ConstRng(10))
    assert arin.defending
    resolve_player_action(arin, ActionIntent("other"), state, ConstRng(10))
    assert not arin.defending


def test_parse_intent_and_heuristic_fallback():
    intent = parse_intent('Wynik: {"type": "Attack", "target": "Goblin", "item": null, "dc": 15}')
    assert intent == ActionIntent(kind="attack", target="Goblin", item="", dc=15)
    assert parse_intent('{"type": "check", "dc": 99}').dc == 25
    assert parse_intent("brak jsona") is None
    assert parse_intent('{"type": "taniec"}') is None

    assert heuristic_intent("Atakuję goblina mieczem").kind == "attack"
    assert heuristic_intent("Uciekam w las").kind == "flee"
    assert heuristic_intent("Bronię Therona tarczą").kind == "defend"
    assert heuristic_intent("Wyciągam broń i rozglądam się").kind == "other"
    assert not heuristic_intent("cokolwiek").from_llm


def test_declared_action_line_wins_over_ambiguous_description():
    text = "Zaczynam się chronić pochodnią...\n**AKCJA: Atakuję Goblina 1**\n"
    assert extract_declared_action(text) == "Atakuję Goblina 1"
    assert extract_declared_action("Samo opowiadanie bez deklaracji.") == ""
    assert extract_declared_action("akcja: Uciekam\nAKCJA: Obrona") == "Obrona"
    assert heuristic_intent(extract_declared_action(text)).kind == "attack"


def test_difficulty_adapts_to_how_well_players_do():
    state = make_state(None)
    assert difficulty_delta(state) > 0
    state.players[0].hp = 30
    state.players[1].hp = 40
    assert difficulty_delta(state) < 0
    state.players[0].hp, state.players[1].hp = 70, 70
    assert difficulty_delta(state) == 0
    state.adjust_difficulty(10)
    assert state.difficulty == 2.0
    state.adjust_difficulty(-10)
    assert state.difficulty == 0.5


def test_state_description_lists_enemies_and_hides_gm_notes():
    state = make_state("wilk", 2)
    state.set_hidden_info("wskazówki GM", "tajemnica")
    assert "Wilk 1: HP" in state.describe_state()
    assert "tajemnica" not in str(state.get_public_state())


def test_strip_state_dump_removes_label_and_hp_lines():
    text = "Cios trafia Therona.\nStan gry: Arin 80\nKoncesje: Theron HP 0/100\nTheron HP 20/100\nCo robisz?"
    assert strip_state_dump(text) == "Cios trafia Therona.\nCo robisz?"


def test_scenarios_load_with_encounters_and_secret_notes():
    assert {"las_szeptow", "ruiny_elderath"} <= set(list_scenarios())
    scenario = load_scenario("ruiny_elderath")
    assert scenario.name == "Ruiny Elderath"
    assert scenario.encounters == [("szkielet", 2), ("bandyta", 2), ("strażnik", 1)]
    assert "animowany posąg" in scenario.gm_notes
    with pytest.raises(ValueError, match="Dostępne"):
        load_scenario("nie_ma_takiego")


def test_parse_scenario_handles_missing_sections():
    scenario = parse_scenario("x", "# Mini\n\n## Spotkania\n- wilk\n- goblin ×3\n")
    assert scenario.name == "Mini" and scenario.encounters == [("wilk", 1), ("goblin", 3)]


def test_vibe_profile_comes_from_player_preferences_file():
    assert "Surowe konsekwencje" in load_vibe_profile(GameVibe.HARD)
    assert "Mix akcji" in load_vibe_profile("zrównoważona")


def test_potion_can_heal_an_ally_and_item_typos_are_tolerated():
    state = make_state("goblin", 1)
    arin, theron = state.players
    theron.hp = 50
    given = resolve_player_action(arin, ActionIntent("use_item", item="mikstura", target="Theron"), state, ConstRng(3))
    assert theron.hp > 50 and arin.hp == 100 and "mikstura leczenia" not in arin.inventory
    assert "na Theron" in given.lines[0]
    arin.inventory.append("prowiant")
    food = resolve_player_action(arin, ActionIntent("use_item", item="proviants"), state, ConstRng(3))
    assert not food.invalid_item


def test_potion_goes_to_the_ally_named_in_the_action_even_without_classifier_target():
    state = make_state("goblin", 1)
    arin, theron = state.players
    arin.hp, theron.hp = 79, 60
    # Ostatnia gra: klasyfikator nie podał celu i mikstura dla Therona wyleczyła Arina.
    result = resolve_player_action(arin, ActionIntent("use_item", item="mikstura leczenia"), state, ConstRng(3),
                                   action_text="Podam Theronowi miksturę leczenia")
    assert theron.hp > 60 and arin.hp == 79 and "na Theron" in result.lines[0]


def test_giving_an_item_moves_it_between_inventories_and_missing_items_are_refused():
    state = make_state("goblin", 1)
    arin, theron = state.players
    given = resolve_player_action(arin, ActionIntent("give", item="sztylet"), state, ConstRng(3),
                                  action_text="Daję Theronowi sztylet")
    assert "sztylet" not in arin.inventory and "sztylet" in theron.inventory
    assert given.lines == ["Arin przekazuje: sztylet -> Theron."]
    # Theron nie ma pochodni - przedmiot nie powstaje z niczego.
    missing = resolve_player_action(theron, ActionIntent("give", item="pochodnia"), state, ConstRng(3),
                                    action_text="Podaję Arinowi pochodnię")
    assert missing.invalid_item and "pochodnia" not in arin.inventory
    assert heuristic_intent("Podaję Arinowi sztylet").kind == "give"


def test_potion_given_to_an_unconscious_ally_brings_him_back():
    state = make_state("goblin", 1)
    arin, theron = state.players
    theron.hp, theron.active = 0, False
    result = resolve_player_action(arin, ActionIntent("give", item="mikstura"), state, ConstRng(3),
                                   action_text="Wlewam Theronowi miksturę do ust")
    assert theron.active and theron.hp > 0 and "odzyskuje przytomność" in result.lines[0]


def test_state_description_names_the_condition_in_words():
    state = make_state("wilk", 1)
    state.players[0].hp, state.players[1].hp = 91, 50
    text = state.describe_state()
    assert "Arin: HP 91/100 (lekko ranny" in text and "Theron: HP 50/100 (ranny, przytomny" in text
    assert "Wilk: HP" in text and "nietknięty" in text
    state.active_npcs = []
    assert "wrogów w pobliżu: brak" in state.describe_state()
    assert "kły i pazury" in create_enemies("wilk", 1)[0].description


def test_potion_for_a_healthy_ally_goes_to_the_most_wounded_member_of_the_party():
    state = make_state("troll", 1)
    arin, theron = state.players
    arin.hp = 18                                           # Arin krwawi, a podaje miksturę zdrowemu Theronowi
    result = resolve_player_action(arin, ActionIntent("give", target="Theron", item="mikstura"), state, ConstRng(3),
                                   action_text="Podaj miksturę do Therona")
    assert arin.hp > 18 and theron.hp == 100 and "mikstura leczenia" not in arin.inventory
    assert "Theron ma pełne zdrowie, więc przedmiot trafia do najbardziej rannego" in result.lines[0]


def test_gm_notes_reveal_enemies_only_after_the_party_meets_them():
    from src.game_state.scenario import visible_gm_notes

    notes = load_scenario("las_szeptow").gm_notes
    early = visible_gm_notes(notes, ["szkielet", "widmo", "troll"])
    assert "Goblini są sługami" in early and "kamienia ukrytego" in early
    assert "Troll" not in early and "Widmo" not in early and "Szkielety" not in early
    assert "Troll Leśny" in visible_gm_notes(notes, [])
