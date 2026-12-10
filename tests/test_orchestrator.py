import json
import random
from collections import Counter

import pytest
from helpers import ConstRng
from llama_index.core.embeddings import MockEmbedding

from src.game_state.game_state import ConversationMode
from src.orchestrator.game_orchestrator import TURN_ROUNDS_BEFORE_FREE, GameOrchestrator, TableRound
from src.rags.base_rag import BaseRAG
from src.rags.chronicle_rag import ChronicleRAG


class ScriptedLLM:
    """Atrapa LLM: odpowiedź zależy od typu promptu; zapamiętuje wszystkie prompty."""

    def __init__(self, name="stub", hp_changes=None, incapacitated=(), intent=None,
                 table_reply="Mgła rzednie, a przy drzewie widać ślady.\nDALEJ: ROZMOWA", player_turn=None):
        self.name = name
        self.table_reply = table_reply
        self.player_turn = player_turn
        self.hp_changes = {"Arin": -20} if hp_changes is None else hp_changes
        self.incapacitated = incapacitated
        self.intent = intent
        self.prompts: list[str] = []

    def complete(self, prompt):
        self.prompts.append(prompt)
        if "Klasyfikujesz akcje" in prompt and self.intent:
            return json.dumps(self.intent)
        if "jesteś arbitrem" in prompt.lower():
            names = ("Arin", "Theron")
            return json.dumps({
                n: {"hp_change": self.hp_changes.get(n, 0), "incapacitated": n in self.incapacitated,
                    "items_gained": [], "items_lost": []}
                for n in names
            })
        if "Akcja gracza:" in prompt:
            return "Cios trafia postać.\nStan gry: {'turn': 3, 'players': [{'hp': 10}]}\nCo dalej?"
        if "W tej rundzie gracze:" in prompt:
            return self.table_reply
        if "Na scenę wkraczają dokładnie" in prompt:
            return "Z zarośli wyskakują Goblin 1 i Goblin 2."
        if self.player_turn and "MÓWIĘ:" in prompt:
            return self.player_turn
        if "Podsumuj zwięźle" in prompt:
            return "Streszczenie sesji."
        return "Rozglądam się po okolicy."


class StableTable(random.Random):
    """Deterministyczny generator stołu: losowanie wybiera opcję o największej wadze, liczby - dolną granicę."""

    def __init__(self, chance=0.999):
        super().__init__(0)
        self.chance = chance

    def random(self):
        return self.chance

    def gauss(self, mu, sigma=1.0):
        return mu

    def randint(self, a, b):
        return a

    def choice(self, seq):
        return seq[0]

    def choices(self, population, weights=None, k=1):
        best = max(range(len(population)), key=lambda i: weights[i]) if weights else 0
        return [population[best]] * k


@pytest.fixture
def make_game(tmp_path, monkeypatch):
    monkeypatch.setenv("CHROMA_DB_PATH", str(tmp_path / "chroma"))
    chronicle_dir = tmp_path / "chronicle"
    chronicle_dir.mkdir()
    (chronicle_dir / "journal.json").write_text("[]", encoding="utf-8")
    monkeypatch.setattr(ChronicleRAG, "JOURNAL_FILE", str(chronicle_dir / "journal.json"))
    monkeypatch.setattr(ChronicleRAG, "DATA_DIR", str(chronicle_dir))
    monkeypatch.setattr(BaseRAG, "query", lambda self, question: "Zasada: akcje bojowe rozstrzyga rzut k20.")

    def build(spontaneous=False, **kwargs):
        kwargs.setdefault("llm", ScriptedLLM())
        game = GameOrchestrator(embed_model=MockEmbedding(embed_dim=8), **kwargs)
        if not spontaneous:
            # Przewidywalny stół: najkrótsze sceny, mówi ten, kto ma największą wagę, żadna szansa się nie spełnia.
            game.table_rng = StableTable()
            if game.scenes:
                game._set_scene(0)
        return game

    return build


def player(game, name):
    return next(p for p in game.game_state.players if p.name == name)


def test_gm_prompt_names_the_acting_player_and_includes_rules(make_game):
    llm = ScriptedLLM()
    game = make_game(llm=llm)
    game.process_player_action("Atakuję goblina", "Theron")
    gm_prompt = next(p for p in llm.prompts if "Akcja gracza:" in p)
    assert "Akcję wykonuje gracz: Theron (wojownik)" in gm_prompt
    assert "rzut k20" in gm_prompt
    assert "Arin: HP 100/100" in gm_prompt


def test_action_updates_the_hit_player_and_cleans_narration(make_game):
    game = make_game()
    response = game.process_player_action("Atakuję goblina", "Theron")
    assert player(game, "Arin").hp == 80
    assert player(game, "Theron").hp == 100
    assert "{" not in response
    assert game.last_state_changes == {"Arin": ["HP 100 -> 80"]}


def test_incapacitated_player_is_set_to_zero_hp(make_game):
    game = make_game(llm=ScriptedLLM(hp_changes={}, incapacitated=("Theron",)))
    game.process_player_action("Atakuję", "Arin")
    assert player(game, "Theron").hp == 0 and not player(game, "Theron").active
    assert player(game, "Arin").active


def test_state_change_is_written_to_chronicle(make_game):
    game = make_game()
    game.process_player_action("Atakuję goblina", "Arin")
    entries = json.loads(open(ChronicleRAG.JOURNAL_FILE, encoding="utf-8").read())
    assert any("Stan Arin: HP 100 -> 80" in e for e in entries)


def test_game_over_when_all_players_reach_zero_hp(make_game):
    game = make_game(llm=ScriptedLLM(hp_changes={"Arin": -50, "Theron": -50}))
    assert not game.is_game_over()
    for _ in range(2):
        for name in ("Arin", "Theron"):
            game.process_player_action("Stoję w miejscu", name)
    assert game.is_game_over()


def test_turn_based_returns_to_free_conversation_and_advances_turns(make_game):
    game = make_game(llm=ScriptedLLM(hp_changes={}))
    game.game_state.conversation_mode = ConversationMode.TURN_BASED
    for i in range(TURN_ROUNDS_BEFORE_FREE):
        assert game.game_state.conversation_mode == ConversationMode.TURN_BASED
        game.run_turn_based_round()
    assert game.game_state.conversation_mode == ConversationMode.FREE
    assert game.game_state.current_turn == TURN_ROUNDS_BEFORE_FREE


def test_free_conversation_ignores_history_from_before_it_started(make_game):
    game = make_game(llm=ScriptedLLM(hp_changes={}))
    game.message_history = [{"speaker": "GM", "type": "narration", "content": "atak", "visible_to": ["all"]}] * 15
    game._free_conv_start = len(game.message_history)
    game._scene_max = 5                                  # scena jeszcze trwa - walkę mogłoby wywołać tylko „atak”
    game.run_free_conversation(max_exchanges=2)
    assert game.game_state.conversation_mode == ConversationMode.FREE
    assert game.game_state.current_turn == 1


def test_separate_models_for_gm_and_players(make_game):
    default, gm, arin, theron = (ScriptedLLM(n) for n in ("default", "gm", "arin", "theron"))
    game = make_game(llm=default, gm_llm=gm, player_llms=[arin, theron])
    assert game.game_master.llm is gm
    assert [p.llm for p in game.players] == [arin, theron]


def test_default_model_is_used_for_every_role(make_game):
    default = ScriptedLLM("default")
    game = make_game(llm=default)
    assert game.game_master.llm is default
    assert all(p.llm is default for p in game.players)


def test_new_session_archives_previous_journal(make_game, tmp_path):
    journal = tmp_path / "chronicle" / "journal.json"
    journal.write_text(json.dumps(["[Tura 0] stary wpis"]), encoding="utf-8")
    make_game()
    assert json.loads(journal.read_text(encoding="utf-8")) == []
    archived = list((tmp_path / "chronicle" / "archive").glob("journal_*.json"))
    assert len(archived) == 1 and "stary wpis" in archived[0].read_text(encoding="utf-8")


def test_keep_journal_appends_to_existing_one(make_game, tmp_path):
    journal = tmp_path / "chronicle" / "journal.json"
    journal.write_text(json.dumps(["[Tura 0] stary wpis"]), encoding="utf-8")
    make_game(new_session=False)
    assert json.loads(journal.read_text(encoding="utf-8")) == ["[Tura 0] stary wpis"]


def test_journal_is_compressed_when_too_long(make_game, tmp_path):
    game = make_game()
    for i in range(45):
        game.chronicle_rag.add_entry(f"wpis {i}")
    game._maybe_compress_journal()
    entries = json.loads((tmp_path / "chronicle" / "journal.json").read_text(encoding="utf-8"))
    assert entries[0].startswith("[PODSUMOWANIE]") and len(entries) == 6


# ---------------------------------------------------------------------------
# Mechanika walki, scenariusze, kontekst graczy
# ---------------------------------------------------------------------------

class NeverRng(random.Random):
    """Generator stołu, w którym żadna szansa się nie spełnia (np. MG nie pyta „jak go wykańczasz?”)."""

    def random(self):
        return 0.999


def spawn(game, key="goblin", count=1):
    game._pending_encounters = [(key, count)]
    game._scene_pending = [(key, count)]
    game.game_state.conversation_mode = ConversationMode.TURN_BASED
    game._start_encounter()


def test_in_combat_hp_comes_from_code_not_from_arbiter(make_game):
    llm = ScriptedLLM(intent={"type": "attack", "target": "Goblin"})  # arbiter twierdzi, że Arin traci 20 HP
    game = make_game(llm=llm)
    game.rng = ConstRng(1)  # same pudła
    spawn(game)
    game.process_player_action("Atakuję goblina", "Arin")
    assert player(game, "Arin").hp == 100
    assert game.metrics.attacks == 1 and game.metrics.hits == 0
    gm_prompt = next(p for p in llm.prompts if "Akcja gracza:" in p)
    assert "k20=1" in gm_prompt and "wiążący" in gm_prompt


def test_attack_on_ally_is_rejected_and_counted(make_game):
    game = make_game(llm=ScriptedLLM(hp_changes={}, intent={"type": "attack", "target": "Theron"}))
    spawn(game)
    game.process_player_action("Atakuję Therona", "Arin")
    assert game.metrics.pvp_blocked == 1 and player(game, "Theron").hp == 100


def test_using_an_item_the_player_does_not_have_is_flagged(make_game):
    game = make_game(llm=ScriptedLLM(hp_changes={}, intent={"type": "use_item", "item": "granat"}))
    game.process_player_action("Rzucam granat", "Arin")
    assert game.metrics.invalid_item_uses == 1 and "nie ma przedmiotu" in game.last_resolution.lines[0]


def test_encounter_ends_with_retreat_after_too_many_rounds_without_a_winner(make_game):
    game = make_game(llm=ScriptedLLM(hp_changes={}))
    game.rng = ConstRng(1)
    spawn(game)
    for _ in range(8):
        game.run_turn_based_round()
    assert game.game_state.conversation_mode == ConversationMode.FREE
    assert not game.game_state.active_npcs
    assert game.metrics.encounters_won == 0 and game._encounters_resolved == 1
    assert all(p.hp == 100 for p in game.game_state.players)


GOAL_TURN = 'MÓWIĘ: "Dość gadania."\nROBIĘ: rozbijam kamień szeptów\nPYTAM MG: -'


def test_session_is_won_when_all_encounters_are_cleared_and_long_journal_is_compressed(make_game):
    game = make_game(llm=ScriptedLLM(hp_changes={}, intent={"type": "attack", "target": ""}, player_turn=GOAL_TURN))
    game.rng = ConstRng(20)
    assert game.run_session(max_turns=40) == "victory"
    # Widmo w kamiennym kręgu (scena „spotkanie”) przepuszcza drużynę, która go nie prowokuje.
    assert game._encounters_resolved == len(game.scenario.encounters) == 5
    assert game.metrics.encounters_won == 4 and game.metrics.enemies_defeated == 6
    assert "Drużyna odchodzi bez walki: Widmo nie atakuje." in [
        m["content"] for m in game.message_history if m["type"] == "system"]
    assert game._goal_done and game.get_ending().endswith("sukcesem!")
    system = [m["content"] for m in game.message_history if m["type"] == "system"]
    assert "Cel osiągnięty: zniszczyć kamień szeptów." in system
    assert game.game_state.difficulty > 1.0  # gracze byli bez szwanku, więc trudność rośnie
    assert game.chronicle_rag.latest_summary() == "Streszczenie sesji."


def test_party_that_leaves_without_the_goal_ends_with_a_partial_success(make_game):
    game = make_game(llm=ScriptedLLM(hp_changes={}, intent={"type": "attack", "target": ""}))
    game.rng = ConstRng(20)
    assert game.run_session(max_turns=60) == "partial"     # wszyscy wrogowie pokonani, ale kamień ocalał
    assert game.metrics.encounters_won == 4 and not game._goal_done
    assert "Połowiczny sukces" in game.get_ending()
    epilogue = [p for p in game.game_master.llm.prompts if "Opowiedz epilog" in p] if hasattr(
        game.game_master, "llm") else []
    assert all("nie osiągnęła celu" in p for p in epilogue)


def test_session_ends_in_defeat_when_enemies_overpower_the_players(make_game):
    game = make_game(llm=ScriptedLLM(hp_changes={}), vibe="trudna")
    game.rng = ConstRng(20)  # wrogowie trafiają krytycznie, a gracze tylko się rozglądają
    assert game.run_session(max_turns=40) == "defeat"
    assert all(not p.active for p in game.game_state.players)
    assert "porażką" in game.get_ending() and game.metrics.enemy_hits > 0


def test_vibe_sets_start_difficulty_and_gm_profile(make_game):
    game = make_game(vibe="trudna")
    assert game.game_state.difficulty == 1.5
    assert "Surowe konsekwencje" in game.game_master.system_prompt


def test_scenario_secrets_reach_gm_only_outside_combat_and_never_public_state(make_game):
    llm = ScriptedLLM(hp_changes={})
    game = make_game(llm=llm, scenario="las_szeptow")
    game.run_free_conversation(max_exchanges=1)
    table_prompt = next(p for p in llm.prompts if "W tej rundzie gracze:" in p)
    assert "Tajne notatki" in table_prompt and "kamienia" in table_prompt
    game.process_player_action("Rozglądam się", "Arin")
    combat_prompt = next(p for p in llm.prompts if "Akcja gracza:" in p)
    assert "Tajne notatki" not in combat_prompt          # w walce GM zdradzał sekrety wprost
    assert "kamienia" not in str(game.game_state.get_public_state())
    assert game.scenario.name == "Las Szeptów"


def test_unknown_scenario_is_rejected(make_game):
    with pytest.raises(ValueError):
        make_game(scenario="nie_ma_takiego")


def test_player_history_has_whole_messages_and_respects_private_visibility(make_game):
    game = make_game()
    game.message_history = [
        {"speaker": "GM", "content": "Bardzo długie zdanie. " * 60, "visible_to": ["all"]},
        {"speaker": "Arin", "content": "Szepczę do ciebie.", "visible_to": ["Theron"]},
        {"speaker": "Theron", "content": "Słyszę.", "visible_to": ["all"]},
    ]
    assert game.get_visible_history("Theron", max_chars=100) == "Arin: Szepczę do ciebie.\nTheron: Słyszę."
    assert game.get_visible_history("Arin", max_chars=100) == "Theron: Słyszę."
    long_only = game.get_visible_history("Arin", max_chars=5000)
    assert long_only.endswith("Słyszę.") and "Bardzo długie zdanie." in long_only
    game.message_history = game.message_history[:1]
    cut = game.get_visible_history("Arin", max_chars=100)
    assert len(cut) <= 100 and cut.endswith(".")


def test_player_context_includes_chronicle_summary(make_game):
    game = make_game()
    for i in range(45):
        game.chronicle_rag.add_entry(f"wpis {i}")
    game._maybe_compress_journal()
    assert "Dotychczasowa fabuła: Streszczenie sesji." in game._situation_for("Arin", "start")


def test_session_is_recorded_as_events_and_html_report(make_game, tmp_path):
    from src.session import GameConsole, SessionLog, SessionRecorder

    recorder = SessionRecorder(tmp_path / "sessions", name="las_szeptow")
    game = make_game(llm=ScriptedLLM(hp_changes={}, intent={"type": "attack", "target": ""}, player_turn=GOAL_TURN),
                     log=SessionLog(GameConsole(fancy=False), recorder))
    game.rng = ConstRng(20)
    game.start_adventure()
    outcome = game.run_session(max_turns=40)
    report = game.log.finish(outcome)

    kinds = {e["type"] for e in recorder.events}
    assert {"header", "narration", "dialog", "action", "mechanics", "phase", "status", "system"} <= kinds
    assert recorder.meta["players"][0] == {"name": "Arin", "class": "złodziej",
                                           "traits": "cyniczny, chciwy, kąśliwy, nie ufa obcym"}
    # Spotkani NPC mówią w raporcie własnym głosem (Maru w chacie, Hask w wykrocie).
    assert {"Maru", "Hask"} <= {e.get("speaker") for e in recorder.events if e.get("npc")}
    html = report.read_text(encoding="utf-8")
    assert "Szeptucha Maru" in html
    # Każda wiadomość na szynie wskazuje zdarzenie w raporcie (tam trafiają ilustracje).
    by_id = {e["id"]: e for e in recorder.events}
    for message in game.message_history:
        assert by_id[message["event_id"]]["text"] == message["content"]
    html = report.read_text(encoding="utf-8")
    assert "Zwycięstwo" in html and "Mistrz Gry" in html and "roll hit" in html


# ---------------------------------------------------------------------------
# Rozmowa swobodna jak przy stole: gracze mówią, działają i pytają, GM odpowiada
# ---------------------------------------------------------------------------

PLAYER_TURN = 'MÓWIĘ: "Theronie, te światła nas wołają."\nROBIĘ: badam ślady przy drzewie\nPYTAM MG: Czyje to ślady?'


def test_gm_answers_the_table_after_each_round_with_questions_and_check_results(make_game):
    llm = ScriptedLLM(hp_changes={}, player_turn=PLAYER_TURN)
    game = make_game(llm=llm, scenario="las_szeptow")
    game.rng = ConstRng(15)
    game.run_free_conversation(max_exchanges=1)

    gm_prompt = next(p for p in llm.prompts if "W tej rundzie gracze:" in p)
    assert "pyta MG: Czyje to ślady?" in gm_prompt and "Wyniki rzutów" in gm_prompt
    assert "test (badam ślady przy drzewie)" in gm_prompt and "sukces" in gm_prompt
    assert "Goblin" in gm_prompt                      # GM zna nadchodzące zagrożenie i może je zapowiadać
    kinds = [m["type"] for m in game.message_history]
    assert kinds == ["dialog", "dialog", "narration"]
    assert game.message_history[-1]["content"] == "Mgła rzednie, a przy drzewie widać ślady."  # bez linii DALEJ
    assert game.game_state.conversation_mode == ConversationMode.FREE


def test_gm_starts_combat_only_after_the_party_had_time_to_talk(make_game):
    llm = ScriptedLLM(hp_changes={}, table_reply="Słychać kroki.\nDALEJ: STARCIE")
    game = make_game(llm=llm, scenario="las_szeptow")
    game._scene_min, game._scene_max = 2, 4                # scena trwa co najmniej dwie odpowiedzi MG
    game.run_free_conversation(max_exchanges=1)
    assert game.game_state.conversation_mode == ConversationMode.FREE   # pierwsza odpowiedź GM to za wcześnie
    game.run_free_conversation(max_exchanges=1)
    assert game.game_state.conversation_mode == ConversationMode.TURN_BASED
    assert [e.name for e in game.game_state.alive_enemies()] == ["Goblin 1", "Goblin 2"]
    arrival = next(p for p in llm.prompts if "Na scenę wkraczają dokładnie" in p)
    assert "Goblin 1, Goblin 2" in arrival             # GM opisuje dokładnie wrogów z systemu
    assert game.message_history[-1]["content"] == "Z zarośli wyskakują Goblin 1 i Goblin 2."


def test_threat_arrives_after_max_gm_beats_even_if_gm_keeps_talking(make_game):
    llm = ScriptedLLM(hp_changes={})
    game = make_game(llm=llm, scenario="las_szeptow")
    game.run_free_conversation(max_exchanges=3)
    assert game.game_state.conversation_mode == ConversationMode.TURN_BASED
    last_gm = [p for p in llm.prompts if "W tej rundzie gracze:" in p][-1]
    assert "zapowiedzią zbliżającego się zagrożenia" in last_gm


def test_players_know_their_companions_and_combat_status_does_not_sow_distrust(make_game):
    game = make_game()
    arin = game.players[0]
    assert "Twoja drużyna: Theron" in arin.system_prompt and "ufacie sobie" in arin.system_prompt
    status = game._player_status(player(game, "Arin"))
    assert "ramię w ramię z: Theron" in status and "nie wolno" not in status


def test_free_turn_parser_handles_markdown_missing_fields_and_plain_text():
    from src.agents.player_agent import parse_free_turn
    turn = parse_free_turn('**MÓWIĘ:** „Chodźmy.”\n**ROBIĘ:** -\n**PYTAM MG:** Co widać za mgłą?')
    assert (turn.speech, turn.deed, turn.question) == ("Chodźmy.", "", "Co widać za mgłą?")
    assert turn.as_message() == "„Chodźmy.” (pyta MG: Co widać za mgłą?)"
    assert parse_free_turn("Mowie: Hej\nRobie: nasłuchuję").deed == "nasłuchuję"
    assert parse_free_turn("Po prostu patrzę.").speech == "Po prostu patrzę."


def test_next_scene_tag_is_stripped_from_gm_narration():
    from src.agents.game_master_agent import split_next_scene
    assert split_next_scene("Cisza.\n**DALEJ: STARCIE**") == ("Cisza.", True)
    assert split_next_scene("Cisza.\nDALEJ: ROZMOWA") == ("Cisza.", False)
    assert split_next_scene("Bez znacznika.") == ("Bez znacznika.", False)


def test_inline_labels_are_split_out_of_the_speech():
    from src.agents.player_agent import parse_free_turn
    turn = parse_free_turn("MÓWIĘ: „Bądźmy ostrożni. ROBIĚ: Podchodzę do światła.”\nPYTAM MG: Co tam jest?")
    assert (turn.speech, turn.deed, turn.question) == ("Bądźmy ostrożni.", "Podchodzę do światła.", "Co tam jest?")


def test_gm_gets_a_plain_verdict_next_to_the_dice(make_game):
    from src.agents.game_master_agent import mechanics_verdict
    assert mechanics_verdict("Arin atakuje: Goblin 1: k20=18+3=21 vs AC 12 - trafienie, 8 obrażeń").startswith("AKCJA UDANA")
    assert mechanics_verdict("Theron atakuje: Goblin 1: k20=2+4=6 vs AC 12 - pudło.").startswith("AKCJA NIEUDANA")
    llm = ScriptedLLM(hp_changes={}, intent={"type": "attack", "target": "Goblin"})
    game = make_game(llm=llm)
    game.rng = ConstRng(20)
    game.table_rng = NeverRng()
    spawn(game)
    game.process_player_action("Atakuję goblina", "Arin")
    assert "W skrócie: AKCJA UDANA" in next(p for p in llm.prompts if "Akcja gracza:" in p)


def test_arbiter_cannot_take_items_away_during_combat(make_game):
    llm = ScriptedLLM(hp_changes={}, intent={"type": "defend"})
    real = llm.complete

    def arbiter_steals(prompt):
        if "jesteś arbitrem" in prompt.lower():
            return json.dumps({"Theron": {"hp_change": 0, "incapacitated": False, "items_gained": [],
                                          "items_lost": ["mikstura leczenia"]}})
        return real(prompt)

    llm.complete = arbiter_steals
    game = make_game(llm=llm)
    spawn(game)
    game.process_player_action("Bronię się", "Arin")
    assert "mikstura leczenia" in player(game, "Theron").inventory


def test_labels_with_odd_diacritics_are_recognised():
    from src.agents.player_agent import parse_free_turn
    turn = parse_free_turn('MÓWIĘ: „Bądźmy gotowi." ROBIĖ: Idę dalej.')   # "Ė" zamiast "Ę" (zdarza się w llama3)
    assert (turn.speech, turn.deed) == ("Bądźmy gotowi.", "Idę dalej.")


# ---------------------------------------------------------------------------
# Spójność narracji z mechaniką (wnioski z analizy pełnej sesji)
# ---------------------------------------------------------------------------

def test_verdicts_say_who_still_stands_and_enemy_misses_cannot_be_read_as_hits():
    from src.agents.game_master_agent import enemy_verdict, mechanics_verdict
    hit = mechanics_verdict("Theron atakuje: Widmo (miecz długi): k20=17+4=21 vs AC 14 - trafienie, "
                            "10 obrażeń (Widmo: HP 39 -> 29).")
    assert "Widmo jest ranny, ale ŻYJE" in hit and "29 HP" in hit and "Nie pisz, że zginął" in hit
    assert "pokonany" in mechanics_verdict("Theron atakuje: Widmo (miecz): k20=13+4=17 vs AC 14 - trafienie, "
                                           "12 obrażeń (Widmo: HP 8 -> 0). Widmo pada.")
    miss = enemy_verdict("Wilk atakuje: Theron: k20=9+4=13 vs AC 19 - pudło.")
    assert miss == "Wilk atakuje Theron i CHYBIA - Theron nie odnosi żadnej rany."
    crit = enemy_verdict("Wilk atakuje: Theron: k20=20+4=24 vs AC 15 - trafienie krytyczne, 20 obrażeń (HP 76 -> 56).")
    assert "TRAFIA bardzo mocno Theron" in crit and "ranny, przytomny" in crit
    assert mechanics_verdict("Arin przekazuje: sztylet -> Theron.").startswith("AKCJA UDANA - przedmiot zmienił")


def test_next_scene_tag_is_found_and_removed_also_inline():
    from src.agents.game_master_agent import split_next_scene
    text = "Szepty dobiegają z kamienia. Czy jest chroniony? DALEJ: ROZMOWA\n\nKoniec."
    assert split_next_scene(text) == ("Szepty dobiegają z kamienia. Czy jest chroniony?\n\nKoniec.", False)
    assert split_next_scene("Kroki się zbliżają. **DALEJ: STARCIE**") == ("Kroki się zbliżają.", True)


def test_combat_narration_gets_the_real_enemy_list_and_no_arbiter_call(make_game):
    llm = ScriptedLLM(intent={"type": "attack", "target": "Wilk"})
    game = make_game(llm=llm)
    game.rng = ConstRng(1)   # pudło - wilk wciąż stoi
    spawn(game, "wilk")
    game.process_player_action("Atakuję wilka", "Theron")
    gm_prompt = next(p for p in llm.prompts if "Akcja gracza:" in p)
    assert "TYLKO ci wrogowie: Wilk (walczy: kły i pazury" in gm_prompt
    assert not any("jesteś arbitrem" in p.lower() for p in llm.prompts)   # w walce stan liczy tylko kod


def test_gm_is_told_when_the_fight_is_over_and_actions_without_mechanics_change_nothing(make_game):
    llm = ScriptedLLM(hp_changes={}, intent={"type": "other"})
    game = make_game(llm=llm)
    spawn(game)
    game.game_state.active_npcs[0].active = False   # ostatni goblin padł
    game.process_player_action("Rozglądam się po polanie", "Arin")
    gm_prompt = next(p for p in llm.prompts if "Akcja gracza:" in p)
    assert "nie ma już żadnych wrogów" in gm_prompt and "nie wprowadzaj nowych wrogów" in gm_prompt.lower()
    assert "BRAK SKUTKU MECHANICZNEGO" in gm_prompt


def test_retreat_is_announced_to_everyone_and_reaches_the_next_free_conversation(make_game):
    llm = ScriptedLLM(hp_changes={})
    game = make_game(llm=llm, scenario="las_szeptow")
    game.rng = ConstRng(1)
    spawn(game, "wilk")
    for _ in range(8):
        game.run_turn_based_round()
    assert any("Wilk ucieka" in m["content"] for m in game.message_history if m["type"] == "system")
    game.run_free_conversation(max_exchanges=1)
    table_prompt = [p for p in llm.prompts if "W tej rundzie gracze:" in p][-1]
    assert "Jak skończyło się ostatnie starcie (wiążące): Wilk ucieka" in table_prompt


def test_ending_does_not_claim_every_enemy_was_defeated_after_a_retreat(make_game):
    game = make_game()
    game.metrics.encounters_won, game._encounters_resolved = 2, 3
    game.is_victory = lambda: True
    assert "część wrogów uciekła" in game.get_ending()


def test_gm_repeating_itself_gets_a_retry_and_repeated_sentences_are_dropped():
    from src.agents.game_master_agent import GameMasterAgent
    from src.agents.text_utils import drop_repeated_sentences

    first = "Theron widzi, że szkielet jest chroniony przed goblinami, ale nie wie, czy jest chroniony przed wrogiem."
    replies = iter([first + "\nDALEJ: ROZMOWA", first + "\nDALEJ: ROZMOWA",
                    "Mgła gęstnieje, a spod korzeni dobiega cichy szept.\nDALEJ: ROZMOWA"])
    prompts = []

    class Llm:
        def complete(self, prompt):
            prompts.append(prompt)
            return next(replies)

    gm = GameMasterAgent(Llm())
    gm.respond_to_table(turns="- Arin: hej", history="")
    reply, _ = gm.respond_to_table(turns="- Arin: hej", history="")
    assert reply.startswith("Mgła gęstnieje") and "poprzednia wersja" in prompts[-1]
    assert gm.stats["repeat_retries"] == 1
    doubled = f"{first}\n\nArin patrzy w las.\n\n{first}"
    assert drop_repeated_sentences(doubled).count("szkielet") == 1


def test_player_label_with_broken_character_and_repeated_question_retry():
    from src.agents.player_agent import PlayerAgent, parse_free_turn
    turn = parse_free_turn("MÓWIĘ: Uważaj.\nROBI�ę: szukam śladów\nPYTAM MG: Co to?")
    assert turn.deed == "szukam śladów"

    answers = iter(["MÓWIĘ: Chodźmy.\nROBIĘ: -\nPYTAM MG: Czy szkielet jest chroniony przed wrogiem?",
                    "MÓWIĘ: Zostańmy.\nROBIĘ: -\nPYTAM MG: Skąd dochodzą szepty?"])

    class Llm:
        def complete(self, prompt):
            return next(answers)

    agent = PlayerAgent(Llm(), {"name": "Theron", "class": "wojownik"}, companions=["Arin"])
    result = agent.take_free_turn("…", others=["„Musimy iść.” (pyta MG: Czy szkielet jest chroniony przed wrogiem?)"])
    assert result.question == "Skąd dochodzą szepty?" and agent.repeat_retries == 1
    assert "nigdy nie piszesz o Theron w trzeciej osobie" in agent.system_prompt


def test_gm_answer_in_a_foreign_language_or_echoing_the_prompt_is_fixed():
    from src.agents.game_master_agent import GameMasterAgent
    from src.agents.text_utils import wrong_language
    assert wrong_language("Arin 深吸了一口气 i patrzy w las.")
    assert wrong_language("Theron's attack was swift and deadly, ending the life of the goblin with a single strike.")
    assert not wrong_language("Theron uderza mieczem, a goblin cofa się z jękiem w stronę drzew.")

    replies = iter(["Arin patrzy na Goblina 1. 他举起火把。", "Arin unosi pochodnię, a gobliny mrużą oczy.\n"
                    "W skrócie: TEST NIEUDANY - nic nie zyskuje.\nArin: sprawdzenie k20=7+1=8 vs DC 15 - porażka."])

    class Llm:
        def complete(self, prompt):
            return next(replies)

    gm = GameMasterAgent(Llm())
    text = gm.react_to_player_action("Unoszę pochodnię", "stan", mechanics="Arin: sprawdzenie k20=7+1=8 vs DC 15 - porażka.")
    assert text == "Arin unosi pochodnię, a gobliny mrużą oczy."
    assert gm.stats["language_retries"] == 1 and gm.stats["prompt_echo_stripped"] == 1


def test_intro_names_the_party_and_keeps_secrets(make_game):
    llm = ScriptedLLM()
    game = make_game(llm=llm, scenario="las_szeptow")
    game.start_adventure()
    intro_prompt = next(p for p in llm.prompts if "Sytuacja:" in p)
    assert "Drużyna graczy: Arin (złodziej, mężczyzna), Theron (wojownik, mężczyzna)" in intro_prompt
    assert "Tajne notatki" not in intro_prompt
    # Płeć bohaterów jest też w prompcie systemowym GM (qwen pisał o Theronie "jej miecz").
    assert "Theron (wojownik, mężczyzna)" in game.game_master.system_prompt
    assert game.game_master.system_prompt.count("Drużyna graczy:") == 1


def test_four_player_party_gets_own_models_and_weapons(make_game):
    from src.game_state.mechanics import pick_weapon

    gm_llm, base = ScriptedLLM(), ScriptedLLM()
    own = [ScriptedLLM() for _ in range(4)]
    game = make_game(llm=base, gm_llm=gm_llm, num_players=4, player_llms=own, scenario="las_szeptow")
    assert [p.name for p in game.game_state.players] == ["Arin", "Theron", "Lyra", "Brom"]
    assert [p.llm for p in game.players] == own and game.game_master.llm is gm_llm
    assert "Lyra (łowczyni, kobieta)" in game.game_master.system_prompt
    assert pick_weapon(player(game, "Lyra").inventory)[0] == "łuk"
    assert pick_weapon(player(game, "Brom").inventory)[0] == "maczuga"


def test_model_artifacts_are_stripped():
    from src.agents.text_utils import strip_artifacts
    leaked = "Theron nadal stoi.endsWith\nuser\nTo dobrze, ale mogę prosić o więcej szczegółów?"
    assert strip_artifacts(leaked) == "Theron nadal stoi"
    assert strip_artifacts("Patrzę, czy nie lepiej się z.ToShorty wycofać.") == "Patrzę, czy nie lepiej się z wycofać."
    assert strip_artifacts("Może być kryj<tag>obem. Pod🤔 zacząłem szukać.") == "Może być kryjobem. Pod zacząłem szukać."
    assert strip_artifacts("Goblin pada. Potem user nic nie mówi.") == "Goblin pada. Potem user nic nie mówi."


def test_attack_option_names_enemies_and_repeated_defence_is_nudged(make_game):
    game = make_game()
    spawn(game, "goblin", 2)
    option = game._attack_option()
    assert "Goblin 1" in option and "Goblin 2" in option and "nigdy na towarzysza" in option
    arin = game.game_state.players[0]
    assert "sama obrona" not in game._player_status(arin)
    game.action_log += [{"player": "Arin", "kind": "defend"}, {"player": "Theron", "kind": "attack"},
                        {"player": "Arin", "kind": "defend"}]
    assert "sama obrona nie pokona wroga" in game._player_status(arin)


# ---------------------------------------------------------------------------
# Postacie niezależne (NPC) w rozmowie swobodnej

class NpcLLM(ScriptedLLM):
    """Atrapa, w której NPC odpowiada z imieniem i cudzysłowem (tak robią małe modele)."""

    def complete(self, prompt):
        if "Grasz postać niezależną" in prompt:
            self.prompts.append(prompt)
            return 'Maru: "Czego tu, żelazne głupki? Las was słyszy."'
        return super().complete(prompt)


def test_npc_waits_in_her_scene_speaks_in_character_and_leaves_when_patience_runs_out(make_game):
    llm = NpcLLM(hp_changes={}, player_turn='MÓWIĘ: "Maru, gadaj, co wiesz."\nROBIĘ: -\nPYTAM MG: -')
    game = make_game(llm=llm, scenario="las_szeptow")
    game.run_free_conversation(max_exchanges=1)
    assert game.present_npc is None                      # na skraju lasu nikogo nie ma
    game._scene_pending = []                             # gobliny ominięte - drużyna idzie do chaty
    game._advance_scene()

    assert game.scene.title == "Chata zielarki"
    assert game.present_npc.name == "Szeptucha Maru" and game.metrics.npcs_met == 1
    assert any("Drużyna dociera do nowego miejsca: Chata zielarki" in p for p in llm.prompts)
    game._npc_patience = 1
    game.run_free_conversation(max_exchanges=1)          # zagadnięta Maru odpowiada w środku rundy

    npc_lines = [m for m in game.message_history if m.get("npc")]
    assert [m["speaker"] for m in npc_lines][:2] == ["Maru", "Maru"]   # zaczepka i odpowiedź drużynie
    assert npc_lines[0]["content"] == "„Czego tu, żelazne głupki? Las was słyszy.”"
    npc_prompt = next(p for p in llm.prompts if "Grasz postać niezależną" in p)
    assert "zgryźliwa" in npc_prompt and "Sekret (nigdy nie zdradzaj" in npc_prompt
    player_prompt = next(p for p in llm.prompts if "MÓWIĘ:" in p and "Obok was stoi" in p)
    assert "Szeptucha Maru" in player_prompt and "zwróć się wprost do postaci obok (Maru)" in player_prompt
    table_prompt = [p for p in llm.prompts if "W tej rundzie gracze:" in p][-1]
    assert "Maru (postać niezależna)" in table_prompt and "nie mów za nią" in table_prompt
    assert not game.game_state.alive_enemies()

    # Cierpliwość się skończyła - Maru odchodzi sama, a w scenie zostaje tylko drużyna.
    assert game.present_npc is None and game._gone_npcs == ["Maru"]
    assert all(n.name != "Szeptucha Maru" for n in game.game_state.active_npcs)
    system = [m["content"] for m in game.message_history if m["type"] == "system"]
    assert any(line.startswith("Maru ") for line in system)


def test_npc_steps_away_when_combat_starts(make_game):
    game = make_game(llm=NpcLLM(hp_changes={}), scenario="ruiny_elderath")
    game.run_free_conversation(max_exchanges=1)            # Ilsa czeka przy bramie, od początku przygody
    assert game.present_npc.short_name == "Ilsa"
    game._pending_encounters = game._pending_encounters[:]
    game._scene_pending = [("szkielet", 2)]
    game._start_encounter()
    assert game.metrics.npcs_met == 1 and game.present_npc is None
    system = [m["content"] for m in game.message_history if m["type"] == "system"]
    assert "Ilsa cofa się i znika, zanim dojdzie do walki." in system
    assert [e.name for e in game.game_state.alive_enemies()] == ["Szkielet 1", "Szkielet 2"]


def test_npc_who_left_is_marked_absent_for_players_and_gm(make_game):
    llm = NpcLLM(hp_changes={})
    game = make_game(llm=llm, scenario="ruiny_elderath")
    game.run_free_conversation(max_exchanges=1)
    game._npc_leaves("Ilsa odchodzi swoją drogą.")
    assert game._gone_npcs == ["Ilsa"]
    game.run_free_conversation(max_exchanges=1)
    player_prompt = [p for p in llm.prompts if "MÓWIĘ:" in p][-1]
    assert "Nie ma już z wami: Ilsa" in player_prompt
    table_prompt = [p for p in llm.prompts if "W tej rundzie gracze:" in p][-1]
    assert "już odeszły i nie ma ich w scenie: Ilsa" in table_prompt


def test_gm_secret_notes_follow_the_encounters_already_met(make_game):
    game = make_game(scenario="las_szeptow")
    start = game._secret_notes()
    assert "kamienia ukrytego" in start and "Goblini" not in start and "Troll" not in start
    game._pending_encounters.pop(0)                        # gobliny już na scenie
    assert "Goblini są sługami" in game._secret_notes() and "Troll" not in game._secret_notes()
    game._pending_encounters = []
    assert "Troll Leśny" in game._secret_notes()


def test_winning_enemy_does_not_retreat_after_the_round_limit(make_game):
    game = make_game(llm=ScriptedLLM(hp_changes={}))
    game.rng = ConstRng(1)
    spawn(game, "troll")
    for player in game.game_state.players:
        player.hp = 10                                     # drużyna ledwo stoi, troll jest cały
    for _ in range(9):
        game.run_turn_based_round()
    assert game.game_state.alive_enemies() and game._encounters_resolved == 0
    troll = game.game_state.alive_enemies()[0]
    troll.hp = 1                                           # teraz przegrywa - wycofuje się
    game.run_turn_based_round()
    assert not game.game_state.active_npcs and game._encounters_resolved == 1


# ---------------------------------------------------------------------------
# Spontaniczny stół, sceny i finał (wnioski z analizy naturalności sesji)
# ---------------------------------------------------------------------------

def test_scenario_scenes_are_parsed_with_clues_avoidance_npcs_and_final_goal():
    from src.game_state.scenario import load_scenario, matches_avoid, matches_goal
    forest = load_scenario("las_szeptow")
    assert [s.kind for s in forest.scenes][:2] == ["eksploracja", "spotkanie"]
    assert forest.encounters == [("goblin", 2), ("wilk", 1), ("szkielet", 2), ("widmo", 1), ("troll", 1)]
    assert forest.npcs == [(1, "Szeptucha Maru"), (3, "Hask")]
    edge, finale = forest.scenes[0], forest.goal_scene
    assert edge.clues and matches_avoid(edge, "skradam się bokiem") and not matches_avoid(edge, "idę prosto")
    assert finale.kind == "finał" and finale.goal_dc == 14
    assert matches_goal(finale, "Rozbijam kamień toporem") and not matches_goal(finale, "Rozbijam trolla")


def test_table_rounds_vary_in_size_and_speaking_order(make_game):
    sizes, orders = set(), set()
    for seed in range(8):
        game = make_game(llm=ScriptedLLM(hp_changes={}), spontaneous=True, seed=seed)
        game._scene_pending = []                            # bez zagrożenia - sama rozmowa
        game._scene_max = 10
        game.run_free_conversation(max_exchanges=1)
        speakers = [m["speaker"] for m in game.message_history if m["type"] == "dialog"]
        sizes.add(len(speakers))
        orders.add(tuple(speakers))
    assert len(sizes) >= 2 and len(orders) >= 3              # raz jedna kwestia, raz kilka; różni mówcy


def test_sneaking_past_the_threat_avoids_the_fight(make_game):
    llm = ScriptedLLM(hp_changes={}, player_turn='MÓWIĘ: "Cicho."\nROBIĘ: skradam się bokiem między drzewami\nPYTAM MG: -')
    game = make_game(llm=llm, scenario="las_szeptow")
    game.rng = ConstRng(20)
    game.run_free_conversation(max_exchanges=1)
    assert game.game_state.conversation_mode == ConversationMode.FREE and not game.game_state.alive_enemies()
    assert game._avoided == ["Goblin"] and game._encounters_resolved == 1
    assert ("goblin", 2) not in game._pending_encounters
    system = [m["content"] for m in game.message_history if m["type"] == "system"]
    assert "Drużyna omija zagrożenie: Goblin. Do walki nie dochodzi." in system


def test_botched_sneaking_or_an_attack_provokes_the_fight_at_once(make_game):
    for deed in ("skradam się bokiem", "atakuję goblina z zaskoczenia"):
        llm = ScriptedLLM(hp_changes={}, player_turn=f'MÓWIĘ: "Teraz."\nROBIĘ: {deed}\nPYTAM MG: -')
        game = make_game(llm=llm, scenario="las_szeptow")
        game.rng = ConstRng(1)
        game._scene_min, game._scene_max = 3, 5              # MG nie zamierzał jeszcze zaczynać walki
        game.run_free_conversation(max_exchanges=1)
        assert game.game_state.conversation_mode == ConversationMode.TURN_BASED, deed
        assert [e.name for e in game.game_state.alive_enemies()] == ["Goblin 1", "Goblin 2"]


def test_gm_asks_how_the_killing_blow_lands_and_the_player_describes_it(make_game):
    llm = ScriptedLLM(hp_changes={}, intent={"type": "attack", "target": "Goblin"})
    game = make_game(llm=llm)
    game.rng = ConstRng(20)
    game.table_rng = StableTable(chance=0.0)                  # każda szansa się spełnia
    spawn(game)
    game.run_turn_based_round()
    finisher = [m for m in game.log.recorder.events if m.get("finisher")] if getattr(game.log, "recorder", None) \
        else [m for m in game.message_history if m["type"] == "action"]
    assert any(q in m["content"].lower() for q in ("wykańczasz", "jak to robisz", "jak kończysz")
               for m in game.message_history if m["type"] == "narration")
    assert finisher and any("Twój cios właśnie powala Goblin" in p for p in llm.prompts)
    assert not any("Akcja gracza:" in p for p in llm.prompts)  # opis należy do gracza, nie do MG


def test_combat_order_follows_initiative_and_a_fallen_ally_gets_a_reaction(make_game):
    llm = ScriptedLLM(hp_changes={}, intent={"type": "defend"})
    game = make_game(llm=llm)
    game.rng = ConstRng(20)
    spawn(game, "troll")
    assert sorted(game._initiative) == ["Arin", "Theron"]
    theron = player(game, "Theron")
    theron.hp = 1
    arin = player(game, "Arin")
    arin.hp = 100
    game.run_turn_based_round()
    if not theron.active:
        reaction = [m for m in game.message_history if m["type"] == "dialog"]
        assert reaction and any("pada nieprzytomny" in p for p in llm.prompts)
        assert game._recently_downed == ["Theron"]
        assert game._combat_focus(game.players[0]).startswith("Theron leży nieprzytomny")


def test_heavy_fight_is_followed_by_a_rest_that_revives_the_fallen(make_game):
    game = make_game(llm=ScriptedLLM(hp_changes={}), scenario="las_szeptow")
    game.rng = ConstRng(5)
    spawn(game, count=2)
    player(game, "Theron").hp, player(game, "Theron").active = 0, False
    for goblin in game.game_state.alive_enemies():
        goblin.hp, goblin.active = 0, False
    game._maybe_leave_turn_based()
    assert game.scenes[1].kind == "odpoczynek"
    game._scene_beats = game._scene_max
    game._advance_scene()
    assert game.scene.title == "Postój" and player(game, "Theron").active and player(game, "Theron").hp == 15
    assert "Postój: chwila oddechu i opatrunki - Theron odzyskuje przytomność." in [
        m["content"] for m in game.message_history if m["type"] == "system"]


def test_gm_answers_some_questions_at_once_and_gives_the_spotlight_to_the_quiet_one(make_game):
    llm = ScriptedLLM(hp_changes={}, player_turn=PLAYER_TURN)
    game = make_game(llm=llm, scenario="las_szeptow")
    game.table_rng = StableTable(chance=0.0)
    game._scene_pending, game._scene_max = [], 5
    game.run_free_conversation(max_exchanges=1)
    assert any("pyta Cię właśnie: „Czyje to ślady?”" in p for p in llm.prompts)
    table_prompt = next(p for p in llm.prompts if "W tej rundzie gracze:" in p)
    assert "Mistrz Gry (odpowiada" in table_prompt and "oddaj tej postaci głos" in table_prompt


def test_naturalness_metrics_count_rounds_reactions_and_table_talk():
    from src.orchestrator.naturalness import naturalness_metrics
    events = [
        {"type": "header", "players": [{"name": "Arin"}, {"name": "Theron"}]},
        {"type": "phase", "phase": "free"},
        {"type": "dialog", "speaker": "Arin", "speech": "Co to?", "question": "Co to za ślady?"},
        {"type": "dialog", "speaker": "Arin", "speech": "Theron, chodź."},
        {"type": "dialog", "speaker": "Theron", "speech": "Gram dalej", "ooc": True},
        {"type": "narration", "speaker": "GM", "text": "Ślady prowadzą do chaty."},
        {"type": "phase", "phase": "combat"},
        {"type": "system", "text": "Theron jest nieprzytomny"},
        {"type": "dialog", "speaker": "Arin", "text": "„Theron!”", "speech": "Theron!", "reaction": True},
    ]
    m = naturalness_metrics(events)
    assert m["rounds_total"] == 2 and m["combat_round_share"] == 0.5
    assert m["table_talk_lines"] == 1 and m["downed_events"] == 1 and m["downed_reaction_share"] == 1.0


def test_sneaky_characters_sometimes_try_to_avoid_the_threat_and_fighters_rarely(make_game):
    game = make_game(llm=ScriptedLLM(hp_changes={}), scenario="las_szeptow")
    arin, theron = game.players
    key, text = game._pick_intent(arin, slot=1, replying_to="")
    assert key == "ominięcie"                                 # złodziej: największa waga, gdy czai się zagrożenie
    assert "czai się Goblin" in text and "skradanie" in text and "„" in text
    assert game._pick_intent(theron, slot=1, replying_to="")[0] != "ominięcie"
    game._scene_pending = []                                  # bez zagrożenia nie ma czego omijać
    assert game._pick_intent(arin, slot=1, replying_to="")[0] != "ominięcie"

    counts = Counter()
    for seed in range(40):
        game = make_game(llm=ScriptedLLM(hp_changes={}), scenario="las_szeptow", spontaneous=True, seed=seed)
        for agent in game.players:
            counts[agent.persona["name"]] += game._pick_intent(agent, slot=1, replying_to="")[0] == "ominięcie"
    assert counts["Arin"] > counts["Theron"] and 0 < counts["Arin"] < 40


def test_ambush_is_not_mistaken_for_sneaking_past_and_bribes_are_recognised():
    from src.game_state.scenario import load_scenario, matches_avoid
    from src.game_state.combat import heuristic_intent
    forest = load_scenario("las_szeptow")
    jar = next(s for s in forest.scenes if s.title == "Wilczy jar")
    assert heuristic_intent("zakradam się i atakuję wilka").kind == "attack"
    assert matches_avoid(jar, "rzucam mu kawał suszonego mięsa") and matches_avoid(jar, "przemykam po cichu dnem jaru")
    assert not matches_avoid(jar, "rzucam się na wilka")


def test_enemy_hp_follows_party_size():
    from src.game_state.mechanics import create_enemies, party_hp_factor
    assert party_hp_factor(4) == 1.0 and party_hp_factor(2) == 0.6
    assert create_enemies("troll", 1, party_size=2)[0].max_hp == 36
    assert create_enemies("troll", 1)[0].max_hp == 60


def test_bloodied_goblin_may_surrender_and_mindless_enemies_never_break(make_game):
    from src.game_state.combat import morale_check
    game = make_game(llm=ScriptedLLM(hp_changes={}))
    spawn(game, "goblin", 2)
    spawn_more = game.game_state.alive_enemies()
    spawn_more[0].hp = 3                                       # stracił ponad połowę HP
    checked = set()
    lines = morale_check(game.game_state, ConstRng(2), checked, ally_fell=False)
    assert lines == ["Morale: Goblin 1 k20=2 vs 12 - poddał się."] and spawn_more[0].status == "poddał się"
    assert morale_check(game.game_state, ConstRng(2), checked, ally_fell=False) == []   # Goblin 2 jest cały
    assert "Goblin 2 k20=8 vs 12 - uciekł" in morale_check(game.game_state, ConstRng(8), checked, ally_fell=True)[0]
    assert morale_check(game.game_state, ConstRng(20), checked, ally_fell=True) == []

    game = make_game(llm=ScriptedLLM(hp_changes={}))
    spawn(game, "szkielet", 1)
    game.game_state.alive_enemies()[0].hp = 1
    assert morale_check(game.game_state, ConstRng(1), set(), ally_fell=True) == []


def test_broken_enemies_end_the_fight_and_are_reported(make_game):
    game = make_game(llm=ScriptedLLM(hp_changes={}, intent={"type": "defend"}))
    game.rng = ConstRng(2)
    spawn(game, "goblin", 1)
    game.game_state.alive_enemies()[0].hp = 2
    game.run_turn_based_round()
    assert game.game_state.conversation_mode == ConversationMode.FREE and game.metrics.encounters_won == 1
    system = [m["content"] for m in game.message_history if m["type"] == "system"]
    assert "Goblin rzuca broń i pada na kolana - poddaje się." in system
    assert any("Poddali się: Goblin" in line for line in system)


def test_enemies_in_an_encounter_scene_let_a_polite_party_go(make_game):
    game = make_game(llm=NpcLLM(hp_changes={}), scenario="ruiny_elderath")
    camp = next(i for i, s in enumerate(game.scenes) if s.title == "Obóz Szarego Kruka")
    game._set_scene(camp)
    game.run_free_conversation(max_exchanges=game._scene_max)
    assert game.game_state.conversation_mode == ConversationMode.FREE and not game.game_state.alive_enemies()
    system = [m["content"] for m in game.message_history if m["type"] == "system"]
    assert "Drużyna odchodzi bez walki: Bandyta nie atakuje." in system
    table_prompt = next(p for p in game.game_master.llm.prompts if "W tej rundzie gracze:" in p)
    assert "na razie nie atakuje" in table_prompt


def test_table_talk_drops_broken_repeated_and_in_character_lines():
    from src.agents.player_agent import bad_table_talk
    party = ["Arin", "Theron"]
    assert not bad_table_talk("Serio, znowu jedynka?", party, [])
    assert not bad_table_talk("Theron, serio? Znowu ty?", party, [])
    assert bad_table_talk("Proszę o chwilę, zanim() wyznaczimy.Niech.Wszyscy.pod}", party, [])
    assert bad_table_talk("Arina wzdycha głęboko i wzrusza ramionami.", party, [])
    assert bad_table_talk("Mówię mu: „Chodźmy”.", party, [])
    assert bad_table_talk("Proszę o chwilę, aby omówiliśmy strategię.", party,
                          ["Proszę o chwilę, aby omówić strategię."])


def test_table_talk_topics_rotate_and_failed_lines_are_skipped(make_game):
    llm = ScriptedLLM(hp_changes={})
    game = make_game(llm=llm)
    game.table_rng = StableTable(chance=0.0)
    for _ in range(5):
        game._maybe_table_talk(TableRound(), turn=1)
    asked = [p for p in llm.prompts if "Rzuć JEDNĄ krótką kwestię poza grą" in p]
    from src.agents.player_agent import TABLE_TALK_TRIGGERS
    assert all(any(t in p for p in asked) for t in TABLE_TALK_TRIGGERS.values())   # każdy temat raz
    lines = [m for m in game.message_history if m.get("ooc")]
    assert len(lines) == 1          # „Rozglądam się po okolicy.” pada raz - powtórki odpadają


def test_free_goal_gets_a_direct_question_and_the_first_speaker_goes_for_it(make_game):
    llm = ScriptedLLM(hp_changes={})
    game = make_game(llm=llm, scenario="las_szeptow")
    finale = next(i for i, s in enumerate(game.scenes) if s.goal)
    game._set_scene(finale)
    game._scene_pending = []                                 # troll uciekł - kamień nikt nie broni
    game._scene_max = 5
    key, text = game._pick_intent(game.players[1], slot=0, replying_to="")
    assert key == "cel_sceny" and "zrób to TERAZ" in text and "zniszczyć kamień szeptów" in text
    game.run_free_conversation(max_exchanges=1)
    gm = [m["content"] for m in game.message_history if m["type"] == "narration"][-1]
    assert "zniszczyć kamień szeptów" in gm and gm.endswith("?")


def test_epilogue_written_as_a_script_is_retried_and_cut_to_narration(make_game):
    script = "Las ucichł na dobre, a szepty zgasły. Theron: Widzisz to? Arin: Daj spokój. GM: Co robicie?"

    class EpilogueLLM(ScriptedLLM):
        def complete(self, prompt):
            if "Opowiedz epilog" in prompt:
                self.prompts.append(prompt)
                if "poprzednia wersja była scenką" in prompt:
                    return ("Kamień szeptów pękł, a las ucichł na dobre. Theron i Arin wrócili do wioski, "
                            "gdzie przez wiele lat opowiadano o ich wyprawie.")
                return script
            return super().complete(prompt)

    llm = EpilogueLLM(hp_changes={})
    game = make_game(llm=llm)
    text = game.game_master.narrate_epilogue("Las", "zniszczyć kamień", "", "Cel osiągnięty.", "")
    assert text.startswith("Kamień szeptów pękł") and len([p for p in llm.prompts if "Opowiedz epilog" in p]) == 2

    class StubbornLLM(EpilogueLLM):
        def complete(self, prompt):
            return script if "Opowiedz epilog" in prompt else super().complete(prompt)

    game = make_game(llm=StubbornLLM(hp_changes={}))
    assert game.game_master.narrate_epilogue("Las", "cel", "", "fakty", "") == ""   # za krótka narracja - pomijamy


def test_gm_is_warned_about_phrases_repeated_three_times(make_game):
    game = make_game()
    game.game_master.narrations = ["Wilk z trudem wstaje.", "Theron z trudem łapie oddech.", "Goblin z trudem stoi."]
    assert "„z trudem”" in game.game_master.overused_note()


def test_failed_goal_attempt_gives_the_party_another_try(make_game):
    llm = ScriptedLLM(hp_changes={}, player_turn=GOAL_TURN)
    game = make_game(llm=llm, scenario="las_szeptow")
    finale = next(i for i, s in enumerate(game.scenes) if s.goal)
    game._set_scene(finale)
    game._scene_pending = []
    game._scene_min = game._scene_max = 1                   # bez nowej zasady drużyna odeszłaby po tej rundzie
    game.rng = ConstRng(2)                                   # pierwsza próba się nie udaje
    game.run_free_conversation(max_exchanges=1)
    assert game._goal_attempts >= 1 and not game._adventure_over and not game._goal_done
    game.rng = ConstRng(20)
    game.run_free_conversation(max_exchanges=1)
    assert game._goal_done and game.outcome() == "victory"


def test_table_talk_with_a_copied_opening_is_dropped():
    from src.agents.player_agent import bad_table_talk
    assert bad_table_talk("Serio, znowu taka wysoka liczba?", ["Arin"], ["Serio, znowu jedynka?"])
