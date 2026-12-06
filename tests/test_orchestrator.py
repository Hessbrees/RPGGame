import json

import pytest
from helpers import ConstRng
from llama_index.core.embeddings import MockEmbedding

from src.game_state.game_state import ConversationMode
from src.orchestrator.game_orchestrator import MAX_FREE_BEATS, TURN_ROUNDS_BEFORE_FREE, GameOrchestrator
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


@pytest.fixture
def make_game(tmp_path, monkeypatch):
    monkeypatch.setenv("CHROMA_DB_PATH", str(tmp_path / "chroma"))
    chronicle_dir = tmp_path / "chronicle"
    chronicle_dir.mkdir()
    (chronicle_dir / "journal.json").write_text("[]", encoding="utf-8")
    monkeypatch.setattr(ChronicleRAG, "JOURNAL_FILE", str(chronicle_dir / "journal.json"))
    monkeypatch.setattr(ChronicleRAG, "DATA_DIR", str(chronicle_dir))
    monkeypatch.setattr(BaseRAG, "query", lambda self, question: "Zasada: akcje bojowe rozstrzyga rzut k20.")

    def build(**kwargs):
        kwargs.setdefault("llm", ScriptedLLM())
        return GameOrchestrator(embed_model=MockEmbedding(embed_dim=8), **kwargs)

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

def spawn(game, key="goblin", count=1):
    game._pending_encounters = [(key, count)]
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


def test_session_is_won_when_all_encounters_are_cleared_and_long_journal_is_compressed(make_game):
    game = make_game(llm=ScriptedLLM(hp_changes={}, intent={"type": "attack", "target": ""}))
    game.rng = ConstRng(20)
    assert game.run_session(max_turns=40) == "victory"
    assert game.metrics.encounters_won == 3 and game.metrics.enemies_defeated == 4
    assert game.get_ending().endswith("sukcesem!")
    assert game.game_state.difficulty > 1.0  # gracze byli bez szwanku, więc trudność rośnie
    assert game.chronicle_rag.latest_summary() == "Streszczenie sesji."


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


def test_scenario_secrets_reach_gm_but_not_public_state(make_game):
    llm = ScriptedLLM()
    game = make_game(llm=llm, scenario="las_szeptow")
    game.process_player_action("Rozglądam się", "Arin")
    gm_prompt = next(p for p in llm.prompts if "Akcja gracza:" in p)
    assert "Tajne notatki" in gm_prompt and "kamienia" in gm_prompt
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
    game = make_game(llm=ScriptedLLM(hp_changes={}, intent={"type": "attack", "target": ""}),
                     log=SessionLog(GameConsole(fancy=False), recorder))
    game.rng = ConstRng(20)
    game.start_adventure()
    outcome = game.run_session(max_turns=40)
    report = game.log.finish(outcome)

    kinds = {e["type"] for e in recorder.events}
    assert {"header", "narration", "dialog", "action", "mechanics", "phase", "status", "system"} <= kinds
    assert recorder.meta["players"][0] == {"name": "Arin", "class": "złodziej", "traits": "przebiegły, skryty, nie ufa obcym"}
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
    game.run_free_conversation(max_exchanges=MAX_FREE_BEATS)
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
