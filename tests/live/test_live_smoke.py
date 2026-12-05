import pytest

from src.agents.game_master_agent import GameMasterAgent
from src.agents.player_agent import PlayerAgent
from src.game_state.combat import INTENT_KINDS
from src.game_state.mechanics import create_enemies
from src.orchestrator.transcript_metrics import english_word_ratio

pytestmark = pytest.mark.live


def test_every_rag_answers(orchestrator):
    for context, question in [
        ("lore", "Opowiedz o Królestwie Arendor"),
        ("rules", "Jak działa atak w walce?"),
        ("npc", "Kim jest Thalion?"),
        ("combat", "Ile HP ma goblin?"),
    ]:
        assert orchestrator.query(question, context=context).strip(), context


def test_game_master_narrates_in_polish(llm):
    gm = GameMasterAgent(llm=llm)
    text = gm.narrate("Gracze stoją przed wejściem do ciemnej jaskini", "Las Szeptów, noc")
    assert text.strip() and english_word_ratio(text) < 0.1


def test_player_agent_decides(llm):
    persona = {"name": "Arin", "class": "złodziej", "traits": "przebiegły", "backstory": "uliczny złodziej"}
    action = PlayerAgent(llm=llm, persona=persona).decide_action("Stoisz przed zamkniętymi drzwiami.")
    assert action.strip()


def test_action_classifier_returns_a_known_kind(orchestrator):
    state = orchestrator.game_state
    for enemy in create_enemies("goblin", 1):
        state.add_npc(enemy)
    intent = orchestrator.game_master.interpret_action("Atakuję goblina sztyletem", state.players[0], state)
    assert intent.kind in INTENT_KINDS


def test_short_session_runs_to_the_end(orchestrator):
    orchestrator.start_adventure()
    outcome = orchestrator.run_session(max_turns=4)
    assert outcome in {"victory", "defeat", "limit"}
    assert all(0 <= p.hp <= 100 for p in orchestrator.game_state.players)
    assert orchestrator.message_history
