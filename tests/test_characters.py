"""Charaktery postaci: zwięzłość wypowiedzi graczy, profile NPC i ich miejsce w scenariuszach."""
import random

from src.agents.player_agent import LENGTH_HINTS, PlayerAgent, clip_action
from src.agents.text_utils import clip_words
from src.game_state.npcs import find_profile, load_npc_profiles, parse_npc_profiles
from src.game_state.party import PLAYER_PRESETS
from src.game_state.scenario import load_scenario, parse_scenario
from src.orchestrator.transcript_metrics import spoken_words, transcript_metrics


def test_clip_words_keeps_whole_sentences_or_cuts_at_a_comma():
    text = "Theron, widzę tam cień. Może to być tylko wiatr, ale nie możemy ryzykować. Co myślisz?"
    assert clip_words(text, 8) == "Theron, widzę tam cień."
    assert clip_words(text, 40) == text
    long_one = "Podchodzę nieznacznie bliżej drzew, starając się utrzymać ukrytą pozycję i obserwując mgłę."
    assert clip_words(long_one, 8) == "Podchodzę nieznacznie bliżej drzew…"
    assert len(clip_words("a b c d e f g h i j k l", 5).split()) == 5


def test_combat_action_is_clipped_but_keeps_the_declaration():
    text = ("Wpatruję się w Goblina 1, nie pozwalając sobie na lęk. Nadeszła pora, aby ta gra była moim "
            "ostatnim aktem. Sztyletem celuję w jego gardło i czuję, jak drży mi ręka.\n\nAKCJA: Atakuję Goblina 1.")
    clipped = clip_action(text)
    assert clipped.endswith("AKCJA: Atakuję Goblina 1.")
    assert len(clipped.split("\n\n")[0].split()) <= 20
    assert clip_action("Giń!\nAKCJA: Atakuję Wilka") == "Giń!\n\nAKCJA: Atakuję Wilka"


class LongWindedLLM:
    def __init__(self):
        self.prompts = []

    def complete(self, prompt):
        self.prompts.append(prompt)
        return ("MÓWIĘ: Theronie, widzę tam cień i myślę, że musimy być bardzo ostrożni, bo ta mgła na pewno "
                "skrywa coś groźnego, co może nas zaatakować w każdej chwili. Co o tym sądzisz?\n"
                "ROBIĘ: Podchodzę nieznacznie bliżej drzew, starając się utrzymać ukrytą pozycję i obserwując mgłę.\n"
                "PYTAM MG: -")


def test_free_turn_length_follows_the_drawn_hint_and_persona_voice():
    arin = next(p["persona"] for p in PLAYER_PRESETS if p["persona"]["name"] == "Arin")
    for seed in range(6):
        llm = LongWindedLLM()
        agent = PlayerAgent(llm, arin, companions=["Theron"], rng=random.Random(seed))
        turn = agent.take_free_turn("GM: Mgła gęstnieje.")
        hint, limit = next((h, n) for h, n in LENGTH_HINTS if h in llm.prompts[0])
        assert len(turn.speech.split()) <= limit
        assert len(turn.deed.split()) <= 12 and turn.question == ""
    prompt = llm.prompts[0]
    assert "klnie pod nosem" in prompt and "Wada:" in prompt          # charakter z persony
    assert "nie zaczynaj od imienia towarzysza" in prompt and "zareaguj na to, co właśnie padło" in prompt
    assert "ufacie sobie" in agent.system_prompt and "że zawsze się zgadzacie" in agent.system_prompt


def test_terse_persona_draws_short_lines_more_often():
    lyra = next(p["persona"] for p in PLAYER_PRESETS if p["persona"]["name"] == "Lyra")
    brom = next(p["persona"] for p in PLAYER_PRESETS if p["persona"]["name"] == "Brom")

    def short_share(persona):
        agent = PlayerAgent(LongWindedLLM(), persona, rng=random.Random(1))
        return sum(agent._pick_length() == LENGTH_HINTS[0] for _ in range(400)) / 400

    assert short_share(lyra) > 0.6 > short_share(brom)


def test_every_player_persona_has_voice_flaw_and_verbosity():
    for preset in PLAYER_PRESETS:
        persona = preset["persona"]
        assert persona["voice"] and persona["flaw"] and persona["sample"]
        assert persona["verbosity"] in {"małomówny", "zwięzły", "gadatliwy"}


def test_npc_profiles_are_parsed_with_character_and_secrets():
    profiles = load_npc_profiles()
    maru = find_profile("Maru", profiles)
    assert maru.name == "Szeptucha Maru" and maru.short_name == "Maru" and maru.role == "Zielarka z Lasu Szeptów"
    assert maru.disposition == "nieufny" and "zgryźliwa" in maru.character and maru.secret
    assert "Sekret (nigdy nie zdradzaj go wprost)" in maru.card()
    assert find_profile("Grisk Jednooki", profiles).disposition == "wrogi"
    assert find_profile("Nieznajomy", profiles).name == "Nieznajomy"

    custom = parse_npc_profiles("# NPC\n\n## Ola – Przewoźniczka\nWozi ludzi przez rzekę.\n- Mówi: szybko\n- Ulubione: ryby\n")
    assert custom[0].description == "Wozi ludzi przez rzekę." and custom[0].voice == "szybko"
    assert custom[0].extra == {"Ulubione": "ryby"}


def test_scenarios_place_npcs_between_encounters():
    assert load_scenario("las_szeptow").npcs == [(1, "Szeptucha Maru"), (3, "Hask")]
    assert load_scenario("ruiny_elderath").npcs == [(0, "Ilsa"), (1, "Grisk Jednooki")]
    text = "# X\n\n## Postacie niezależne\n- po 2. starciu: B\n- na początku: A\n- coś innego\n"
    assert parse_scenario("x", text).npcs == [(0, "A"), (2, "B")]


def test_brevity_metrics_count_only_spoken_words_and_skip_npcs():
    assert spoken_words("„Giń, psie!” (robi: tnę go przez łeb) (pyta MG: Czy pada?)") == 2
    assert spoken_words("Tnę go!\n\nAKCJA: Atakuję Goblina 1.") == 2
    history = [
        {"speaker": "Arin", "type": "dialog", "content": "„Giń!”"},
        {"speaker": "Theron", "type": "dialog", "content": "„Za mną, wszyscy, i nie oglądajcie się za siebie ani razu.”"},
        {"speaker": "Maru", "type": "dialog", "content": "„Czego?”", "npc": True},
    ]
    metrics = transcript_metrics(history, [])
    assert metrics["player_messages"] == 2 and metrics["npc_messages"] == 1
    assert metrics["player_words_median"] == 6.0 and metrics["player_short_share"] == 0.5


class AlwaysAsksLLM:
    def __init__(self):
        self.calls = 0

    def complete(self, prompt):
        self.calls += 1
        return f"MÓWIĘ: Dalej.\nROBIĘ: -\nPYTAM MG: Co widać za zakrętem numer {self.calls}?"


def test_player_asks_the_gm_only_in_some_turns():
    agent = PlayerAgent(AlwaysAsksLLM(), PLAYER_PRESETS[0]["persona"], rng=random.Random(3))
    turns = [agent.take_free_turn("GM: Mgła.") for _ in range(60)]
    assert turns[0].question                                  # w pierwszej turze pytać wolno zawsze
    asked = sum(bool(t.question) for t in turns[1:]) / 59
    assert 0.15 < asked < 0.55                                # model pytał w każdej turze, gdy tylko mógł


def test_gm_narration_is_clipped_to_whole_sentences():
    from src.agents.game_master_agent import MAX_TABLE_NARRATION_WORDS, GameMasterAgent

    sentence = "Mgła gęstnieje między kolumnami, a z ciemności dobiega cichy, urywany szept zmarłych elfów."

    class Llm:
        def complete(self, prompt):
            return " ".join([
                sentence,
                "Arin czuje na karku chłodny powiew, choć wokół nie ma ani jednego otwartego okna.",
                "Pod stopami Therona chrzęszczą odłamki starej porcelany z herbem dawnego rodu.",
                "Gdzieś w głębi krypty metal uderza o kamień rytmicznie, jakby ktoś kuł żelazo.",
                "Na posągu bogini ktoś wyrył świeży znak kruka, którego krawędzie wciąż są ostre.",
                "Księżyc chowa się za chmurą i plac pogrąża się w gęstym, lepkim mroku.",
                "Z pękniętej studni unosi się zapach siarki i zgniłych liści, coraz mocniejszy.",
                "Przy murze leży porzucony plecak z pustą manierką i podartą mapą ruin.",
            ]) + "\nDALEJ: STARCIE"

    gm = GameMasterAgent(Llm())
    reply, wants_combat = gm.respond_to_table(turns="- Arin: hej", history="")
    assert wants_combat and len(reply.split()) <= MAX_TABLE_NARRATION_WORDS and reply.endswith(".")
    assert gm.stats["narration_clipped"] == 1


def test_template_leftovers_and_own_name_are_removed_from_player_lines():
    from src.agents.player_agent import parse_free_turn
    turn = parse_free_turn("MÓWIĘ: Słabe szepty. AKCJA: Rzucam liść.\nROBIĘ: Ruszam się niespokojnie. ->\nPYTAM MG: -")
    assert turn.speech == "Słabe szepty." and turn.deed == "Ruszam się niespokojnie."

    class Llm:
        def __init__(self, answers):
            self.answers = iter(answers)

        def complete(self, prompt):
            return next(self.answers)

    theron = PLAYER_PRESETS[1]["persona"]
    agent = PlayerAgent(Llm(["Theron: Idź do diabła, Arinie.\nAKCJA: Atakuję Goblina 1",
                             "Theron: Idź do diabła, Arinie!\nAKCJA: Atakuję Goblina 1",
                             "Giń, pokrako!\nAKCJA: Atakuję Goblina 1"]), theron, rng=random.Random(0))
    assert agent.decide_action("walka").startswith("Idź do diabła, Arinie.")
    assert agent.decide_action("walka").startswith("Giń, pokrako!")   # ta sama zaczepka - druga próba
    assert agent.repeat_retries == 1


def test_gm_does_not_quote_the_table_back():
    from src.agents.text_utils import drop_table_echo
    table = ("- Arin: „Maru, twoje szepty to co innego niż trącenie” (robi: wpatruję się w Maru)\n"
             "- Maru (postać niezależna): „Kolejni z żelazem w łapach. Czego?”")
    gm = ('Maru marszczy brwi. Arin: "Maru, twoje szepty to co innego niż trącenie" (robi: wpatruję się w Maru) '
          'Ona mruczy: „Kolejni z żelazem w łapach. Czego?” Z lasu dobiega trzask gałęzi.')
    assert drop_table_echo(gm, table) == "Maru marszczy brwi. Z lasu dobiega trzask gałęzi."
    assert drop_table_echo("Cisza.", "- Arin: „hej”") == "Cisza."


def test_npc_that_repeats_a_players_line_gets_another_try():
    from src.agents.game_master_agent import GameMasterAgent
    from src.game_state.npcs import NpcProfile

    answers = iter(["Słabe szepty, słabe ataki. Czego?", "*spluwa* Srebro na stół albo wynocha z mojego lasu."])

    class Llm:
        def complete(self, prompt):
            return next(answers)

    gm = GameMasterAgent(Llm())
    line = gm.play_npc(NpcProfile(name="Szeptucha Maru"), table="- Theron: „Słabe szepty, słabe ataki.”")
    assert line.startswith("*spluwa* Srebro") and gm.stats["npc_repeat_retries"] == 1


def test_gm_does_not_put_words_in_the_heroes_mouths():
    from src.agents.game_master_agent import GameMasterAgent
    from src.agents.text_utils import drop_lines_for

    text = ("Arin dostrzega cień. Theron, z niepokojem, odpowiada: „Może się odezwać? Czy to bezpieczne?” "
            "Z lasu dobiega trzask. „Widzę szepty”, powiedział Theron. Arin kiwa głową.")
    assert drop_lines_for(text, ["Arin", "Theron"]) == "Arin dostrzega cień. Z lasu dobiega trzask. Arin kiwa głową."
    assert drop_lines_for("Szept niesie się: „Wracajcie”.", ["Arin"]) == "Szept niesie się: „Wracajcie”."

    class Llm:
        def complete(self, prompt):
            return ("Maru mruży oczy. Szeptucha syczy: „Srebro albo nic.” Arin pyta: „A ile?” "
                    "Gdzieś pęka gałąź.\nDALEJ: ROZMOWA")

    gm = GameMasterAgent(Llm())
    gm.set_party("Arin (złodziej, mężczyzna), Theron (wojownik, mężczyzna)")
    reply, _ = gm.respond_to_table(turns="- Arin: „Czego chcesz?”", history="", npc="Szeptucha Maru – Zielarka")
    assert reply == "Maru mruży oczy. Gdzieś pęka gałąź."


def test_party_can_be_random_named_or_default():
    import pytest
    from src.game_state.party import select_party

    names = lambda party: [p["persona"]["name"] for p in party]   # noqa: E731
    assert names(select_party(2)) == ["Arin", "Theron"]
    assert names(select_party(3, names=["brom", "Lyra"])) == ["Brom", "Lyra"]
    drawn = {tuple(names(select_party(3, rng=random.Random(seed)))) for seed in range(30)}
    assert len(drawn) > 1 and all(len(set(d)) == 3 for d in drawn)
    order = ["Arin", "Theron", "Lyra", "Brom"]
    assert all(list(d) == sorted(d, key=order.index) for d in drawn)   # kolejność tur jak na liście
    assert names(select_party(3, rng=random.Random(5))) == names(select_party(3, rng=random.Random(5)))
    with pytest.raises(ValueError):
        select_party(1, names=["Gandalf"])


def test_orchestrator_uses_the_chosen_party():
    from src.game_state.party import select_party
    from src.orchestrator.game_orchestrator import GameOrchestrator

    party = select_party(3, names=["Theron", "Lyra", "Brom"])
    game = GameOrchestrator.__new__(GameOrchestrator)
    game.players, game.game_state, game._seed = [], type("S", (), {"players": []})(), 1
    game._initialize_players(LongWindedLLM(), 3, party=party)
    assert [p.persona["name"] for p in game.players] == ["Theron", "Lyra", "Brom"]
    assert game.players[0].companions == ["Lyra", "Brom"]


def test_gm_label_lines_and_dangling_speech_tags_are_removed():
    from src.agents.text_utils import drop_dangling_tags, drop_lines_for

    text = ("Maru: „Znam wasze myśli.” Theron: Przygotowuję się do obrony, mierząc ją wzrokiem. "
            "Arin: Obserwuję bransoletkę. Las cichnie.")
    assert drop_lines_for(text, ["Arin", "Theron", "Maru"]) == "Las cichnie."
    shouted = 'ARIN: "Tak, widzę to. Co z tobą?" THERON: "Spójrz tam!" Lyra opuszcza łuk.'
    assert drop_lines_for(shouted, ["Arin", "Theron", "Lyra"]) == "Lyra opuszcza łuk."
    assert drop_lines_for("Ślad prowadzi dalej: w stronę drzewa.", ["Arin"]) == "Ślad prowadzi dalej: w stronę drzewa."

    left = ("Lyra przysunęła się bliżej. zauważyła Lyra. Arin skupił się na śladzie. dodał, przeszukując okolicę. "
            "Theron zacisnął pięści. powtórzyła, starając się utrzymać spokój.")
    assert drop_dangling_tags(left) == "Lyra przysunęła się bliżej. Arin skupił się na śladzie. Theron zacisnął pięści."
    assert drop_dangling_tags("Wilk pyta o drogę. Mówi, że las cichnie.") == "Wilk pyta o drogę. Mówi, że las cichnie."


class QueueLLM:
    def __init__(self, answers):
        self.answers = iter(answers)
        self.prompts = []

    def complete(self, prompt):
        self.prompts.append(prompt)
        return next(self.answers)


def test_combat_line_copied_from_a_companion_or_with_own_name_gets_another_try():
    theron = PLAYER_PRESETS[1]["persona"]
    llm = QueueLLM(["Theron, twoja chwila głupstwa. Złap to, jak rybak rybę.\nAKCJA: Atakuję Trolla",
                    "Rąbię go przez kolano!\nAKCJA: Atakuję Trolla"])
    agent = PlayerAgent(llm, theron, rng=random.Random(0))
    action = agent.decide_action("walka", recent=["Theron, twoja chwila głupstwa. Złap to, jak rybak chwyta rybę."])
    assert action.startswith("Rąbię go przez kolano!") and agent.repeat_retries == 1
    assert "Ostatnio przy stole padło" in llm.prompts[0]
    assert "nie wymieniaj swojego imienia" in llm.prompts[1] and "Twoją albo towarzysza" in llm.prompts[1]


def test_same_opening_as_recent_lines_gets_another_try_and_self_address_is_cut():
    brom = PLAYER_PRESETS[3]["persona"]
    llm = QueueLLM(["Znowu krwawi? Mówiłem, żebyś uważał.\nAKCJA: Atakuję Widmo",
                    "Bromie, giń, zjawo!\nAKCJA: Atakuję Widmo"])
    agent = PlayerAgent(llm, brom, rng=random.Random(0))
    action = agent.decide_action("walka", recent=["Znowu krwawi, Arinie? Trzymaj się z dala."])
    assert 'zaczynała się tak samo jak niedawne kwestie drużyny ("znowu krwawi' in llm.prompts[1]
    assert action.startswith("Giń, zjawo!")        # po drugiej próbie zwrot do siebie po prostu znika


def test_free_turn_does_not_address_npcs_who_left():
    lyra = PLAYER_PRESETS[2]["persona"]
    llm = QueueLLM(["MÓWIĘ: Więc teraz co, Hasku?\nROBIĘ: -\nPYTAM MG: -",
                    "MÓWIĘ: Ślady. Świeże.\nROBIĘ: Klękam przy tropie.\nPYTAM MG: -"])
    agent = PlayerAgent(llm, lyra, rng=random.Random(0))
    turn = agent.take_free_turn("GM: Hask odszedł.", absent=["Hask"])
    assert turn.speech == "Ślady. Świeże." and "Hask już odeszli" in llm.prompts[1]


def test_npc_tells_what_it_knows_only_when_the_party_pays_or_passes_a_test():
    from src.agents.game_master_agent import GameMasterAgent

    maru = find_profile("Szeptucha Maru", load_npc_profiles())
    assert maru.knows and maru.knows in maru.card() and maru.knows not in maru.card(reveal=False)
    assert "nic nie zdradzasz" in maru.card(reveal=False)

    llm = QueueLLM(["Czego tu?", "Za srebro powiem więcej."])
    gm = GameMasterAgent(llm)
    gm.play_npc(maru, opening=True, reveal=True)          # zaczepka nigdy nie zdradza wiedzy
    gm.play_npc(maru, table="- Arin: „Masz tu złoto.”", reveal=True)
    assert maru.knows not in llm.prompts[0] and maru.knows in llm.prompts[1]


def test_model_loop_abort_is_retried_and_then_skipped_instead_of_crashing():
    from src.agents.text_utils import safe_complete

    class ResponseError(Exception):
        status_code = 500

    class Looping:
        def __init__(self, fail_times):
            self.fail_times, self.prompts = fail_times, []

        def complete(self, prompt):
            self.prompts.append(prompt)
            if len(self.prompts) <= self.fail_times:
                raise ResponseError("prediction aborted, token repeat limit reached")
            return "Idę dalej."

    once = Looping(1)
    assert safe_complete(once, "Co robisz?") == "Idę dalej." and "bez powtarzania" in once.prompts[1]
    assert safe_complete(Looping(5), "Co robisz?") == ""

    class Refused:
        def complete(self, prompt):
            raise ConnectionError("Ollama nie działa")

    try:
        safe_complete(Refused(), "x")
        raise AssertionError("brak połączenia ma przerwać grę")
    except ConnectionError:
        pass
