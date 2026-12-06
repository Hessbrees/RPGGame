import json
from types import SimpleNamespace

from PIL import Image

from src.image_gen import ImageGenConfig, IllustrationPipeline
from src.image_gen.evaluation import _as_tensor, paired_difference, summarize
from src.image_gen.gallery import Gallery, ImageRecord
from src.image_gen.prompt_builder import CLIP_MAX_TOKENS, PromptBuilder
from src.image_gen.scene_director import SceneDirector, SceneSpec

NAMES = ["Arin", "Theron"]


def test_scene_director_parses_json_and_keeps_only_known_characters():
    raw = 'Oto scena: {"location": "ruined tower", "characters_present": ["arin", "Goblin"], ' \
          '"action": "Arin climbs", "mood": "tense", "importance": 9}'
    spec = SceneDirector.parse(raw, NAMES)
    assert spec.location == "ruined tower"
    assert spec.characters_present == ["Arin"]
    assert spec.importance == 5


def test_scene_director_falls_back_on_garbage():
    spec = SceneDirector.parse("nie json", NAMES)
    assert spec.importance == 3 and spec.characters_present == []


def test_prompt_always_ends_with_style_even_when_scene_is_too_long():
    from src.image_gen.prompt_builder import plain_prompt
    builder = PromptBuilder(use_triggers=True)
    scene = SceneSpec(action=" ".join(["word"] * 200), characters_present=["Arin"], location="misty forest")
    prompt, negative = builder.build(scene)
    assert prompt.endswith("highly detailed")
    # Za długa akcja jest skracana, a postać i miejsce zostają.
    assert prompt.startswith("(a human adventurer:1.1)") and "hooded cloak" in prompt and "misty forest" in prompt
    assert builder._count(plain_prompt(prompt)) <= CLIP_MAX_TOKENS + 2
    assert negative


def test_trigger_only_when_enabled():
    scene = SceneSpec(action="a knight")
    assert "rpgstyle" in PromptBuilder(use_triggers=True).build(scene)[0]
    assert "rpgstyle" not in PromptBuilder(use_triggers=False).build(scene)[0]


def test_character_sheets_and_hp_modifier():
    scene = SceneSpec(action="fight", characters_present=["Arin"])
    state = SimpleNamespace(name="Arin", persona={"class": "złodziej"}, hp=20)
    prompt = PromptBuilder().build(scene, [state])[0]
    assert "hooded cloak" in prompt and "bloodied" in prompt
    assert "hooded cloak" not in PromptBuilder(use_character_sheets=False).build(scene, [state])[0]


def test_build_raw_keeps_style_and_truncates_text():
    prompt, _ = PromptBuilder(use_triggers=False).build_raw("Dwaj śmiałkowie " * 100)
    assert prompt.endswith("highly detailed") and "rpgstyle" not in prompt


def test_summarize_and_paired_difference():
    assert summarize([])["n"] == 0
    stats = summarize([1.0, 1.0, 1.0])
    assert stats["mean"] == 1.0 and stats["ci95"] == [1.0, 1.0]

    positive = paired_difference([2.0, 3.0, 2.5, 3.5], [1.0, 1.5, 1.0, 2.0])
    assert positive["significant"] and positive["mean"] > 0
    mixed = paired_difference([1.0, 2.0, 1.0, 2.0], [2.0, 1.0, 2.0, 1.0])
    assert not mixed["significant"]


def test_gallery_html_is_self_contained(tmp_path):
    gallery = Gallery(str(tmp_path))
    record = ImageRecord(index=0, turn=1, prompt="a <knight>", negative_prompt="", seed=7, model_id="m",
                         scene={"importance": 4, "source_text": "Arin łaźcą"})
    gallery.save(Image.new("RGB", (8, 8), "red"), record)
    page = gallery.build_html().read_text(encoding="utf-8")
    assert "data:image/png;base64," in page and ".png'" not in page
    assert "a &lt;knight&gt;" in page and "seed 7" in page


def test_gallery_html_without_images_still_valid(tmp_path):
    assert "Brak obrazów" in Gallery(str(tmp_path)).build_html().read_text(encoding="utf-8")


def test_as_tensor_supports_both_transformers_outputs():
    tensor_like = SimpleNamespace(norm=lambda: 1)
    assert _as_tensor(tensor_like) is tensor_like
    wrapped = SimpleNamespace(pooler_output="features")
    assert _as_tensor(wrapped) == "features"


# ---------------------------------------------------------------------------
# IllustrationPipeline z atrapą generatora (bez GPU i bez pobierania modeli)
# ---------------------------------------------------------------------------

class DirectorLLM:
    def __init__(self, importance):
        self.importance = importance

    def complete(self, prompt):
        return json.dumps({"location": "forest", "action": "a fight", "importance": self.importance})


def make_pipeline(tmp_path, monkeypatch, importance=5, **config_overrides):
    config = ImageGenConfig(mode="deferred", output_dir=str(tmp_path), unload_ollama=False, lora_paths=[],
                            **{"candidates": 1, **config_overrides})
    pipeline = IllustrationPipeline(DirectorLLM(importance), config)
    pipeline._tokenizer_ready = True
    monkeypatch.setattr(pipeline.generator, "generate",
                        lambda prompt, negative_prompt="", seed=None, **kw: Image.new("RGB", (8, 8), "blue"))
    return pipeline


STATE = SimpleNamespace(players=[SimpleNamespace(name="Arin", persona={}, hp=100)])


def narration(turn):
    return {"type": "narration", "turn": turn, "speaker": "GM", "content": "Walka w lesie."}


def test_pipeline_always_illustrates_opening_and_filters_unimportant_scenes(tmp_path, monkeypatch):
    pipeline = make_pipeline(tmp_path, monkeypatch, importance=1)
    pipeline.on_event(narration(0), STATE, ["GM: start"])
    pipeline.on_event(narration(2), STATE, ["GM: nuda"])
    assert len(pipeline.queue) == 1
    assert pipeline.close() is not None and len(pipeline.gallery) == 1


def test_pipeline_respects_turn_gap_and_image_limit(tmp_path, monkeypatch):
    pipeline = make_pipeline(tmp_path, monkeypatch, max_images=2)
    pipeline.on_event(narration(1), STATE, [])
    pipeline.on_event(narration(1), STATE, [])  # ta sama tura - za mały odstęp
    pipeline.on_event(narration(2), STATE, [])
    pipeline.on_event(narration(3), STATE, [])  # limit obrazów
    assert len(pipeline.queue) == 2


def test_pipeline_queries_lore_lazily_only_after_cheap_filters(tmp_path, monkeypatch):
    pipeline = make_pipeline(tmp_path, monkeypatch, max_images=1)
    calls = []

    def lore():
        calls.append(1)
        return "lore"

    pipeline.on_event(narration(1), STATE, [], lore)
    pipeline.on_event(narration(2), STATE, [], lore)  # limit osiągnięty - zapytanie RAG się nie wykona
    assert len(calls) == 1


# ---------------------------------------------------------------------------
# Zgodność ilustracji z historią
# ---------------------------------------------------------------------------

def test_director_output_is_cleaned_mood_list_and_enemy_names():
    raw = json.dumps({"location": "forest", "characters_present": ["Arin", "Theron"],
                      "action": "Arin attacks the werewolf with a dagger", "mood": ["tense", "agitated"]})

    class Llm:
        def __init__(self):
            self.prompt = ""

        def complete(self, prompt):
            self.prompt = prompt
            return raw

    llm = Llm()
    spec = SceneDirector(llm).analyze(["GM: wcześniej", "GM: Arin atakuje wilka"], NAMES,
                                      character_info="Arin (złodziej; items: sztylet)",
                                      enemies=[("wilk", "huge grey wolf with bared fangs")])
    assert spec.mood == "tense, agitated"
    assert spec.action == "Arin attacks the wolf with a dagger"
    assert spec.characters_present == ["Arin"]               # Theron nic nie robi w tej chwili
    assert spec.enemies == ["huge grey wolf with bared fangs"]
    assert "MOMENT TO ILLUSTRATE:\nGM: Arin atakuje wilka" in llm.prompt and "items: sztylet" in llm.prompt


def test_director_answer_in_polish_is_asked_again_in_english():
    from src.image_gen.scene_director import is_polish
    polish = json.dumps({"location": "ścieżka w lesie", "action": "Arin i Theron ostrożnie się poruszają przez mgłę"})
    english = json.dumps({"location": "misty forest edge", "action": "Arin and Theron walk through the fog"})
    answers = iter([polish, english])

    class Llm:
        def complete(self, prompt):
            return next(answers)

    spec = SceneDirector(Llm()).analyze(["GM: Arin i Theron wchodzą do lasu"], NAMES)
    assert spec.action == "Arin and Theron walk through the fog" and spec.location == "misty forest edge"
    assert is_polish("Arin i Theron ostrożnie się poruszają") and not is_polish("Arin and Theron in a misty forest")

    stubborn = SceneDirector(SimpleNamespace(complete=lambda prompt: polish)).analyze(["GM: wstęp"], NAMES)
    assert stubborn.action == "" and stubborn.location == "dark forest"


def test_two_characters_use_compact_sheets_so_enemy_and_place_fit_in_clip_budget():
    from src.image_gen.pipeline import IllustrationPipeline as Pipeline
    scene = SceneSpec(action="the party fights", characters_present=["Arin", "Theron"],
                      enemies=["two small green-skinned goblins with pointed ears and rusty knives"],
                      location="misty forest glade", mood="tense", enemy_groups=[("goblin", 2)])
    prompt, negative = PromptBuilder(use_triggers=False).build(scene)
    assert prompt.startswith("(two human adventurers facing two goblins, wide shot:1.1)")
    assert "(two small green-skinned goblins" in prompt and "misty forest glade" in prompt
    assert "shield" not in prompt and "twin daggers" not in prompt
    assert "orc army" in negative
    state = SimpleNamespace(active_npcs=[SimpleNamespace(kind="goblin", hostile=True)] * 2)
    assert Pipeline._enemies(state) == [("goblin", "two small green-skinned goblins with pointed ears and rusty knives")]


def test_images_are_paced_over_the_planned_session_and_enemy_arrivals_have_priority(tmp_path, monkeypatch):
    pipeline = make_pipeline(tmp_path, monkeypatch, max_images=8, planned_turns=40)   # 2 w rezerwie
    for turn in range(0, 10, 2):
        pipeline.on_event(narration(turn), STATE, [])
    assert len(pipeline.queue) == 2           # w 1/4 sesji co najwyżej ~1/4 zwykłego budżetu
    arrival = {**narration(10), "priority": True}
    pipeline.on_event(arrival, STATE, [])
    assert len(pipeline.queue) == 3           # pojawienie się wrogów omija tempo i odstęp tur


def test_character_weapons_follow_inventory_and_long_actions_are_shortened():
    from src.image_gen.scene_director import fix_character_weapons, shorten_action
    weapons = {"Arin": "dagger", "Theron": "longsword"}
    assert fix_character_weapons("arin draws his sword , preparing", weapons) == "arin draws his dagger , preparing"
    assert fix_character_weapons("Arin attacks goblin 1 with his sztylet", weapons).endswith("with his dagger")
    assert fix_character_weapons("theron dodges the goblin's knife", weapons) == "theron dodges the goblin's knife"
    assert len(shorten_action(" ".join(["w"] * 40)).split()) == 22
    state = SimpleNamespace(players=[SimpleNamespace(name="Arin", inventory=["sztylet", "pochodnia"]),
                                     SimpleNamespace(name="Theron", inventory=["miecz długi"])])
    assert IllustrationPipeline._weapons(state) == weapons


# ---------------------------------------------------------------------------
# Postacie w kadrze: liczba, wagi, miejsce i wybór najlepszego wariantu
# ---------------------------------------------------------------------------

def test_composition_header_and_weighted_segments():
    from src.image_gen.prompt_builder import composition_header, plain_prompt, weighted_segments
    assert composition_header(2, [("goblin", 2)]) == "two human adventurers facing two goblins, wide shot"
    assert composition_header(1, [("wilk", 1), ("troll", 1)]) == "a human adventurer facing a wolf and a troll, wide shot"
    assert composition_header(2, []) == "two human adventurers side by side, wide shot"
    assert weighted_segments("a, (b c:1.2), d") == [("a, ", 1.0), ("b c", 1.2), (", d", 1.0)]
    assert plain_prompt("(x:1.1), y") == "x, y"


def test_wounds_are_short_and_do_not_push_location_out_of_the_prompt():
    from src.image_gen.prompt_builder import plain_prompt
    players = [SimpleNamespace(name=n, persona={}, hp=5) for n in NAMES]
    scene = SceneSpec(action="Arin dodges the skeleton's sword while Theron stands firm and parries a heavy blow",
                      characters_present=NAMES, enemies=["two undead skeleton warriors with notched swords"],
                      enemy_groups=[("szkielet", 2)], location="dark misty forest at night", mood="tense")
    prompt = PromptBuilder(use_triggers=False).build(scene, players)[0]
    assert "dark misty forest at night" in prompt and prompt.count("bloodied") == 2
    assert "exhausted" not in prompt
    assert PromptBuilder()._count(plain_prompt(prompt)) <= CLIP_MAX_TOKENS + 2


def test_director_fixes_pronouns_weapons_places_and_demotes_item_handover():
    from src.image_gen.scene_director import anchor_location, fix_pronouns
    setting = "dark misty forest at night, black tree trunks"
    weapons = {"Arin": "dagger", "Theron": "longsword"}
    genders = {"Arin": "mężczyzna", "Theron": "mężczyzna"}

    def run(answer):
        llm = SimpleNamespace(complete=lambda prompt: json.dumps(answer))
        return SceneDirector(llm).analyze(["GM: walka"], NAMES, weapons=weapons, genders=genders, setting=setting)

    spec = run({"location": "Dark alley under moonlight", "action": "Arin dodges, her sword missing the skeleton",
                "importance": 5, "time_of_day": "dawn", "lighting": "dappled sunlight"})
    assert spec.action == "Arin dodges, his dagger missing the skeleton"
    assert spec.location == setting and spec.time_of_day == "" and spec.lighting == ""
    assert spec.importance == 5

    spec = run({"location": "misty forest glade", "action": "Arin hands Theron a healing potion", "importance": 5,
                "lighting": "torchlight"})
    assert spec.importance == 2 and spec.location == "misty forest glade, night" and spec.lighting == "torchlight"

    assert anchor_location("Dark ruins of Elderath", setting) == setting
    assert anchor_location("dark forest tunnel", setting) == setting
    assert fix_pronouns("she strikes her foe", {"Arin": "kobieta"}) == "she strikes her foe"
    assert fix_pronouns("the wraith grabs her", genders) == "the wraith grabs him"


def test_pipeline_draws_whole_party_with_counts_and_keeps_best_candidate(tmp_path, monkeypatch):
    pipeline = make_pipeline(tmp_path, monkeypatch, candidates=3)
    pipeline.setting = "dark misty forest at night"
    chosen = {}

    def pick(images, check):
        chosen["check"] = check
        return 2, [{"total": 1.0}, {"total": 2.0}, {"total": 3.0}]

    pipeline.picker = SimpleNamespace(pick=pick, free=lambda: None)
    goblins = [SimpleNamespace(kind="goblin", hostile=True, active=a) for a in (True, True, False)]
    state = SimpleNamespace(players=[SimpleNamespace(name=n, persona={"gender": "mężczyzna"}, hp=100, inventory=[])
                                     for n in NAMES], active_npcs=goblins)
    pipeline.on_event(narration(1), state, ["GM: walka"])
    job = pipeline.queue[0]
    assert job.scene.characters_present == NAMES            # reżyser nie wybrał nikogo - w walce cała drużyna
    assert job.scene.enemy_groups == [("goblin", 2)]       # martwy goblin nie jest liczony
    assert job.prompt.startswith("fantasy battle scene, two human adventurers facing two goblins in")
    assert [f.kind for f in job.figures] == ["hero", "hero", "goblin", "goblin"]   # ramki GLIGEN
    pipeline.flush()
    record = pipeline.gallery.records()[0]
    assert record["seed"] == job.seed + 2000 and record["selection"]["chosen"] == 2
    check = chosen["check"]
    assert check.subjects[-1] == "a goblin" and check.counts[0][1] == 1   # poprawna opcja: "two goblins"
    assert check.counts[-1][0][check.counts[-1][1]].endswith("four figures")


def test_slain_enemy_kind_is_described_as_fallen():
    state = SimpleNamespace(active_npcs=[SimpleNamespace(kind="wilk", hostile=True, active=False)])
    assert IllustrationPipeline._enemies(state) == [("wilk", "a slain wolf lying on the ground")]
    assert IllustrationPipeline._enemy_groups(state) == []


def test_scenario_visual_setting_is_parsed():
    from src.game_state.scenario import load_scenario
    assert "forest" in load_scenario("las_szeptow").visual
    assert "ruins" in load_scenario("ruiny_elderath").visual


def test_layout_gives_each_figure_its_own_box_and_detector_counts():
    from src.image_gen.layout import expected_counts, plan_layout
    players = [SimpleNamespace(name="Arin", persona={}, hp=50), SimpleNamespace(name="Theron", persona={}, hp=0)]
    scene = SceneSpec(characters_present=NAMES, enemy_groups=[("goblin", 2)])
    figures = plan_layout(scene, players)
    assert [f.kind for f in figures] == ["hero", "hero", "goblin", "goblin"]
    assert figures[0].phrase.endswith("wounded") and "unconscious" in figures[1].phrase
    assert figures[1].box[1] > 0.7                                   # nieprzytomny leży przy dolnej krawędzi
    assert all(f.box[2] <= 0.48 for f in figures[:2]) and all(f.box[0] >= 0.52 for f in figures[2:])
    assert figures[2].phrase == "small green-skinned goblin with pointed ears and a rusty knife"
    assert expected_counts(figures) == {"hero": 2, "goblin": 2}
    calm = plan_layout(SceneSpec(characters_present=["Arin"]), players)
    assert len(calm) == 1 and calm[0].box[0] >= 0.1                  # bez wrogów bohater na środku


def test_detection_picker_prefers_image_with_right_number_of_figures():
    from src.image_gen.selection import DetectionPicker, SceneCheck
    picker = DetectionPicker()
    results = {"a": [("hero", 0.5, []), ("hero", 0.4, []), ("goblin", 0.6, []), ("goblin", 0.3, [])],
               "b": [("hero", 0.9, []), ("goblin", 0.9, []), ("goblin", 0.8, []), ("goblin", 0.8, [])],
               "c": [("goblin", 0.9, []), ("goblin", 0.9, [])]}
    picker.detect = lambda image, queries: results[image]
    best, scores = picker.pick(["c", "b", "a"], SceneCheck("", expected={"hero": 2, "goblin": 2}))
    assert best == 2 and scores[2]["missing_or_extra"] == 0
    assert scores[1]["missing_or_extra"] == 2 and scores[0]["missing_or_extra"] == 2
