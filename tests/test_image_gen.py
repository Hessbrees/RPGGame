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
                            **{"candidates": 1, "refine": False, **config_overrides})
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
    pipeline = make_pipeline(tmp_path, monkeypatch, candidates=3, inpaint_kinds=["goblin"])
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
    # Pierwszy przebieg bez wyglądu wrogów, drugi przemalowuje ich obszar własnym opisem.
    assert job.prompt.startswith("fantasy battle scene, two human adventurers") and "goblin" not in job.prompt
    assert job.inpaint[0].startswith("forest") and "goblin" not in job.inpaint[0] and "human" in job.inpaint[1]
    assert [f.kind for f in job.figures] == ["hero", "hero", "goblin", "goblin"]   # ramki GLIGEN
    # Doszlifowanie dostaje pełny opis (wrogowie, akcja, styl) - wygląd jak przy zwykłym SD bez ramek.
    assert "goblin" in job.refine_prompt[0] and "a fight" in job.refine_prompt[0]
    assert "concept art" in job.refine_prompt[0]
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
    picker.detect = lambda image, queries, threshold=None: [] if queries == ["watermark"] else results[image]
    best, scores = picker.pick(["c", "b", "a"], SceneCheck("", expected={"hero": 2, "goblin": 2}))
    assert best == 2 and scores[2]["missing_or_extra"] == 0
    assert scores[1]["missing_or_extra"] == 2 and scores[0]["missing_or_extra"] == 2


def test_detection_picker_checks_every_box_and_penalises_watermarks():
    import torch

    from src.image_gen.layout import Figure
    from src.image_gen.selection import DetectionPicker, SceneCheck

    class FakeClip:   # prawdopodobieństwo właściwej postaci w ramce zapisane w kolorze wycinka (kanał R)
        def similarity(self, images, texts):
            own = images[0].getpixel((0, 0))[0] / 255
            return None, torch.tensor([[own, 1 - own] + [0.0] * (len(texts) - 2)])

        def free(self):
            pass

    picker = DetectionPicker(evaluator=FakeClip())
    counted = [("hero", 0.9, []), ("szkielet", 0.9, [])]
    marks = {"ok": [], "text": [("watermark", 0.3, [])]}
    picker.detect = lambda image, queries, threshold=None: marks[image.info["mark"]] if queries == ["watermark"] else counted
    figures = [Figure("thief", (0.0, 0.0, 0.5, 1.0), "hero"), Figure("skeleton", (0.5, 0.0, 1.0, 1.0), "szkielet"),
               Figure("warrior", (0.0, 0.9, 0.2, 1.0), "hero", lying=True)]   # leżący - bez sprawdzania ramki

    def image(left, right, mark="ok"):   # lewa ramka (bohater) i prawa (szkielet) z zadaną "pewnością"
        img = Image.new("RGB", (64, 64), (left, 0, 0))
        img.paste((right, 0, 0), (32, 0, 64, 64))
        img.info["mark"] = mark
        return img

    images = [image(250, 20), image(250, 240, "text"), image(240, 230)]
    best, scores = picker.pick(images, SceneCheck("", expected={"hero": 1, "szkielet": 1}, figures=figures))
    assert len(scores[0]["boxes"]) == 2
    assert scores[0]["wrong_boxes"] == 1 and scores[0]["penalty"] == 1    # w ramce szkieletu samo tło
    assert scores[1]["penalty"] == 2 and scores[1]["watermark"] == 0.3    # napis
    assert best == 2 and scores[2]["penalty"] == 0


def test_more_variants_are_rendered_until_detector_finds_the_right_count(tmp_path, monkeypatch):
    pipeline = make_pipeline(tmp_path, monkeypatch, candidates=3, max_candidates=6)

    def pick(images, check):   # dopiero piąty wariant ma właściwą liczbę postaci
        scores = [{"missing_or_extra": 0 if i == 4 else 2, "total": 1.0 if i == 4 else -1.0} for i in range(len(images))]
        return max(range(len(images)), key=lambda i: scores[i]["total"]), scores

    pipeline.picker = SimpleNamespace(pick=pick, free=lambda: None)
    pipeline.on_event(narration(1), STATE, ["GM: walka"])
    seed = pipeline.queue[0].seed
    pipeline.flush()
    record = pipeline.gallery.records()[0]
    assert len(record["selection"]["seeds"]) == 5 and record["seed"] == seed + 4000

    pipeline.picker = SimpleNamespace(pick=lambda images, check: (0, [{"missing_or_extra": 3}] * len(images)),
                                      free=lambda: None)
    pipeline.on_event(narration(3), STATE, ["GM: walka"])
    pipeline.flush()
    assert len(pipeline.gallery.records()[1]["selection"]["seeds"]) == 6   # limit wariantów


def test_only_listed_enemy_kinds_get_the_separate_inpainting_pass(tmp_path, monkeypatch):
    pipeline = make_pipeline(tmp_path, monkeypatch)            # domyślnie tylko szkielety
    players = [SimpleNamespace(name=n, persona={}, hp=100, inventory=[]) for n in NAMES]

    def job_for(kind):
        state = SimpleNamespace(players=players, active_npcs=[SimpleNamespace(kind=kind, hostile=True, active=True)])
        return pipeline.plan_scene(narration(1), state, ["GM: walka"])

    assert job_for("wilk").inpaint is None and "wolf" in job_for("wilk").prompt
    skeleton = job_for("szkielet")
    assert skeleton.inpaint is not None and "skeleton" not in skeleton.prompt


def test_inpainting_falls_back_to_sd15_unet_when_model_is_missing(monkeypatch):
    import pytest

    diffusers = pytest.importorskip("diffusers")
    from src.image_gen.image_generator import ImageGenerator

    assert ImageGenConfig().inpaint_model_id.endswith("stable-diffusion-inpainting")

    def offline(*args, **kwargs):
        raise OSError("brak modelu")

    fake = SimpleNamespace(set_progress_bar_config=lambda **kw: None)
    monkeypatch.setattr(diffusers.UNet2DConditionModel, "from_pretrained", offline)
    monkeypatch.setattr(diffusers.AutoPipelineForInpainting, "from_pipe", lambda pipe: fake)
    generator = ImageGenerator(ImageGenConfig(mode="deferred"))
    monkeypatch.setattr(generator, "load", lambda: None)
    assert generator._load_inpainter() is fake


def test_bright_panel_behind_an_enemy_is_found_by_brightness():
    from PIL import Image

    from src.image_gen.layout import Figure
    from src.image_gen.selection import BRIGHT_BOX_JUMP, bright_boxes

    figures = [Figure("hero", (0.05, 0.2, 0.25, 0.95), "hero"), Figure("skeleton", (0.6, 0.2, 0.8, 0.95), "szkielet")]
    forest = Image.new("RGB", (200, 200), (30, 30, 30))
    forest.paste((60, 60, 60), (120, 40, 160, 190))          # szkielet jaśniejszy od lasu
    panel = forest.copy()
    panel.paste((220, 220, 220), (120, 40, 160, 190))        # biały panel w ramce wroga
    assert max(bright_boxes(forest, figures)) < BRIGHT_BOX_JUMP
    assert bright_boxes(panel, figures)[1] > BRIGHT_BOX_JUMP


def test_backdrop_guard_rejects_a_figure_pass_that_turns_the_box_into_a_bright_panel():
    from PIL import Image

    from src.image_gen.image_generator import backdrop_changed

    dark = Image.new("RGB", (100, 100), (40, 40, 40))
    panel = dark.copy()
    panel.paste((230, 230, 230), (20, 0, 100, 100))
    lit = dark.copy()
    lit.paste((70, 70, 70), (20, 0, 100, 100))
    assert backdrop_changed(dark, panel, (20, 0, 100, 100))
    assert not backdrop_changed(dark, lit, (20, 0, 100, 100))


def test_figure_crop_keeps_context_and_stays_inside_image():
    from src.image_gen.image_generator import figure_crop

    x0, y0, x1, y1 = figure_crop((0.02, 0.22, 0.2, 0.97), 768, 768)    # wąska ramka przy lewej krawędzi
    assert x0 == 0 and 0 < y0 < 0.22 * 768 and y1 <= 768
    assert x1 - x0 >= 0.5 * (y1 - y0) - 1                              # nie wąski pasek
    x0, _, x1, _ = figure_crop((0.8, 0.2, 0.98, 0.97), 768, 768)
    assert x1 == 768 and x0 < 0.8 * 768


def test_refine_upscales_and_repaints_each_figure_with_its_own_description(monkeypatch):
    from src.image_gen.image_generator import ImageGenerator
    from src.image_gen.layout import Figure

    config = ImageGenConfig(mode="deferred", refine_scale=1.5, detail_size=256)
    generator = ImageGenerator(config)
    calls = []

    def fake_img2img(image, prompt, negative, strength, seed, control=None):
        calls.append((image.size, prompt, negative))
        return Image.new("RGB", image.size, "red")

    monkeypatch.setattr(generator, "load_refiner", lambda: None)
    monkeypatch.setattr(generator, "_img2img", fake_img2img)
    figures = [Figure("hooded thief", (0.02, 0.22, 0.48, 0.97), "hero"),
               Figure("bare white skeleton", (0.52, 0.22, 0.98, 0.97), "szkielet")]
    result = generator.refine(Image.new("RGB", (64, 64), "blue"), "a forest", "blurry", figures, seed=1)
    assert result.size == (96, 96)                                     # powiększenie 1.5x
    assert calls[0][1] == "a forest" and calls[0][0] == (96, 96)
    assert "hooded thief" in calls[1][1] and "face" in calls[1][1]
    assert calls[2][1].startswith("a single bare white skeleton") and "human" in calls[2][2]
    assert max(calls[1][0]) == 256                                     # wycinek postaci w większej skali


def test_action_clause_keeps_what_the_character_does_without_naming_enemies():
    from src.image_gen.layout import action_clause

    party = ["Arin", "Theron", "Lyra", "Brom"]

    def clause(action, name):
        return action_clause(action, name, [n for n in party if n != name])

    assert clause("Theron blocks troll’s strike with his longsword, protecting Brom.", "Theron") == \
        "blocks the enemy's strike with his longsword"
    assert clause("Arin attacks two goblins while Brom heals Lyra", "Arin") == "attacks the enemy"
    assert clause("Arin attacks two goblins while Brom heals Lyra", "Brom") == "heals an ally"
    assert clause("Brom's mace glows as Theron and Lyra charge", "Theron") == "charge"   # podmiot złożony
    assert clause("Brom's mace glows as Theron and Lyra charge", "Brom") == ""          # rzecz, nie czynność
    assert clause("Two skeletons emerge", "Arin") == ""
    assert clause("Arin braces for Goblin 1's attack", "Arin") == "braces for the enemy's attack"
    assert clause("Arin stabs the fallen goblin", "Arin") == "stabs the fallen enemy"
    assert clause("Arin gives a potion to Theron as the wolf lunges", "Arin") == "gives a potion to an ally"


def test_boxes_fit_the_silhouette_and_keep_heroes_left_of_enemies_in_any_format():
    from src.image_gen.layout import MAX_ASPECT, plan_layout

    scene = SceneSpec(characters_present=["Arin", "Theron"], enemy_groups=[("szkielet", 1)])
    for width, height in ((512, 512), (768, 512), (896, 512)):
        figures = plan_layout(scene, aspect=width / height)
        heroes = [f for f in figures if f.kind == "hero"]
        (skeleton,) = [f for f in figures if f.kind == "szkielet"]
        assert max(f.box[2] for f in heroes) < skeleton.box[0]
        for f in figures:   # jedna sylwetka na ramkę, a nie pół kadru (kolaż / dwa szkielety)
            x0, y0, x1, y1 = f.box
            assert (x1 - x0) * width <= MAX_ASPECT[f.kind] * (y1 - y0) * height + 1
        assert abs((skeleton.box[0] + skeleton.box[2]) / 2 - 0.75) < 1e-6   # środkiem w swoim pasie


def test_acting_hero_stands_next_to_the_enemy_with_the_action_in_their_box():
    from src.image_gen.layout import plan_layout

    scene = SceneSpec(characters_present=["Arin", "Theron", "Lyra", "Brom"], enemy_groups=[("troll", 1)],
                      action="Theron blocks troll's strike with his longsword, protecting Brom.")
    figures = plan_layout(scene)
    heroes = [f for f in figures if f.kind == "hero"]
    theron = heroes[-1]                                     # najbliżej trolla
    assert "plate armor" in theron.phrase and "blocks the enemy's strike" in theron.phrase
    assert "troll" not in theron.phrase and "silver-trimmed" in theron.detail   # pełna karta do doszlifowania
    assert theron.box[3] == max(f.box[3] for f in heroes)  # na pierwszym planie


def test_item_visuals_cover_new_items_and_pipeline_collects_inventory(tmp_path, monkeypatch):
    from src.image_gen.item_icons import FALLBACK_VISUAL, ItemIconLibrary, item_slug, item_visual

    assert "healing potion" in item_visual("Mikstura leczenia")
    assert item_visual("mikstura siły").startswith("a small glass vial")      # rdzeń słowa
    assert item_visual("kościany sztylet") == "a steel dagger"                # broń przed "kość"
    assert item_visual("dziwny przedmiot") == FALLBACK_VISUAL
    assert item_slug("Miecz długi") == "miecz_dlugi"
    assert ItemIconLibrary(tmp_path).missing(["łuk", "Łuk ", ""]) == ["łuk"]

    pipeline = make_pipeline(tmp_path, monkeypatch, item_icons=True)
    made = {}
    monkeypatch.setattr(ItemIconLibrary, "generate", lambda self, names, model_id, **kw: made.setdefault("n", names))
    state = SimpleNamespace(players=[SimpleNamespace(name="Lyra", persona={}, hp=100, inventory=["łuk", "Bandaż"])])
    pipeline.on_event({"type": "dialog", "turn": 1, "content": "..."}, state, [])   # nie narracja - też zbiera
    pipeline.close()
    assert made["n"] == ["łuk", "bandaż"]


def test_action_picks_pose_and_pose_map_draws_skeletons_facing_each_other():
    from src.image_gen.layout import Figure
    from src.image_gen.poses import draw_pose_map, keypoints, pose_for

    def hero(action, lying=False):
        return Figure("ranger", (0.1, 0.2, 0.3, 0.95), "hero", lying, action=action)

    assert pose_for(hero("shoots an arrow at the enemy"), True) == "bow"
    assert pose_for(hero("blocks the enemy's strike with his longsword"), True) == "block"
    assert pose_for(hero("heals an ally"), True) == "cast"
    assert pose_for(hero(""), True) == "ready" and pose_for(hero(""), False) == "stand"
    assert pose_for(hero("", lying=True), True) is None
    assert pose_for(Figure("wolf", (0.5, 0.5, 0.9, 0.95), "wilk"), True) is None      # czworonóg - bez szkieletu

    right = keypoints("bow", (0.1, 0.2, 0.3, 0.95), 512, 512)
    left = keypoints("bow", (0.6, 0.2, 0.8, 0.95), 512, 512, facing_right=False)
    assert right[7][0] > right[1][0] and left[4][0] < left[1][0]   # ręka z łukiem wyciągnięta ku przeciwnikowi
    figures = [hero("shoots"), Figure("goblin", (0.6, 0.45, 0.8, 0.95), "goblin"),
               Figure("wolf", (0.8, 0.5, 0.98, 0.95), "wilk")]
    pose_map, drawn = draw_pose_map(figures, (256, 256), True)
    assert drawn == 2 and pose_map.size == (256, 256) and pose_map.getbbox() is not None
