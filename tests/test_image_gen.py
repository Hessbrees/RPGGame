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
    builder = PromptBuilder(use_triggers=True)
    scene = SceneSpec(action=" ".join(["word"] * 200), characters_present=["Arin"])
    prompt, negative = builder.build(scene)
    assert prompt.endswith("highly detailed")
    assert prompt.startswith("word")
    assert builder._count(prompt) <= CLIP_MAX_TOKENS + 2
    assert negative


def test_trigger_only_when_enabled():
    scene = SceneSpec(action="a knight")
    assert "rpgstyle" in PromptBuilder(use_triggers=True).build(scene)[0]
    assert "rpgstyle" not in PromptBuilder(use_triggers=False).build(scene)[0]


def test_character_sheets_and_hp_modifier():
    scene = SceneSpec(action="fight", characters_present=["Arin"])
    state = SimpleNamespace(name="Arin", persona={"class": "złodziej"}, hp=20)
    prompt = PromptBuilder().build(scene, [state])[0]
    assert "hooded cloak" in prompt and "severely wounded" in prompt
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
                            **config_overrides)
    pipeline = IllustrationPipeline(DirectorLLM(importance), config)
    pipeline._tokenizer_ready = True
    monkeypatch.setattr(pipeline.generator, "generate",
                        lambda prompt, negative_prompt="", seed=None: Image.new("RGB", (8, 8), "blue"))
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
                      location="misty forest glade", mood="tense")
    prompt = PromptBuilder(use_triggers=False).build(scene)[0]
    assert "goblins" in prompt and "misty forest glade" in prompt and "tense atmosphere" in prompt
    assert "shield" not in prompt and "twin daggers" not in prompt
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
